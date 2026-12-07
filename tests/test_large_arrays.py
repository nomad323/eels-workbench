"""Force the multi-GiB paths with tiny buffers; only temporary synthetic inputs."""
import errno
import gc
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from tests.test_import_data import synthetic_dm4
from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition
from workbench.blocks import load_builtin_blocks
from workbench.blocks.ingest_blocks import _select_rows
from workbench.blocks.partition_blocks import _compute_auto_partition
from workbench.blocks.spectral_blocks import _compute_kk_deconv
from workbench.engine import GraphNode, WorkbenchEngine
from workbench.import_data import load_signal
from workbench.kernels import large_arrays as la
from workbench.kernels.fitting_kk import FiniteCellKK
from workbench.kernels.npy_io import AxisCoord, load_npy_safe
from workbench.kernels.row_resampling import warp_cube, warp_rows
from workbench.packet import DataPacket
from workbench.scratch_blocks.spatial_crop import BLOCK_SPEC as CROP
from workbench.scratch_blocks.spatial_pooling import BLOCK_SPEC as POOL


class LargeArrayTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(la, 'temporary_parent', return_value=self.directory))
        self.enterContext(patch.object(la, 'MAP_BYTES', 32))
        self.enterContext(patch.object(la, 'TILE_VALUES', 7))

    def test_finalized_pool_tiles_and_claim_match_dense_oracle_for_strided_companions(self):
        data = np.arange(2*7*5*4*3, dtype='>f4').reshape(2, 7, 5, 4, 3).transpose(0, 3, 2, 1, 4)[:, :, ::-1]
        data[0, 0, :2, :3, 0] = np.nan
        data[1, -1, 3, 5, 1] = -np.inf
        data[:, :, -1, -1] = np.inf  # also trim rows/columns
        bg = data * .25
        h = np.arange(2*5*7, dtype='i2').reshape(2, 5, 7)
        mask = h % 13 != 0
        axes = ['t', 'E', 'y', 'x', 'q']
        pkt = DataPacket('pool', axes=axes, data=data, background=bg, haadf=h, masks={'m': mask})
        for mode in ('mean', 'sum'):
            ctx = {}
            out = POOL.compute_fn(pkt, {'x_factor': 3, 'y_factor': 2, 'pool_mode': mode}, ctx)
            self.assertIsInstance(out.data, np.memmap)
            self.assertEqual(out.data.dtype, np.float64)
            self.assertEqual(out.axes, axes)
            self.assertTrue(any('NaN' in w for w in out.warnings))
            self.assertTrue(any('末端' in w for w in out.warnings))
            for y, x in np.ndindex(2, 2):
                sl = (slice(2*y, 2*y+2), slice(3*x, 3*x+3))
                for actual, src in ((out.data, data), (out.background, bg)):
                    block = src[:, :, sl[0], sl[1], :]
                    expected = np.where(np.isfinite(block).all(axis=(2, 3)), block.sum(axis=(2, 3), dtype=float), np.nan)
                    np.testing.assert_equal(actual[:, :, y, x, :], expected / (6 if mode == 'mean' else 1))
                expected_h = h[:, sl[0], sl[1]].sum(axis=(1, 2)) / (6 if mode == 'mean' else 1)
                np.testing.assert_equal(out.haadf[:, y, x], expected_h)
                np.testing.assert_equal(out.masks['m'][:, y, x], mask[:, sl[0], sl[1]].all(axis=(1, 2)))
            self.assertEqual(out.claim_check_summary(stats=ctx['output_value_stats']), out.claim_check_summary())
            with patch('workbench.scratch_blocks.spatial_crop.reduce_array', side_effect=AssertionError('reread volume')), \
                    patch('workbench.scratch_blocks.spatial_crop.make_image_figure') as figure:
                POOL.render_fn(out, {}, ctx)
                np.testing.assert_allclose(figure.call_args.args[0], np.nanmean(out.data, axis=(0, 1, 4)))

    def test_default_inf_normalization_finite_overflow_and_trim_only_warning(self):
        data = np.arange(18., dtype='f4').reshape(3, 3, 2)
        data[-1, -1] = [np.inf, -np.inf]
        pkt = DataPacket('default', axes=['y', 'x', 'E'], data=data)
        ctx = {}
        identity = POOL.compute_fn(pkt, {}, ctx)
        np.testing.assert_equal(identity.data, np.where(np.isfinite(data), data, np.nan))
        self.assertTrue(np.isposinf(data[-1, -1, 0]))
        self.assertFalse(np.shares_memory(identity.data, data))
        trimmed = POOL.compute_fn(pkt, {'y_factor': 2, 'x_factor': 2}, {})
        np.testing.assert_equal(trimmed.data[0, 0], data[:2, :2].sum(axis=(0, 1)))
        self.assertTrue(any('NaN' in w for w in trimmed.warnings))
        for dtype, val, expected in (('f8', np.finfo(float).max, np.inf), ('u2', 50000, 200000.)):
            pkt = pkt.copy_with(data=np.full((2, 2, 9), val, dtype=dtype))
            with np.errstate(over='ignore'):
                out = POOL.compute_fn(pkt, {'x_factor': 2, 'y_factor': 2}, {})
            np.testing.assert_equal(out.data, np.full(out.data.shape, expected))
            self.assertFalse(out.warnings)  # no invalid input contributors

    def test_reductions_split_kept_and_reduced_axes_including_scalars(self):
        a = np.arange(120., dtype='f4').reshape(3, 8, 5).transpose(2, 0, 1)[:, ::-1]
        a[0] = np.nan
        a[1, 1, 0] = np.inf
        a[2, 2, 1] = -np.inf
        for dims in ((1, 2), (0, -1), (0, 1, 2), ()):
            for mode in ('strict_common', 'mean_valid', 'sum_valid', 'nanmean', 'display_mean'):
                with self.subTest(dims=dims, mode=mode), np.errstate(all='ignore'):
                    valid = ~np.isnan(a) if mode == 'nanmean' else np.isfinite(a)
                    count = valid.sum(axis=dims)
                    if not dims:
                        expected = a.astype(float)
                    elif mode == 'strict_common':
                        expected = a.sum(axis=dims, dtype=float)
                    else:
                        use = ~np.isnan(a) if mode == 'display_mean' else valid
                        total = a.sum(axis=dims, where=use, dtype=float)
                        expected = np.where(count, total if mode == 'sum_valid' else total / count, np.nan)
                    actual = la.reduce_array(a, dims, mode)
                    self.assertEqual(actual.dtype, np.float64)
                    np.testing.assert_equal(actual, expected)
        self.assertTrue(np.isnan(la.reduce_array(np.zeros((0, 3)), (0,))).all())
        self.assertEqual(DataPacket('empty', axes=['x'], data=np.empty(0)).claim_check_summary()['value_range'], [0., 0.])

    def test_mapped_lifetime_independent_rows_and_failed_reservation(self):
        path = Path(self.directory) / 'rows.npy'
        data = np.arange(60, dtype='u2').reshape(5, 4, 3)
        np.save(path, data)
        mapped, _ = load_signal(path, 'EELS')
        run = _select_rows(mapped, np.array([2, 3, 4]))
        self.assertTrue(np.shares_memory(mapped, run))
        self.assertFalse(run.flags.writeable)
        indices = np.array([3, 0, 3, 1])
        picked = _select_rows(mapped, indices)
        np.testing.assert_equal(picked, data[indices])
        self.assertIsInstance(picked, np.memmap)
        owner = weakref.ref(picked._mmap)
        view = picked[1:]
        del picked
        gc.collect(); self.assertIsNotNone(owner())
        del view
        gc.collect(); self.assertIsNone(owner())
        with patch.object(la.shutil, 'disk_usage', side_effect=OSError(errno.ENOSPC, 'test-full')):
            with self.assertRaisesRegex(ValueError, '临时空间'):
                la.empty_output((64,))
        self.assertEqual(list(Path(self.directory).iterdir()), [path])
        with self.assertRaisesRegex(ValueError, '为空'):
            _select_rows(mapped, np.array([], dtype=int))

    def test_legacy_block_and_paused_zlp_keep_float64_and_input_isolation(self):
        load_builtin_blocks()
        path = Path(self.directory) / 'source.npy'
        signal = np.arange(3*4*20, dtype='u2').reshape(3, 4, 20)
        np.save(path, signal)
        data = load_npy_safe(path, mmap=True)
        independent = load_npy_safe(path, mmap=False)
        self.assertEqual(independent.dtype, np.float64)
        independent[0, 0, 0] = np.nan
        self.assertEqual(data[0, 0, 0], 0.)
        pkt = DataPacket('legacy', data=data, axes=['y', 'x', 'E'], haadf=np.ones((3, 4), dtype='f4'))
        engine = WorkbenchEngine(self.directory)
        definition = BlockDefinition('test_legacy_cast', 'test', 'geometry', '', [],
                                     compute_fn=lambda p, params, ctx: p, render_fn=lambda *args: ([], {}, 'ok', ''))
        with patch.dict(BLOCK_REGISTRY, {definition.block_id: definition}):
            for block, params in ((definition.block_id, {}), ('zlp_energy_align', {'alignment_mode': 'binding'})):
                node = GraphNode('child', block, 'source', params)
                out = engine._evaluate(node, {'source': pkt}, None).packet
                self.assertEqual(out.data.dtype, np.float64)
                self.assertEqual(out.haadf.dtype, np.float64)
                self.assertIsInstance(out.data, np.memmap)
                self.assertFalse(np.shares_memory(out.data, pkt.data))
                np.testing.assert_equal(out.data, signal)
        np.testing.assert_equal(la.reduce_array(data, (0, 1)), signal.mean(axis=(0, 1)))

    def test_two_aligns_publish_half_size_mappings_and_keep_float64_math(self):
        load_builtin_blocks()
        shape = (3, 4, 2, 48)
        channels = np.arange(shape[-1])
        peaks = 11.4 + np.arange(np.prod(shape[:-1])).reshape(shape[:-1]) % 6
        signal = (1.0 + 2000.0 * np.exp(-.5 * ((channels - peaks[..., None]) / 2.8) ** 2)).astype('f4')
        signal[2, 1, 0, 40] = np.nan
        background = signal * np.float32(.137) - np.float32(30.)
        haadf = np.arange(12., dtype='f4').reshape(3, 4)
        pkt = DataPacket('align', data=signal, axes=['y', 'x', 'q', 'E'], coords={
            'E': AxisCoord(.2, -2., 'eV'), 'y': AxisCoord(.5, 2., 'nm')},
            haadf=haadf, background=background, masks={'roi': haadf > 3})
        engine = WorkbenchEngine(self.directory)

        def run(block, parent, **overrides):
            params = {**BLOCK_REGISTRY[block].default_params(), **overrides}
            return engine._evaluate(GraphNode('child', block, 'parent', params), {'parent': parent}, None).packet

        def promoted(parent):
            return parent.copy_with(data=parent.data.astype('f8'), background=parent.background.astype('f8'))

        def check_output(compact, double):
            for actual, ref in ((compact.data, double.data), (compact.background, double.background)):
                self.assertIsInstance(actual, np.memmap)
                self.assertEqual(actual.dtype, np.float32)
                self.assertEqual(ref.dtype, np.float64)
                self.assertEqual(actual.nbytes, ref.nbytes // 2)
                np.testing.assert_array_equal(actual, ref.astype('f4'))
            self.assertEqual(compact.axes, double.axes)
            self.assertEqual(compact.coords, double.coords)
            np.testing.assert_array_equal(compact.haadf, double.haadf)
            np.testing.assert_array_equal(compact.masks['roi'], double.masks['roi'])

        with patch('workbench.blocks.geometry_blocks.estimate_row_shifts_1d', return_value=np.array([0., .31, -.67])):
            spatial = run('haadf_row_align', pkt, align_dim='x')
            check_output(spatial, run('haadf_row_align', promoted(pkt), align_dim='x'))
        aligned = run('zlp_energy_align', spatial)
        check_output(aligned, run('zlp_energy_align', promoted(spatial)))
        self.assertTrue(np.isnan(aligned.data).any())
        integrated = run('eels_spatial_integrate', aligned, axes=['x', 'y'], register_members=False)
        self.assertEqual(integrated.axes, ['q', 'E'])
        self.assertEqual(integrated.data.dtype, np.float64)
        np.testing.assert_allclose(integrated.data, np.nanmean(aligned.data, axis=(0, 1), dtype=np.float64))

    def test_real_dm4_retains_singleton_and_read_only_mapping_after_energy_permutation(self):
        data = np.arange(2*1*4*7.).reshape(2, 1, 4, 7)
        path = Path(self.directory) / 'mapped.dm4'
        synthetic_dm4(path, data, units=['nm', 'eV', 'nm', 'nm'], scales=[2., .01, .5, .25], origins=[0., 3., 0., 0.])
        arr, meta = load_signal(path, 'EELS Image')
        self.assertIsInstance(arr, np.memmap)
        self.assertFalse(arr.flags.writeable)
        self.assertEqual(arr.dtype, np.float32)
        np.testing.assert_array_equal(arr, data.swapaxes(-1, -2))
        self.assertEqual(meta['dimensional_calibrations'][-1], dict(units='eV', scale=.01, offset=-.03))
        with self.assertRaises(ValueError):
            load_signal(path, 'EELS Image', dataset_index=5)

    def test_integer_warp_and_nonlast_kk_do_not_depend_on_tile_size_or_axis_order(self):
        a = np.arange(3*5*4*7, dtype='u2').reshape(3, 5, 4, 7)[:, ::-1]
        shifts = np.array([0., 1.25, -.3])
        warped = warp_cube(a, shifts)
        for i, j in np.ndindex(a.shape[2:]):
            np.testing.assert_array_equal(warped[:, :, i, j], warp_rows(a[:, :, i, j], shifts)[0])
        data = np.arange(2*14*3., dtype='f4').reshape(2, 14, 3)
        data[1, 4, :] = np.nan
        pkt = DataPacket('kk', axes=['y', 'E', 'x'], data=data, coords={'E': AxisCoord(1., -2., 'eV')})
        result = _compute_kk_deconv(pkt, {'transform_mode': 'finite_cell_kk'}, {})
        e = pkt.axis_values('E')[3:]
        kernel = FiniteCellKK.prepare(e - .49, e + .49).kernel
        for i, j in np.ndindex(2, 3):
            np.testing.assert_allclose(result.data[i, 3:, j], np.nan_to_num(data[i, 3:, j]) @ kernel.T)
        self.assertTrue(np.isnan(result.data[:, :3]).all())
        cropped = CROP.compute_fn(pkt, {'x_start': 1}, {})
        self.assertIsInstance(cropped.data, np.memmap)
        self.assertEqual(cropped.data.dtype, np.float64)
        np.testing.assert_array_equal(cropped.data, data[:, :, 1:])

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux memory preflight')
    def test_exact_svd_is_refused_before_dense_gather_when_headroom_is_insufficient(self):
        pkt = DataPacket('partition', axes=['y', 'x', 'E'], data=np.ones((8, 8, 16)))
        with patch.object(Path, 'read_text', return_value='MemAvailable: 1 kB\n'), \
                patch('numpy.linalg.svd', side_effect=AssertionError('must not start LAPACK')):
            with self.assertRaisesRegex(ValueError, '完整 SVD.*Pooling'):
                _compute_auto_partition(pkt, {'method': 'spectral_kmeans'}, {})


if __name__ == '__main__':
    unittest.main()
