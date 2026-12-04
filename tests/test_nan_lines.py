"""All-NaN row/column postprocessing; synthesized fields only."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition, register_block
from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels import large_arrays
from workbench.kernels.nan_lines import trim_nan_lines
from workbench.kernels.npy_io import AxisCoord
from workbench.linked_output import EELS, HAADF, make_export
from workbench.packet import DataPacket
from workbench.linked_output import FIT, make_export


class NaNLineTests(unittest.TestCase):
    def test_internal_and_edge_lines_trim_in_named_order_without_touching_other_axes(self):
        # An entire frame and q channel are NaN too; neither is a spatial scan axis.
        data = np.full((2, 6, 3, 5, 8), np.nan)
        data[1, 1, 2, 0, 2] = 0.
        data[1, 4, 2, 2, 4] = -7.
        data[1, 5, 2, 3, 6] = np.inf
        packet = DataPacket('test', axes=['t', 'x', 'q', 'y', 'E'], data=data, background=np.ones_like(data),
                            masks={'q': np.indices(data.shape[:-1])[1] > 1},
                            haadf=np.arange(60.).reshape(2, 6, 5),
                            coords={'x': AxisCoord(-2, 10, 'nm'), 'y': AxisCoord(.5, 2, 'nm')})
        expected = data[:, [1, 4, 5]][:, :, :, [0, 2, 3]]
        with patch.multiple(large_arrays, TILE_VALUES=9, MAP_BYTES=1):
            result = trim_nan_lines(packet, 'test', {})
        self.assertIsInstance(result.data, np.memmap)
        self.assertEqual(result.axes, packet.axes)
        self.assertEqual(result.data.shape, (2, 3, 3, 3, 8))
        np.testing.assert_array_equal(result.data, expected)
        np.testing.assert_array_equal(result.background, np.ones(result.data.shape))
        np.testing.assert_array_equal(result.masks['q'], packet.masks['q'][:, [1, 4, 5]][:, :, :, [0, 2, 3]])
        np.testing.assert_array_equal(result.haadf, packet.haadf[:, [1, 4, 5]][:, :, [0, 2, 3]])
        np.testing.assert_array_equal(result.copy_with().axis_values('x'), [8, 2, 0])
        np.testing.assert_array_equal(result.axis_values('y'), [2, 3, 3.5])
        np.testing.assert_array_equal(packet.axis_values('x'), [10, 8, 6, 4, 2, 0])
        self.assertIs(trim_nan_lines(result, 'test', {}), result)
        self.assertEqual(result.claim_check_summary()['axis_ranges']['x']['max'], 0)
        fig = make_export('spatial_pooling', result, {}, EELS, {'npy'})
        np.testing.assert_array_equal(fig.data_arrays['axis_x'], [8, 2, 0])
        fig = make_export('spatial_pooling', result, {}, HAADF, {'npy'}, {'t': 1})
        np.testing.assert_array_equal(fig.data_arrays['y'], [8, 2, 0])  # x scan is the raster's row axis
        self.assertTrue(fig.data_description['display']['packed_coordinates'])

    def test_contiguous_trim_is_a_view_and_all_nan_pauses_without_empty_dimensions(self):
        packet = DataPacket('test', axes=['z', 'E'], data=np.array([[np.nan, np.nan], [1., 2.], [3., np.nan]]))
        result = trim_nan_lines(packet, 'test', {})
        self.assertTrue(np.shares_memory(result.data, packet.data))
        np.testing.assert_array_equal(result.axis_values('z'), [1, 2])
        self.assertIsNone(result.coords['z'].indices)
        missing = packet.copy_with(data=np.full_like(packet.data, np.nan))
        result = trim_nan_lines(missing, 'test', {})
        self.assertIs(result.data, missing.data)
        self.assertTrue(result.meta['unavailable'])
        self.assertIn('全部为 NaN', result.warnings[-1])
        no_space = missing.copy_with(axes=['q', 'E'])
        self.assertIs(trim_nan_lines(no_space, 'test', {}), no_space)

    def test_legacy_stack_and_align_finalize_their_own_display_and_output(self):
        load_builtin_blocks()
        image = np.random.default_rng(67).uniform(10, 20, (8, 10))
        peak = 2. + 80. * np.exp(-.5 * ((np.arange(41) - 10) / 1.3)**2)
        data = np.broadcast_to(image[..., None, None] * peak, (2, 8, 10, 2, 41)).copy()
        # HAADF is valid, and each frame has EELS here, but no channels in
        # the first row overlap across frames. Only the stacked EELS reveals it.
        data[0, 0, ..., 20:] = np.nan
        data[1, 0, ..., :20] = np.nan
        data[0, 1, 2, 0, -1] = np.nan
        packet = DataPacket('test', axes=['t', 'y', 'x', 'q', 'E'], data=data,
            haadf=np.stack([image, image]), background=data * .1, masks={'roi': np.ones((2, 8, 10), bool)},
            coords={'y': AxisCoord(2, 20, 'nm'), 'x': AxisCoord(-1, 30, 'nm'), 'E': AxisCoord(.1, -1, 'eV')})
        block_id = 'test_nan_line_stack_source'
        register_block(BlockDefinition(block_id, 'data', 'ingest', '', [], is_root=True, native_input=True,
            compute_fn=lambda _p, _params, _ctx: packet, render_fn=lambda *_: ([], {}, 'ok', '')))
        self.addCleanup(BLOCK_REGISTRY.pop, block_id)
        recipe = {'nodes': [{'node_id': 'root', 'block_id': block_id},
                            {'node_id': 'stack', 'parent_id': 'root', 'block_id': 'frame_stack',
                             'params': {'max_shift': 0, 'trim_empty': False}}]}
        with TemporaryDirectory() as tmp:
            engine = WorkbenchEngine(tmp)
            engine.active_dataset = SimpleNamespace(group_key='demo', to_summary=lambda: {})
            engine.load_recipe_dict(recipe)
            stacked = engine.cached_packets['stack']
            self.assertEqual(stacked.data.shape, (7, 10, 2, 41))
            self.assertTrue(np.isnan(stacked.data[0, 2, 0, -1]))
            self.assertTrue(np.isfinite(stacked.data[0, 2, 1, -1]))
            np.testing.assert_array_equal(stacked.axis_values('y'), np.arange(22, 36, 2))
            np.testing.assert_allclose(stacked.background, stacked.data * .1)
            self.assertEqual(stacked.masks['roi'].shape, (7, 10))
            np.testing.assert_allclose(stacked.haadf, image[1:] * 2)
            self.assertEqual(engine.serialize_state()['nodes'][-1]['shape'], [7, 10, 2, 41])
            view = engine.spectrum_preview('stack', {'x': 2, 'y': 0})
            self.assertEqual(view['haadf']['height'], 7)
            self.assertEqual(view['haadf']['y_coord']['offset'], 22)
            self.assertEqual(view['eq_map']['height'], 2)
            fig = engine.cached_results['stack'].figures[0]
            self.assertEqual(fig.data_arrays['data'].shape, (7, 10))
            self.assertEqual(recipe['nodes'][-1]['params']['trim_empty'], False)
            self.assertNotIn('trim_empty', engine.nodes['stack'].params)

            # Force a known spatial warp to produce a new all-NaN edge column
            # in HAADF Align. Each node must finish its own crop, also on replay.
            recipe['nodes'].extend([
                {'node_id': 'haadf', 'parent_id': 'stack', 'block_id': 'haadf_row_align',
                 'params': {'trim_empty': False, 'align_dim': 'x'}},
                {'node_id': 'zlp', 'parent_id': 'haadf', 'block_id': 'zlp_energy_align'}])
            with patch('workbench.blocks.geometry_blocks.estimate_row_shifts_1d', side_effect=lambda guide, **_: np.ones(len(guide))):
                engine.load_recipe_dict(recipe)
            np.testing.assert_array_equal(engine.cached_packets['stack'].data, stacked.data)
            aligned = engine.cached_packets['haadf']
            np.testing.assert_array_equal(aligned.data, stacked.data[:, 1:])
            self.assertEqual(engine.cached_results['haadf'].figures[0].data_arrays['data'].shape, (7, 9))
            self.assertEqual(engine.spectrum_preview('haadf', {'y': 0, 'x': 0})['haadf']['width'], 9)
            self.assertEqual(engine.cached_packets['zlp'].data.shape, aligned.data.shape)
            self.assertNotIn('trim_empty', engine.nodes['haadf'].params)
            self.assertFalse(list(engine.recipes_dir.iterdir()))

    def test_fit_auto_trim_remaps_local_raw_and_models_replays_and_protects_geometry(self):
        load_builtin_blocks()
        e = np.arange(1., 25.)
        source = np.arange(1., 5.)[:, None, None] * np.broadcast_to(100 / e**1.5, (3, len(e)))
        source[1, :, :10] *= -1  # only this y row fails the first fit, not the raw import
        packet = DataPacket('demo', data=source, haadf=source[..., -1],
                            coords={'E': AxisCoord(1., 1., 'eV'), 'y': AxisCoord(2., 10., 'nm')})
        block = 'test_nan_line_source'
        register_block(BlockDefinition(block, 'data', 'ingest', '', [], is_root=True, native_input=True,
            compute_fn=lambda _p, _params, _ctx: packet, render_fn=lambda *_: ([], {}, 'ok', '')))
        self.addCleanup(BLOCK_REGISTRY.pop, block)
        with TemporaryDirectory() as tmp:
            engine = WorkbenchEngine(tmp)
            engine.active_dataset = SimpleNamespace(group_key='demo')
            root = engine._create_node(block, None)
            engine.execute_dirty()
            windows = [[1000, 10000]]
            fit = engine.add_child_block(root.node_id, 'powerlaw_background', {'primary_windows': windows})
            result = engine.cached_packets[fit.node_id]
            np.testing.assert_array_equal(result.axis_values('y'), [10, 14, 16])
            preview = engine.spectrum_preview(fit.node_id, {'y': 1, 'x': 0})
            np.testing.assert_allclose(preview['curves']['原始谱'], source[2, 0])
            np.testing.assert_allclose(preview['curves']['拟合谱'], source[2, 0])
            transient = engine.spectrum_preview(fit.node_id, {'y': 1, 'x': 0}, windows)
            np.testing.assert_allclose(transient['curves']['拟合谱'], preview['curves']['拟合谱'])
            field = make_export(fit.block_id, result, fit.params, FIT, {'npy'}, raw=packet)
            np.testing.assert_array_equal(field.data_arrays['data'], source[[0, 2, 3]])
            np.testing.assert_array_equal(field.data_arrays['background'], result.background)
            np.testing.assert_array_equal(field.data_arrays['axis_y'], result.axis_values('y'))
            pool = engine.add_child_block(fit.node_id, 'spatial_pooling', {'y_factor': 2})
            self.assertTrue(engine.cached_packets[pool.node_id].meta['unavailable'])
            self.assertIn('内部缺口', engine.cached_results[pool.node_id].status_reason)
            engine.load_recipe_dict(engine.export_recipe_dict())
            np.testing.assert_array_equal(engine.cached_packets[fit.node_id].data, result.data)
            engine.update_node_params(fit.node_id, {'primary_windows': [[12000, 24000]]})
            self.assertFalse(engine.cached_packets[pool.node_id].meta.get('unavailable'))
            self.assertEqual(engine.cached_packets[pool.node_id].data.shape, (2, 3, 24))
            self.assertIs(engine.cached_packets[root.node_id].data, source)
