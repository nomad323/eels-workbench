"""Synthetic linked-preview/window regressions; no experimental data or recipe writes."""
import base64
import io
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY
from workbench.blocks.ingest_blocks import _render_ingest
from workbench.blocks.spectral_blocks import _compute_powerlaw, _render_powerlaw
from workbench.engine import WorkbenchEngine
from workbench.fit_windows import resolve_windows
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket
from workbench.spectrum_preview import raster_view, spectrum_preview


class SpectrumPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from workbench.blocks import load_builtin_blocks
        load_builtin_blocks()

    def test_named_nonlast_energy_local_curves_keep_nan_signed_residual_and_input(self):
        raw = np.arange(2 * 5 * 3., dtype=float).reshape(2, 5, 3)
        raw[1, 2, 0] = np.nan
        pkt = DataPacket('preview', axes=['y', 'E', 'x'], data=raw,
                         haadf=np.arange(6.).reshape(2, 3), coords={'E': AxisCoord(.002, -.004, 'eV')})
        residual = np.full_like(raw, -2.); residual[~np.isfinite(raw)] = np.nan
        output = pkt.copy_with(data=residual, background=raw + 2)
        before = raw.copy()
        result = spectrum_preview(output, pkt, {'y': 1, 'x': 0})
        self.assertEqual(result['x'], [-4., -2., 0., 2., 4.])
        self.assertEqual(result['curves']['原始谱'], [15., 18., None, 24., 27.])
        self.assertEqual(result['curves']['残差'], [-2., -2., None, -2., -2.])
        self.assertEqual(result['haadf']['x_axis'], 'x')
        self.assertEqual(result['haadf']['y_axis'], 'y')
        self.assertTrue(result['haadf']['data_url'].startswith('data:image/png;base64,'))
        np.testing.assert_array_equal(raw, before)

    def test_sequence_frames_and_q_are_explicit_without_spectral_or_spatial_averaging(self):
        data = np.arange(2 * 3 * 4 * 5., dtype=float).reshape(2, 3, 4, 5)
        pkt = DataPacket('sequence', axes=['t', 'z', 'q', 'E'], data=data,
                         haadf=np.arange(6.).reshape(2, 3), coords={'E': AxisCoord(1., -2., 'meV')})
        result = spectrum_preview(pkt, pkt, {'t': 1, 'z': 2}, background=False)
        np.testing.assert_allclose(result['curves']['原始谱'], data[1, 2, 2])
        self.assertEqual(result['indices']['q'], 2)
        self.assertEqual(result['haadf']['x_axis'], 'z')
        self.assertIsNone(result['haadf']['y_axis'])
        self.assertEqual(result['haadf']['height'], 1)
        self.assertIn('q', result['note'])
        self.assertEqual(result['warnings'], [])

    def test_momentum_import_retains_full_qe_at_named_position_and_frame(self):
        from matplotlib.image import imread
        data = np.arange(5 * 2 * 4 * 3., dtype=float).reshape(5, 2, 4, 3)
        data[2, 1, 0, 2] = np.nan
        data[0, 1, 1, 2] = -4.
        before = data.copy()
        pkt = DataPacket('momentum', axes=['E', 't', 'q', 'z'], data=data,
                         haadf=np.arange(6.).reshape(2, 3),
                         coords={'E': AxisCoord(.002, -.004, 'eV'), 'q': AxisCoord(-.5, 1., '1/Å')})
        with patch('workbench.spectrum_preview.raster_view', wraps=raster_view) as raster:
            result = spectrum_preview(pkt, pkt, {'t': 1, 'z': 2, 'q': 0}, background=False,
                                      momentum_map=True, params={'spectrum_scale': 'asinh'})
        np.testing.assert_array_equal(raster.call_args_list[0].args[0], data[:, 1, :, 2].T)
        self.assertEqual(result['indices'], {'t': 1, 'z': 2})
        self.assertEqual([a['name'] for a in result['axes']], ['t', 'z'])
        self.assertNotIn('curves', result)
        h = result['eq_map']
        self.assertEqual((h['height'], h['width']), (4, 5))
        self.assertEqual(h['x_coord'], dict(offset=-4., scale=2., unit='meV'))
        self.assertEqual(h['y_coord'], dict(offset=1., scale=-.5, unit='1/Å'))
        self.assertIn('(meV)', h['x_label'])
        self.assertIn('(1/Å)', h['y_label'])
        self.assertEqual(h['color_label'], 'asinh scaled')
        pixels = imread(io.BytesIO(base64.b64decode(h['data_url'].split(',')[1])), format='png')
        self.assertEqual(pixels.shape, (4, 5, 4))
        self.assertEqual(pixels[0, 2, 3], 0)
        self.assertEqual(pixels[1, 0, 3], 1)
        self.assertEqual(result['haadf']['x_axis'], 'z')
        self.assertIsNone(result['haadf']['y_axis'])
        with patch('workbench.spectrum_preview.raster_view', wraps=raster_view) as raster:
            spectrum_preview(pkt, pkt, {'t': 0, 'z': 1}, momentum_map=True)
        np.testing.assert_array_equal(raster.call_args_list[0].args[0], data[:, 0, :, 1].T)
        np.testing.assert_array_equal(pkt.data, before)

    def test_momentum_import_missing_support_single_bins_and_uncalibrated_axes(self):
        from matplotlib.image import imread
        pkt = DataPacket('missing-q', axes=['x', 'q', 'E'], data=np.full((2, 1, 1), np.nan), haadf=np.ones((3, 2)))
        result = spectrum_preview(pkt, pkt, {'x': 0}, momentum_map=True)
        self.assertEqual(result['indices'], {'x': 0})
        self.assertIn('未补零或改选位置', result['note'])
        self.assertIn('不匹配', result['note'])
        self.assertEqual(len(result['warnings']), 2)
        self.assertIn('未补零或改选位置', result['warnings'][0])
        self.assertIn('不匹配', result['warnings'][1])
        self.assertIsNone(result['haadf'])
        h = result['eq_map']
        self.assertEqual(h['x_coord']['unit'], 'ch')
        pixels = imread(io.BytesIO(base64.b64decode(h['data_url'].split(',')[1])), format='png')
        self.assertEqual(pixels[0, 0, 3], 0)
        with np.errstate(divide='raise', invalid='raise'):
            for mode in ('linear', 'asinh', 'log'):
                uniform = spectrum_preview(pkt.copy_with(data=np.ones((2, 1, 1))), pkt, {},
                                           momentum_map=True, params={'spectrum_scale': mode})
                self.assertGreater(uniform['eq_map']['color_limits'][1], uniform['eq_map']['color_limits'][0])
        for indices in ({'x': -1}, {'q': 1}, {'t': 0}, {'q': True}):
            with self.assertRaises(ValueError):
                spectrum_preview(pkt, pkt, indices, momentum_map=True)

    def test_momentum_import_respects_display_scale_without_clamping_scientific_data(self):
        from matplotlib.image import imread
        data = np.array([[-2., 0., .1, 1., 10., np.nan]])
        before = data.copy()
        pkt = DataPacket('q-scales', axes=['q', 'E'], data=data)
        urls = []
        for mode in ('linear', 'asinh', 'log'):
            result = spectrum_preview(pkt, pkt, {}, momentum_map=True, params={'spectrum_scale': mode})
            h = result['eq_map']
            self.assertEqual(h['norm_mode'], mode)
            pixels = imread(io.BytesIO(base64.b64decode(h['data_url'].split(',')[1])), format='png')
            np.testing.assert_array_equal(pixels[0, :, 3], [0., 0., 1., 1., 1., 0.] if mode == 'log' else [1., 1., 1., 1., 1., 0.])
            urls.append(h['data_url'])
        self.assertEqual(len(set(urls)), 3)
        np.testing.assert_array_equal(pkt.data, before)

    def test_engine_uses_qe_only_for_import_and_keeps_non_q_import_curves(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            root = engine._create_node('ingest_synchronized', None)
            pkt = DataPacket('q-import', axes=['z', 'q', 'E'], data=np.ones((3, 4, 8)))
            engine.cached_packets[root.node_id] = pkt
            recipe = engine.export_recipe_dict()
            result = engine.spectrum_preview(root.node_id, {'z': 0})
            self.assertIn('eq_map', result)
            self.assertEqual(result['fit_scope'], 'local_qe_map')
            self.assertEqual(engine.export_recipe_dict(), recipe)
            self.assertIs(engine.cached_packets[root.node_id], pkt)
            engine.cached_packets[root.node_id] = pkt.copy_with(axes=['z', 'E'], data=np.ones((3, 8)))
            ordinary = engine.spectrum_preview(root.node_id, {'z': 0})
            self.assertNotIn('eq_map', ordinary)
            self.assertEqual(ordinary['curves']['原始谱'], [1.] * 8)

    def test_q_fit_overlay_selects_one_actual_spectrum_and_keeps_failed_q_support(self):
        raw = DataPacket('q', axes=['q', 'E'], data=np.array([[10., 20.], [100., 200.]]))
        output = raw.copy_with(data=np.array([[-1., -2.], [np.nan, np.nan]]),
                               background=np.array([[11., 22.], [np.nan, np.nan]]))
        result = spectrum_preview(output, raw, {'q': 0})
        self.assertEqual(result['curves']['原始谱'], [10., 20.])
        np.testing.assert_allclose(np.array(result['curves']['原始谱']) - result['curves']['拟合谱'], result['curves']['残差'])
        failed = spectrum_preview(output, raw, {'q': 1})
        self.assertEqual(failed['curves']['原始谱'], [100., 200.])
        self.assertEqual(failed['curves']['拟合谱'], [None, None])
        self.assertEqual(failed['curves']['残差'], [None, None])

    def test_mismatched_or_integrated_haadf_never_enables_fake_linking(self):
        pkt = DataPacket('mismatch', axes=['y', 'x', 'E'], data=np.ones((2, 3, 8)), haadf=np.ones((3, 2)))
        result = spectrum_preview(pkt, pkt, {}, background=False)
        self.assertIsNone(result['haadf'])
        self.assertIn('不匹配', result['note'])
        one = pkt.copy_with(axes=['E'], data=np.arange(8.), haadf=None)
        self.assertEqual(spectrum_preview(one, one, {})['indices'], {})
        for indices in ({'x': -1}, {'x': 3}, {'x': True}, {'x': 1.5}, {'q': 0}):
            with self.assertRaises(ValueError):
                spectrum_preview(pkt, pkt, indices)

    def test_missing_preview_support_is_not_painted_as_a_zero_image_or_auto_replaced(self):
        from workbench.plotting import apply_display_norm
        missing = np.full((2, 3), np.nan)
        mapped, _, _ = apply_display_norm(missing)
        self.assertTrue(np.isnan(mapped).all())
        raw = DataPacket('missing', axes=['x', 'E'], data=np.stack([np.full(8, np.nan), np.ones(8)]))
        preview = spectrum_preview(raw, raw, {'x': 0}, background=False)
        self.assertEqual(preview['indices'], {'x': 0})
        self.assertTrue(all(value is None for value in preview['curves']['原始谱']))
        self.assertIn('未补零或改选位置', preview['note'])

    def test_initial_import_uses_selected_point_not_spatial_mean(self):
        data = np.arange(2 * 3 * 8.).reshape(2, 3, 8)
        pkt = DataPacket('import', axes=['y', 'x', 'E'], data=data)
        with patch('workbench.blocks.ingest_blocks.make_spectra_figure') as plot:
            _render_ingest(pkt, {}, {})
        self.assertEqual(plot.call_args.kwargs['slot_id'], 'raw_local_eels')
        np.testing.assert_array_equal(plot.call_args.args[1]['局部原始 EELS'], data[1, 1])
        self.assertNotIn('平均', plot.call_args.kwargs['title'])

    def test_new_two_window_default_and_old_explicit_default_remain_distinct(self):
        pkt = DataPacket('windows', axes=['E'], data=np.ones(201), coords={'E': AxisCoord(2., -200., 'meV')})
        self.assertEqual(resolve_windows(pkt, {'window_mode': 'split'})[0], [[-60., 0.], [0., 60.]])
        self.assertEqual(resolve_windows(pkt, {'window_mode': 'default'})[0], [[-60., 60.]])
        self.assertEqual(len(resolve_windows(pkt, {'window_mode': 'split'}, positive_only=True)[0]), 2)

    def test_powerlaw_absolute_multiwindows_nonlast_axis_no_integrated_map_and_no_invented_support(self):
        energy = np.arange(100., 201.)
        signal = 1e7 * energy ** -2
        raw = np.stack([signal, signal * 2, np.full_like(signal, np.nan)], axis=1)
        pkt = DataPacket('power', axes=['E', 'x'], data=raw, coords={'E': AxisCoord(1., 100., 'eV')})
        params = BLOCK_REGISTRY['powerlaw_background'].default_params()
        params.update(primary_windows=[[110000., 120000.], [140000., 150000.]], window_mode='manual')
        out = _compute_powerlaw(pkt, params, {})
        np.testing.assert_allclose(out.background[10:, :2], raw[10:, :2], atol=1e-10)
        self.assertTrue(np.isnan(out.background[:, 2]).all())
        self.assertTrue(np.isnan(out.data[:, 2]).all())
        self.assertEqual(out.meta['pl_info']['fit_channels'], 22)
        self.assertEqual(out.meta['window_editor']['primary'], params['primary_windows'])
        with patch('workbench.blocks.spectral_blocks.make_image_figure') as image, patch('workbench.blocks.spectral_blocks.make_spectra_figure') as spectra:
            _render_powerlaw(out, params, {})
        image.assert_not_called()
        self.assertEqual(len(spectra.call_args_list), 2)
        self.assertNotIn('signal_win_pct', params)
        self.assertNotIn('map_cmap', params)
        paused = _compute_powerlaw(pkt, {**params, 'primary_windows': ''}, {})
        self.assertTrue(paused.meta['unavailable'])

    def test_full_range_display_extrapolates_only_for_view_and_crop_is_opt_in(self):
        from workbench.zlp_toolbox import compute_background
        e = np.arange(100., 201.)
        values = np.exp(7. - .015 * e + .00001 * e ** 2)
        raw = DataPacket('display', axes=['E'], data=values, coords={'E': AxisCoord(1., 100., 'meV')})
        params = BLOCK_REGISTRY['zlp_exppoly2'].default_params()
        params.update(primary_windows=[[120., 130.], [160., 170.]], window_mode='manual')
        out = compute_background(raw, params, {}, method='exppoly2')
        science = out.data.copy()
        self.assertTrue(np.isnan(out.background[e < 120]).all())
        view = spectrum_preview(out, raw, {}, params=params)
        self.assertEqual(view['display']['lo'], 100.)
        self.assertTrue(all(v is not None for v in view['curves']['拟合谱']))
        self.assertTrue(view['extrapolated'][0])
        self.assertIn('显示外推', view['note'])
        restricted = spectrum_preview(out, raw, {}, params={**params, 'display_from_fit_start': True})
        self.assertEqual(restricted['display']['lo'], 120.)
        np.testing.assert_array_equal(out.data, science)

    def test_temporary_window_preview_fits_only_selected_trace_without_mutating_graph_or_descendants(self):
        from workbench.zlp_toolbox import compute_background
        e = np.arange(100., 201.)
        signal = np.exp(7. - .015 * e + .00001 * e ** 2)
        raw = DataPacket('preview', axes=['y', 'x', 'E'], data=np.broadcast_to(signal, (2, 3, len(e))).copy(),
                         haadf=np.ones((2, 3)), coords={'E': AxisCoord(1., 100., 'meV')})
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            root = engine._create_node('ingest_synchronized', None)
            fit = engine._create_node('zlp_exppoly2', root.node_id, {'primary_windows': [[120., 130.], [160., 170.]]})
            child = engine._create_node('eels_spatial_integrate', fit.node_id)
            official = compute_background(raw, fit.params, {}, method='exppoly2')
            engine.cached_packets.update({root.node_id: raw, fit.node_id: official, child.node_id: official})
            recipe = engine.export_recipe_dict()
            before = official.data.copy()
            with patch.object(BLOCK_REGISTRY['eels_spatial_integrate'], 'compute_fn', side_effect=AssertionError('downstream must not run')):
                preview = engine.spectrum_preview(fit.node_id, {'y': 0, 'x': 1}, [[125., 135.], [165., 175.]])
            self.assertTrue(preview['preview_only'])
            self.assertIn('局部临时预拟合', preview['note'])
            self.assertEqual(preview['indices'], {'y': 0, 'x': 1})
            self.assertEqual(engine.export_recipe_dict(), recipe)
            self.assertIs(engine.cached_packets[child.node_id], official)
            np.testing.assert_array_equal(official.data, before)
            paused = official.copy_with(meta={**official.meta, 'unavailable': True})
            engine.cached_packets[fit.node_id] = paused
            with patch.object(engine, 'execute_dirty', side_effect=AssertionError('display must not propagate')):
                info = engine.update_node_params(fit.node_id, {'display_from_fit_start': True})
            self.assertEqual(info['mode'], 'light_unavailable')
            self.assertIs(engine.cached_packets[fit.node_id], paused)
            self.assertIs(engine.cached_packets[child.node_id], official)

    def test_pooled_pearson_preview_matches_formal_fit_not_a_refit_of_the_selected_trace(self):
        from workbench.blocks.spectral_blocks import _compute_pearson_bg
        from workbench.kernels.fitting_kk import fit_pearson_background_1d
        e = np.arange(-70., 71.)
        data = np.empty((2, len(e), 3))
        for z in range(2):
            for q in range(3):
                data[z, :, q] = 12 + (700 + 200 * z + 80 * q) * (1 + ((e - q) / (4 + z + 2 * q)) ** 2) ** -2
        data[0, 58:61, 1] = np.nan
        data[1, :, 2] = np.nan
        raw = DataPacket('pearson-preview', axes=['z', 'E', 'q'], data=data,
                         coords={'E': AxisCoord(1., -70., 'meV')})
        original = [[-30., -10.], [10., 30.]]
        changed = [[-35., -8.], [12., 40.]]
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            root = engine._create_node('ingest_synchronized', None)
            fit = engine._create_node('pearson_background', root.node_id, {'primary_windows': original})
            child = engine._create_node('eels_spatial_integrate', fit.node_id)
            official = _compute_pearson_bg(raw, fit.params, {})
            engine.cached_packets.update({root.node_id: raw, fit.node_id: official, child.node_id: official})
            recipe, before = engine.export_recipe_dict(), official.data.copy()
            for windows in (original, changed):
                params = {**fit.params, 'primary_windows': windows, 'window_mode': 'manual'}
                committed = _compute_pearson_bg(raw, params, {})
                for indices in ({'z': 0, 'q': 1}, {'z': 1, 'q': 0}, {'z': 1, 'q': 2}):
                    with self.subTest(windows=windows, indices=indices):
                        expected = spectrum_preview(committed, raw, indices, params=params)
                        with patch.object(engine, 'execute_dirty', side_effect=AssertionError('preview must not run graph')), \
                             patch('workbench.blocks.spectral_blocks.fit_pearson_background_1d', wraps=fit_pearson_background_1d) as solver, \
                             patch('workbench.blocks.spectral_blocks.np.nanmean', wraps=np.nanmean) as pool:
                            preview = engine.spectrum_preview(fit.node_id, indices, windows)
                        pool.assert_not_called()  # reuse the current packet's 1D input, not its old fitted shape
                        self.assertEqual(preview['indices'], indices)
                        self.assertEqual(preview['display'], expected['display'])
                        self.assertTrue(preview['preview_only'])
                        for name in expected['curves']:
                            np.testing.assert_allclose(np.asarray(preview['curves'][name], dtype=float),
                                                       np.asarray(expected['curves'][name], dtype=float),
                                                       rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=name)
                        self.assertEqual(solver.call_count, 1)
                        np.testing.assert_array_equal(solver.call_args.args[1], official.meta['pearson_raw_1d'])
                        self.assertEqual(preview['fit_scope'], 'pooled_shape_local_scale')
                        self.assertIn('均谱', preview['note'])
            self.assertEqual(engine.export_recipe_dict(), recipe)
            self.assertIs(engine.cached_packets[fit.node_id], official)
            self.assertIs(engine.cached_packets[child.node_id], official)
            np.testing.assert_array_equal(official.data, before)
            np.testing.assert_array_equal(raw.data, data)
            # Paused nodes can inherit another fit's metadata. Never reuse that mean.
            paused = official.copy_with(meta={**official.meta, 'unavailable': True,
                                              'pearson_raw_1d': np.full(len(e), 999.)})
            engine.cached_packets[fit.node_id] = paused
            expected = spectrum_preview(committed, raw, {'z': 0, 'q': 1}, params=params)
            preview = engine.spectrum_preview(fit.node_id, {'z': 0, 'q': 1}, changed)
            for name in expected['curves']:
                np.testing.assert_allclose(np.asarray(preview['curves'][name], dtype=float),
                                           np.asarray(expected['curves'][name], dtype=float),
                                           rtol=1e-12, atol=1e-12, equal_nan=True)
            self.assertIs(engine.cached_packets[fit.node_id], paused)

    def test_pearson_preview_of_one_dimensional_input_keeps_the_formal_unscaled_fit(self):
        from workbench.blocks.spectral_blocks import _compute_pearson_bg
        e = np.arange(-70., 71.)
        values = 15 + 1000 * (1 + (e / 6) ** 2) ** -2 + 3 * np.sin(e)
        raw = DataPacket('one-pearson', axes=['E'], data=values, coords={'E': AxisCoord(.001, -.07, 'eV')})
        windows = [[-30., -10.], [10., 30.]]
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            root = engine._create_node('ingest_synchronized', None)
            fit = engine._create_node('pearson_background', root.node_id, {'primary_windows': windows})
            official = _compute_pearson_bg(raw, fit.params, {})
            engine.cached_packets.update({root.node_id: raw, fit.node_id: official})
            expected = engine.spectrum_preview(fit.node_id)
            preview = engine.spectrum_preview(fit.node_id, {}, windows)
            self.assertEqual(preview['curves'], expected['curves'])

    def test_auto_ev_mev_is_display_only_and_images_include_calibrated_axes(self):
        from workbench.plotting import energy_display_scale
        self.assertEqual(energy_display_scale(np.array([-.1, .2]), 'eV'), (1000., 'meV'))
        self.assertEqual(energy_display_scale(np.array([400000., 600000.]), 'meV'), (.001, 'eV'))
        self.assertEqual(energy_display_scale(np.array([510., 500.]), 'eV'), (1., 'eV'))
        self.assertEqual(energy_display_scale(np.array([500000., 509999.]), 'meV'), (1., 'meV'))
        self.assertEqual(energy_display_scale(np.array([1., 2.]), 'ch'), (1., 'ch'))
        raw = DataPacket('calibrated', axes=['y', 'x', 'E'], data=np.ones((2, 3, 8)), haadf=np.ones((2, 3)),
                         coords={'y': AxisCoord(.5, 2., 'nm'), 'x': AxisCoord(.2, 4., 'nm'), 'E': AxisCoord(.01, 400., 'eV')})
        result = spectrum_preview(raw, raw, {}, background=False)
        self.assertEqual(result['display']['energy_unit'], 'meV')  # narrow span at high offset
        self.assertEqual(result['display']['x_factor'], 1.)
        self.assertEqual(result['haadf']['x_coord'], {'scale': .2, 'offset': 4., 'unit': 'nm'})
        self.assertIn('(nm)', result['haadf']['x_label'])

    def test_legacy_import_figure_selection_migrates_to_local_without_losing_page(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            engine.load_recipe_dict({'nodes': [
                {'node_id': 'root', 'parent_id': None, 'block_id': 'ingest_synchronized',
                 'checked_figures': {'raw_mean_eels': 3}},
                {'node_id': 'out', 'parent_id': 'root', 'block_id': 'export_sink',
                 'params': {'figure_keys': ['root::raw_mean_eels']}}]})
            self.assertEqual(engine.nodes['root'].checked_figures, {'raw_local_eels': 3})
            self.assertEqual(engine.nodes['out'].params['figure_keys'], ['root::raw_local_eels'])
            self.assertFalse(list(engine.recipes_dir.iterdir()))

    def test_engine_preserves_old_percentage_params_and_function_names(self):
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            old = engine._create_node('powerlaw_background', None, {'win_lo_pct': 20., 'win_hi_pct': 35.})
            self.assertEqual(old.params['window_mode'], 'legacy')
            self.assertEqual(engine._create_node('powerlaw_background', None).params['window_mode'], 'split')
        for bid in ['zlp_exppoly2', 'zlp_exppoly3', 'zlp_exppoly4']:
            self.assertIn('C·e^', BLOCK_REGISTRY[bid].title)
        self.assertEqual(BLOCK_REGISTRY['zlp_power'].title, 'C·x^p')


if __name__ == '__main__':
    unittest.main()
