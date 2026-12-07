"""Scoped background subtraction and replay on synthetic q grids only."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workbench.background_scope import MODE, RANGES, SEGMENTED
from workbench.block_spec import BLOCK_REGISTRY
from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import AxisCoord, scan_synchronized_directory
from workbench.linked_output import FIT, RESIDUAL, make_export
from workbench.packet import DataPacket
from workbench.spectrum_preview import FIT_BLOCKS, spectrum_preview


class BackgroundScopeTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()

    def test_all_fit_blocks_default_to_full_grid_and_reject_invalid_ranges(self):
        packet = DataPacket('q', axes=['q', 'E'], data=np.ones((4, 10)),
                            coords={'E': AxisCoord(unit='meV')})
        for block_id in FIT_BLOCKS:
            block = BLOCK_REGISTRY[block_id]
            with self.subTest(block=block_id):
                params = block.default_params()
                self.assertEqual(params[MODE], 'all')
                self.assertEqual(params[RANGES], [])
                for bad in ([[2, 2]], [[0, 3], [2, 4]], [[1, 5]], [[-1, 1]], [[False, 1]], [[0, 1.5]], 'not a list'):
                    with self.assertRaisesRegex(ValueError, 'q 选区'):
                        block.compute_fn(packet, {**params, MODE: SEGMENTED, RANGES: bad}, {})
                with self.assertRaisesRegex(ValueError, '需要 q 轴'):
                    block.compute_fn(packet.copy_with(data=packet.data[0], axes=['E']),
                                     {**params, MODE: SEGMENTED}, {})
                paused = block.compute_fn(packet, {**params, MODE: SEGMENTED}, {})
                self.assertTrue(paused.meta['unavailable'])
                self.assertIs(paused.data, packet.data)
                self.assertIn('尚无 q 选区', block.render_fn(paused, params, {})[3])
        self.assertNotIn(MODE, BLOCK_REGISTRY['fourier_kk_transform'].default_params())

    def test_selected_fit_matches_compact_input_on_nonlast_energy_axis(self):
        e = np.arange(-70., 71.)
        amps = np.arange(7.) * 30 + 300
        data = np.exp(-.2 * ((e[:, None] - 5.) / 100.) ** 2) * amps
        data = np.stack([data, data * 1.5])
        data[0, 0, 0] = np.nan  # existing missing value outside the selection
        data[0, :, 5] = np.nan  # completely missing selected spectrum
        original = data.copy()
        q_coord = AxisCoord(-.2, 1., '1/Å', (0, 1, 3, 4, 7, 8, 9))
        pkt = DataPacket('q', axes=['z', 'E', 'q'], data=data, haadf=np.array([1., 2.]),
                         coords={'E': AxisCoord(1., -70., 'meV'), 'q': q_coord},
                         masks={'scan': np.ones(2, bool)}, series={'no q': data[1,:,0]})
        block = BLOCK_REGISTRY['zlp_exppoly2']
        defaults = {**block.default_params(), 'primary_windows': [[-35., -10.], [10., 35.]]}
        selected, untouched = [1, 2, 5, 6], [0, 3, 4]
        out = block.compute_fn(pkt, {**defaults, MODE: SEGMENTED, RANGES: [[5, 7], [1, 3]]}, {})
        compact = pkt.copy_with(data=data[..., selected], coords={**pkt.coords, 'q': q_coord.selected(7, selected)}, series={})
        full = block.compute_fn(compact, defaults, {})
        np.testing.assert_allclose(out.data[..., selected], full.data, equal_nan=True)
        np.testing.assert_allclose(out.background[..., selected], full.background, equal_nan=True)
        np.testing.assert_array_equal(out.data[..., untouched], data[..., untouched])
        self.assertTrue(np.isnan(out.background[..., untouched]).all())
        self.assertTrue(np.isnan(out.data[0, :, 5]).all())
        self.assertEqual(out.meta[RANGES], [[1, 3], [5, 7]])
        self.assertEqual(out.axes, pkt.axes)
        np.testing.assert_array_equal(out.axis_values('q'), pkt.axis_values('q'))
        self.assertIs(out.haadf, pkt.haadf)
        self.assertIs(out.masks['scan'], pkt.masks['scan'])
        self.assertNotIn('no q', out.series)
        self.assertTrue(any('没有 q 轴' in warning for warning in out.warnings))
        np.testing.assert_array_equal(pkt.data, original)
        inside = spectrum_preview(out, pkt, {'z': 1, 'q': 6})
        expected = spectrum_preview(full, compact, {'z': 1, 'q': 3})
        self.assertEqual(inside['curves'], expected['curves'])
        self.assertTrue(any(inside['extrapolated']))
        self.assertEqual(out.meta['toolbox_zlp']['main']['attempted'].shape, (2, 4))
        whole = block.compute_fn(pkt, {**defaults, RANGES: [[5, 7]]}, {})  # saved intervals ignored in full mode
        unconfigured = block.compute_fn(pkt, {k: v for k, v in defaults.items() if k not in (MODE, RANGES)}, {})
        np.testing.assert_array_equal(whole.data, unconfigured.data)

    def test_pearson_uses_the_selected_union_for_formal_and_temporary_fits(self):
        e = np.arange(-70., 71.)
        widths = np.array([4., 20., 6., 3.])[:, None]
        data = 12. + 1200. * (1 + (e / widths) ** 2) ** -2
        pkt = DataPacket('q', axes=['q', 'E'], data=data, coords={'E': AxisCoord(1., -70., 'meV')})
        with tempfile.TemporaryDirectory() as folder:
            g = WorkbenchEngine(folder)
            root = g._create_node('ingest_synchronized', None)
            fit = g._create_node('pearson_background', root.node_id, {MODE: SEGMENTED, RANGES: [[0, 1], [2, 3]],
                'primary_windows': [[-30., -10.], [10., 30.]]})
            block = BLOCK_REGISTRY[fit.block_id]
            formal = block.compute_fn(pkt, fit.params, {})
            g.cached_packets.update({root.node_id: pkt, fit.node_id: formal})
            expected_mean = data[[0, 2]].mean(axis=0)
            np.testing.assert_allclose(formal.meta['pearson_raw_1d'], expected_mean)
            draft = [[-40., -10.], [10., 40.]]
            expected = block.compute_fn(pkt, {**fit.params, 'primary_windows': draft}, {})
            inside = g.spectrum_preview(fit.node_id, {'q': 2}, draft)
            np.testing.assert_allclose(inside['curves']['拟合谱'], expected.background[2], rtol=1e-12)
            outside = g.spectrum_preview(fit.node_id, {'q': 1}, draft)
            self.assertEqual(list(outside['curves']), ['原始谱'])
            self.assertIn('未扣背底', outside['background_skipped'])
            self.assertIs(g.cached_packets[fit.node_id], formal)

    def test_vacuum_template_reference_is_unchanged_by_q_selection(self):
        e = np.arange(-60., 61.)
        template = np.exp(-.5 * (e / 3.)**2)
        reference = DataPacket('template', axes=['E'], data=template * 10000.,
                               coords={'E': AxisCoord(1., -60., 'meV')})
        data = template[:, None] * [8000., 4000., 2000.]
        pkt = DataPacket('sample', axes=['E', 'q'], data=data, coords=reference.coords)
        block = BLOCK_REGISTRY['zlp_vacuum']
        params = {**block.default_params(), MODE: SEGMENTED, RANGES: [[1, 2]], 'ref_node_id':'ref'}
        result = block.compute_fn(pkt, params, {'node_packets': {'ref': reference}})
        self.assertFalse(result.meta['unavailable'])
        np.testing.assert_allclose(result.data[:, 1], 0., atol=1e-6)
        np.testing.assert_array_equal(result.data[:, [0, 2]], data[:, [0, 2]])
        np.testing.assert_array_equal(reference.data, template * 10000.)
        self.assertEqual(result.meta['toolbox_zlp']['template']['node_id'], 'ref')

    def test_all_fit_blocks_offer_the_same_input_overview_in_both_scopes(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        g = WorkbenchEngine(folder, manual_execution=True)
        root = g._create_node('ingest_synchronized', None)
        pkt = DataPacket('q', axes=['x', 'E', 'q'], data=np.arange(60.).reshape(2, 10, 3),
                         coords={'E': AxisCoord(2., -10., 'meV'), 'q': AxisCoord(.3, -1., '1/Å')})
        g.cached_packets[root.node_id] = pkt
        expected = None
        for block_id in sorted(FIT_BLOCKS):
            fit = g._create_node(block_id, root.node_id)
            for scope in ('all', SEGMENTED):
                with self.subTest(block=block_id, scope=scope):
                    g.update_node_params(fit.node_id, {MODE: scope})
                    node = next(n for n in g.serialize_state()['nodes'] if n['node_id'] == fit.node_id)
                    self.assertTrue(node['geometry_editor'])
                    guide = g.geometry_editor(fit.node_id)
                    self.assertTrue(guide['background_overview'])
                    self.assertEqual([(a['axis'], a['size']) for a in guide['grid']], [('q', 3), ('E', 10)])
                    self.assertEqual(guide['fixed'], {'x': 1})
                    if expected is None:
                        expected = guide
                    self.assertEqual(guide, expected)
        self.assertIs(g.cached_packets[root.node_id], pkt)

    def test_guide_and_exports_use_original_grid_with_retained_input_and_recipe_reload(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        g = WorkbenchEngine(folder, manual_execution=True)
        e = 100. + np.arange(40)
        h = np.ones((2, 3))
        data = h[:,:,None,None] * (1+np.arange(6)[None,None,:,None]) * (e/100.)**-2
        data[0] = np.nan
        data[0, :, [0, 4, 5], 0] = 1.  # measured, but no in-range fitting support on this line
        f = folder / 'Acquire Synchronized EELS Image 1.npy'
        np.save(f, data)
        f.with_suffix('.json').write_text(json.dumps({'dimensional_calibrations': [
            {'units':'nm'}, {'units':'nm'}, {'units':'1/Å', 'scale':.2, 'offset':-.3}, {'units':'eV','offset':100.}]}))
        np.save(folder / 'Acquire Synchronized HAADF 1.npy', h)
        item, = scan_synchronized_directory(folder)
        root = g.add_root_block(item=item, apply_import=True).node_id
        upstream = g.add_child_block(root, 'eels_spatial_integrate', {'axes':[], 'register_members':False}).node_id
        fit = g.add_child_block(upstream, 'powerlaw_background', {'primary_windows': [[101000, 114000]]}).node_id
        self.assertFalse(g.execute_subtree(upstream)['skipped'])
        g.update_node_params(fit, {MODE: SEGMENTED})
        state = next(n for n in g.serialize_state()['nodes'] if n['node_id']==fit)
        self.assertTrue(state['geometry_editor'])
        self.assertEqual(state['q_background_size'], 6)
        g.update_node_params(fit, {RANGES: [[0, 1], [4, 6]]})
        self.assertFalse(g.execute_subtree(fit)['skipped'])
        self.assertIn(upstream, g.cached_packets)
        self.assertFalse(g.nodes[upstream].released)
        guide = g.geometry_editor(fit)
        self.assertEqual([(axis['axis'], axis['size']) for axis in guide['grid']], [('q',6), ('E',40)])
        self.assertEqual(guide['grid'][0]['unit'], '1/Å')
        result = g.cached_results[fit]
        out = result.packet
        raw = result.raw_input
        np.testing.assert_array_equal(out.data[:,:,1:4], raw.data[:,:,1:4])
        self.assertEqual(out.data.shape, raw.data.shape)
        self.assertTrue(np.isnan(out.data[0]).all())  # no automatic line trimming in scoped mode
        self.assertTrue(np.isnan(out.data[1, :, [0, 4, 5], 0]).all())  # original E-domain limits
        np.testing.assert_allclose(out.data[1, :, [0, 4, 5], 1:], 0., atol=1e-12, equal_nan=False)
        inside = g.spectrum_preview(fit, {'q': 5})
        self.assertTrue(any(inside['extrapolated']))
        for slot in (FIT, RESIDUAL):
            fig = make_export('powerlaw_background', out, g.nodes[fit].params, slot, {'svg','npy'}, {'q': 2}, raw=raw)
            self.assertTrue(fig.svg_bytes)
            self.assertIn('未扣背底', fig.title)
            self.assertEqual(fig.data_description[RANGES], [[0, 1], [4, 6]])
            np.testing.assert_array_equal(fig.data_arrays['data'], raw.data if slot==FIT else out.data)
        recipe = g.export_recipe_dict()
        g.load_recipe_dict(recipe)
        self.assertFalse(g.execute_subtree(fit)['skipped'])
        np.testing.assert_array_equal(g.cached_packets[fit].data, out.data)
        g.update_node_params(fit, {MODE: 'all'})
        self.assertFalse(g.execute_subtree(fit)['skipped'])
        self.assertEqual(g.nodes[fit].params[RANGES], [[0, 1], [4, 6]])
        self.assertNotIn(RANGES, g.cached_packets[fit].meta)
        self.assertNotIn('background_skipped', g.spectrum_preview(fit, {'q': 2}))
