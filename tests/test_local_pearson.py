"""Local elastic fit, count score and the explicit exception to full protection."""
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from workbench.background_scope import MODE, RANGES, SEGMENTED
from workbench.blocks import load_builtin_blocks
from workbench.block_spec import BLOCK_REGISTRY
from workbench.engine import WorkbenchEngine
from workbench.kernels import large_arrays, spectral
from workbench.kernels.adaptive_background import Correction
from workbench.kernels.count_correction import CountCorrection
from workbench.kernels.fitting_kk import pearson, pearson_jacobian
from workbench.recipe_graph import node_params
from tests.test_zlp_fit import packet


class LocalPearsonTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()
        self.block = BLOCK_REGISTRY['zlp_fit']
        self.e = np.arange(-100., 101.)
        self.data = np.array([4. + 3000. / (1 + ((self.e - d) / w)**2)**2
                              for d, w in [(-2., 7.), (0., 8.), (2., 9.)]])

    def apply(self, raw, **params):
        return self.block.compute_fn(raw, node_params('zlp_fit', params), {})

    def test_flat_analytic_jacobian_and_anchor_only_choice(self):
        e = self.e
        p = np.array([7., 0., np.log(30.), np.log(1.5), np.log(1.3)])
        for beta in (2., 3.5, 8.):
            jac = pearson_jacobian(e, p, 1., beta)
            for j in range(len(p)):
                step = 1.e-6 * np.eye(len(p))[j]
                numeric = (pearson(e, p+step, 1., beta) - pearson(e, p-step, 1., beta)) / 2.e-6
                np.testing.assert_allclose(jac[:, j], numeric, atol=2.e-6, rtol=1.e-5)
        y = 2. + pearson(e, p, 1., 4.)
        pars = dict(peak_shape='auto', local_fit='width', primary_windows=[[-99,99]], protect_windows=[[30,45]])
        out = self.apply(packet(e,y), **pars)
        self.assertEqual(out.meta['pearson_info']['beta'], 4.)
        self.assertLess(np.nanmean(abs(out.data)), 2.)
        injected = self.apply(packet(e, y + 1.e6 * ((e>=30)&(e<=45))), **pars)
        np.testing.assert_allclose(out.background, injected.background, atol=1.e-9)

    def test_shift_and_width_recover_shapes_without_moving_raw(self):
        raw = packet(self.e, self.data, ('x','E'))
        args = dict(primary_windows=[[-95,-60],[-17,17],[60,95]], neg_penalty=1.)
        scale = self.apply(raw, **args)
        shift = self.apply(raw, local_fit='shift', **args)
        width = self.apply(raw, local_fit='width', **args)
        near = abs(self.e) < 15
        error = [np.mean(abs(v.data[:,near])) for v in (scale, shift, width)]
        self.assertLess(error[1], .7 * error[0])
        self.assertLess(error[2], error[1])
        diag = width.meta['zlp_fit']['local']['main']
        self.assertTrue(diag['success'].all())
        self.assertTrue(np.all(np.diff(diag['parameters'][:,1:], axis=0) > 0))
        np.testing.assert_allclose((width.background + width.data)[:,near], self.data[:,near])
        self.assertTrue(np.isnan(width.background[:,0]).all())
        limited = self.apply(raw, local_fit='width', local_shift_ch=.25, local_width_ratio=1.01, **args)
        info = limited.meta['zlp_fit']['local']['main']
        self.assertTrue(info['limited'].any())
        self.assertLessEqual(abs(info['parameters'][:,1]).max(), .25)
        self.assertLessEqual(info['parameters'][:,2].max(), 1.01)

    def test_zero_observations_and_symmetric_channel_order(self):
        e = self.e
        cfg = Correction(8, .5, .1, 1.25, 2., 3., 0., 0., 8, 3.)
        def check(x, data, upper):
            spline = CountCorrection(x, [[-100,100]], [[20,60]], [], cfg, inclusive=True,
                                     upper=upper, channels=7, score_cap=3.)
            return spline.fit(data, np.full_like(data, 20.))
        y = np.full((4, len(e)), 20.)
        y[0] = 0.
        y[1, e==40] = 0.
        y[2, (e>=20)&(e<=60)] = 3.
        y[3, e==-30] = -1.
        strict, _, ok, _ = check(e, y, [])
        self.assertEqual(list(ok), [True, True, True, False])
        self.assertTrue(np.isnan(strict[3]).all())
        self.assertTrue((strict[0] < 20.).all())
        np.testing.assert_allclose(strict[1:3], 20.)
        upper = [[20,60]]
        capped = check(e, y, upper)[0]
        np.testing.assert_allclose(capped[1], 20.)  # no single-channel zero target
        self.assertLess(capped[2,e==40].item(), 20.)
        self.assertGreaterEqual(np.nanmin(capped), 16. - 1.e-9)
        reverse = check(e[::-1], y[:,::-1], upper)[0]
        np.testing.assert_allclose(capped, reverse[:,::-1], atol=1.e-10)
        with self.assertRaisesRegex(ValueError, '保护区'):
            check(e, y, [[-10,50]])

    def test_window_is_strict_except_explicit_upper_region_and_gaps(self):
        e = self.e
        args = dict(primary_windows=[[-95,95]], protect_windows=[[22,65]], local_fit='width',
                    refine=True, spline_loss='counts', guard_negative=True, upper_windows=[[24,42]])
        a = self.data.copy()
        a[:, (e>=24)&(e<=42)] = 0.
        a[1,e==35] = np.nan
        def fit(y):
            return self.apply(packet(e, y, ('x','E')), **args)
        before = fit(a)
        strong = fit(a + 1.e4*((e>=43)&(e<=65)))
        self.assertTrue(np.isnan(before.background[1,e==35]).all())
        np.testing.assert_allclose(strong.background, before.background, atol=1.e-10)
        self.assertEqual(before.meta['window_editor']['upper'], [[24.,42.]])
        self.assertTrue(any('独立留出' in w for w in before.warnings))
        for invalid in [dict(local_width_ratio=.8), dict(local_steps=0), dict(flat_beta=9, peak_shape='flat'),
                        dict(upper_channels=1), dict(count_score_cap=0)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.apply(packet(e, a, ('x','E')), **{**args, **invalid})

    def test_preview_q_scope_pooled_shape_attachments_and_mapped_output(self):
        e = self.e
        raw = packet(e, self.data.T, ('E','q'), series={'sample':self.data[2]})
        args = dict(local_fit='width', peak_shape='auto', refine=True, spline_loss='counts',
                    guard_negative=True, upper_windows=[[27,55]], protect_windows=[[20,60]])
        with TemporaryDirectory() as tmp:
            engine = WorkbenchEngine(tmp)
            root = engine._create_node('ingest_synchronized', None)
            node = engine._create_node('zlp_fit',root.node_id,{**args, MODE:SEGMENTED, RANGES:[[0,1],[2,3]]})
            windows = [[-95,95]]
            with patch.object(large_arrays, 'MAP_BYTES', 1), patch.object(spectral, '_TILE_VALUES', 201):
                out = self.block.compute_fn(raw, dict(node.params, primary_windows=windows), {})
            np.testing.assert_equal(out.data[:,1], self.data[1])
            self.assertEqual(out.series, {})  # no q axis on attached traces
            whole = self.apply(raw, primary_windows=windows, **args)
            np.testing.assert_allclose(whole.data[:,2], whole.series['sample'], atol=1.e-9)
            self.assertEqual(out.meta['zlp_fit']['local']['main']['parameters'].shape, (2,3))
            engine.cached_packets.update({root.node_id:raw,node.node_id:out})
            draft = engine.spectrum_preview(node.node_id, {'q':2}, windows)
            np.testing.assert_allclose(np.asarray(draft['curves']['拟合谱'], float), out.background[:,2], atol=1.e-9)
            self.assertIs(engine.cached_packets[node.node_id], out)

    def test_per_q_matches_independent_packets_and_preview_with_unsupported_q(self):
        cube = np.stack([self.data, np.full_like(self.data, np.nan), self.data[:,::-1],
                         7. + 900. / (1 + ((self.e - np.arange(3)[:,None]) / 15)**4)], axis=2)
        raw = packet(self.e, cube, ('x','E','q'))
        params = dict(local_fit='width', peak_shape='auto', refine=True, spline_loss='counts',
                      primary_windows=[[-90,90]], protect_windows=[[30,60]])
        with TemporaryDirectory() as tmp:
            engine = WorkbenchEngine(tmp)
            root = engine._create_node('ingest_synchronized', None)
            node = engine._create_node('zlp_fit',root.node_id,{**params,'pearson_by_q':True,
                                      MODE:SEGMENTED, RANGES:[[0,2],[3,4]]})
            out = self.block.compute_fn(raw, node.params, {})
            diag = out.meta['zlp_fit']
            self.assertEqual(len(diag['q_profiles']), 3)
            self.assertIsNone(diag['q_profiles'][1])
            self.assertTrue(np.isnan(out.data[:,:,1]).all())
            self.assertFalse(diag['local']['main']['success'][:,1].any())
            np.testing.assert_equal(out.data[:,:,2],cube[:,:,2])
            for j, index in [(0,0),(3,2)]:
                expected = self.apply(packet(self.e, cube[:,:,j], ('x','E')), **params)
                np.testing.assert_allclose(out.data[:,:,j], expected.data, atol=1.e-9)
                np.testing.assert_allclose(diag['local']['main']['parameters'][:,index],
                                           expected.meta['zlp_fit']['local']['main']['parameters'])
            engine.cached_packets.update({root.node_id:raw,node.node_id:out})
            draft = engine.spectrum_preview(node.node_id, {'x':1, 'q':3}, params['primary_windows'])
            np.testing.assert_allclose(np.asarray(draft['curves']['拟合谱'],float), out.background[1,:,3],atol=1.e-9)
            metrics = self.block.render_fn(out, node.params, {})[1]
            self.assertIn('平顶 q 数', metrics)

    def test_inspector_and_model_switch(self):
        with TemporaryDirectory() as tmp:
            engine = WorkbenchEngine(tmp, manual_execution=True)
            root = engine._create_node('ingest_synchronized', None)
            node = engine._create_node('zlp_fit', root.node_id)
            def fields(**params):
                engine.update_node_params(node.node_id, params)
                return {p['name'] for p in engine.parameter_context(node.node_id)['params_schema']}
            self.assertNotIn('flat_beta', fields(local_fit='shift'))
            full = fields(peak_shape='auto', local_fit='width', refine=True,
                          spline_loss='counts', guard_negative=True)
            self.assertTrue({'flat_beta','local_width_ratio','upper_windows','count_score_cap'} <= full)
            self.assertNotIn('upper_windows', fields(spline_loss='log'))
            self.assertNotIn('local_fit', fields(fit_model='exppoly2'))
