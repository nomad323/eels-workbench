"""Synthetic controls for the unified ZLP block. No project data or fitted thresholds."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from workbench.background_scope import MODE, RANGES, SEGMENTED
from workbench.blocks import catalog_blocks, load_builtin_blocks
from workbench.block_spec import BLOCK_REGISTRY
from workbench.engine import WorkbenchEngine
from workbench.kernels import large_arrays, spectral
from workbench.kernels.npy_io import AxisCoord
from workbench.kernels.signal_regions import signal_candidates
from workbench.packet import DataPacket
from workbench.recipe_graph import node_params
from workbench.zlp_models import LEGACY


def packet(e, data, axes=('E',), **kw):
    return DataPacket('synthetic', axes=list(axes), data=data,
                      coords={'E': AxisCoord((e[1]-e[0]) / 1000., e[0]/1000., 'eV')}, **kw)


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()
        self.block = BLOCK_REGISTRY['zlp_fit']
        self.e = np.arange(-100., 101.)
        self.y = 12. + 1000. / (1 + (self.e / 7)**2)

    def apply(self, pkt, ctx=None, **params):
        return self.block.compute_fn(pkt, node_params('zlp_fit', params), ctx or {})

    def test_catalog_and_parity_with_independent_legacy_recipes(self):
        self.assertEqual([b.block_id for b in catalog_blocks() if b.category == 'zlp'], ['zlp_fit'])
        options = next(p.options for p in self.block.params if p.name == 'fit_model')
        self.assertEqual({o['value'] for o in options}, set(LEGACY.values()))
        for bid, model in LEGACY.items():
            with self.subTest(model=model):
                y = self.y if model != 'power' else 100. / np.maximum(self.e, 1.)
                pkt = packet(self.e, np.vstack((y, 2 * y)).astype('f4'), ('x', 'E'))
                ctx = {'vacuum_packet': packet(self.e, y)}
                expected = BLOCK_REGISTRY[bid].compute_fn(pkt, node_params(bid, {}), ctx)
                out = self.apply(pkt, ctx, fit_model=model)
                self.assertFalse(out.meta['unavailable'])
                self.assertFalse(out.meta['zlp_fit']['physical_acceptance'])
                np.testing.assert_allclose(out.data, expected.data, atol=1.e-10)
                np.testing.assert_allclose(out.background, expected.background, atol=1.e-10)
                self.assertNotIn('correction', out.meta['zlp_fit'])

    def test_graph_model_switch_separates_bounds_and_drops_hidden_reference(self):
        with TemporaryDirectory() as folder:
            g = WorkbenchEngine(folder, manual_execution=True)
            main, ref = [g._create_node('ingest_synchronized', None) for _ in range(2)]
            n = g._create_node('zlp_fit', main.node_id, {'fit_model':'vacuum', 'ref_node_id':ref.node_id})
            self.assertIn(ref.node_id, g._dependencies(n))
            def visible():
                return {s['name'] for s in g.parameter_context(n.node_id)['params_schema'] if s['kind'] != 'hidden'}
            self.assertIn('ref_node_id', visible())
            self.assertNotIn('max_gamma_mev', visible())
            g.update_node_params(n.node_id, {'fit_model':'power', 'power_upper_bounds':'[7,22]'})
            self.assertEqual(g._dependencies(n), [main.node_id])
            self.assertNotIn('ref_node_id', visible())
            self.assertNotIn('spline_nodes', visible())
            g.update_node_params(n.node_id, {'fit_model':'toolbox-pearson','refine':True})
            self.assertIn('toolbox_pearson_upper_bounds', visible())
            self.assertNotIn('power_upper_bounds', visible())
            self.assertIn('quiet_windows', visible())
            self.assertNotIn('negative_weight', visible())
            g.update_node_params(n.node_id, {'fit_model':'power','guard_negative':True})
            self.assertIn('negative_weight', visible())
            self.assertEqual(n.params['power_upper_bounds'], '[7,22]')
            self.assertFalse(n.params['ref_node_id'])

    def test_signal_detector_null_injection_scale_reversal_and_gap(self):
        e = np.arange(-160., 161.)
        def detect(x, y):
            return signal_candidates(x, y, smooth=9, sigma=4., padding=3, core=5)
        hits = false = 0
        for seed in range(20):
            raw = 20 + 15000 / (1+(e/6)**2) + np.random.default_rng(seed).normal(0, 1.5, len(e))
            false += bool(detect(e, raw).any())
            y = raw + 15*np.exp(-.5*((e-60)/4)**2)
            mask = detect(e, y)
            hits += bool(mask[e == 60].all())
            np.testing.assert_array_equal(mask, detect(e[::-1], (y * .0001)[::-1])[::-1])
            self.assertFalse(mask[abs(e) <= 5].any())
        self.assertGreaterEqual(hits, 18)
        self.assertLessEqual(false, 2)
        y[e > 60] = np.nan
        self.assertFalse(detect(e, y)[e > 60].any())
        hot = np.ones_like(e); hot[185] = 1.e6
        self.assertFalse(detect(e, hot).any())

    def test_auto_uses_scoped_mean_and_is_not_a_signal_certification(self):
        e = self.e
        y = np.stack([self.y + 55 * np.exp(-.5*((e-c)/3)**2) for c in (43, -47)])
        p = packet(e, y, ('q','E'))
        out = self.apply(p, **{MODE:SEGMENTED, RANGES:[[0,1]]}, window_mode='auto', default_half_channels=90,
                         fit_model='exppoly3', refine=True)
        editor = out.meta['window_editor']
        self.assertTrue(any(a < 43 < b for a,b in editor['detected']))
        self.assertFalse(any(a < -47 < b for a,b in editor['detected']))
        self.assertTrue(out.warnings)
        self.assertFalse(out.meta['toolbox_zlp']['main']['primary']['fit_mask'][0,143])
        np.testing.assert_array_equal(out.data[1], y[1]); self.assertTrue(np.isnan(out.background[1]).all())
        self.assertTrue(np.isfinite(out.data[0,143]))

    def test_multinode_preserves_injected_peak_and_signed_noise(self):
        e = self.e
        base = 100 * np.exp(-.005 * e + .07 * np.cos(e / 28))
        bump = np.where(abs(e-30) <= 15, 7 * np.exp(-.5*((e-30)/4)**2), 0.)
        pars = dict(fit_model='exppoly2', primary_windows=[[-96, 90]], protect_windows=[[15,45]],
                    quiet_windows=[[-12,5]], spline_nodes=11, spline_smooth=.01, spline_ridge=.001)
        plain = self.apply(packet(e, base+bump), **pars)
        ref = self.apply(packet(e, base), refine=True, **pars)
        fit = self.apply(packet(e, base+bump), refine=True, **pars)
        np.testing.assert_allclose(fit.background, ref.background, atol=1e-10)
        test = abs(e) < 80
        np.testing.assert_allclose((fit.data-ref.data)[test], bump[test], atol=1e-10)
        self.assertLess(np.nanmean(abs(fit.background-base)), .5*np.nanmean(abs(plain.background-base)))
        self.assertTrue(np.nanmin(fit.data) < 0)
        ratio = (fit.background/plain.background)[test]
        self.assertTrue(((ratio >= .8) & (ratio <= 1.25)).all())
        self.assertTrue(np.isnan(fit.data[0]))

    def test_protection_excludes_seed_floor_and_solver_scaling_on_all_models(self):
        # A very bright signal can change the seed, normalization and bound
        # even if it never enters the least-squares data term.
        e = self.e
        for model in LEGACY.values():
            with self.subTest(model=model):
                y = self.y if model != 'power' else 1000. / np.maximum(e, 1.)
                params = dict(fit_model=model, primary_windows=[[1,85]] if model == 'power' else [[-85,85]],
                              protect_windows=[[28,46]], refine=True, guard_negative=True, noise_level=1.)
                def run(amplitude):
                    curve = y + amplitude * ((e >= 28) & (e <= 46))
                    return self.apply(packet(e, curve), {'vacuum_packet':packet(e, y)}, **params)
                before, after = run(0), run(1.e6)
                self.assertTrue(np.isfinite(after.background[135]))
                np.testing.assert_allclose(after.background, before.background, atol=1e-9)
                self.assertAlmostEqual(after.data[135] - before.data[135], 1.e6)

    def test_pearson_preserves_unmodified_pooled_profile_for_attached_curves(self):
        p = packet(self.e, self.y, series={'attached': self.y.copy()})
        params = dict(primary_windows=[[-80,-7],[7,80]], protect_windows=[[22,32]])
        base = self.apply(p, **params)
        corrected = self.apply(p, refine=True, **params)
        np.testing.assert_allclose(corrected.meta['pearson_bg_1d'], base.background)
        np.testing.assert_allclose(corrected.meta['pearson_res_1d'], base.data)
        cube = self.apply(packet(self.e,self.y[None,:],('x','E')), refine=True, **params)
        np.testing.assert_allclose(corrected.series['attached'], cube.data[0], atol=1.e-10)

    def test_numerical_constraints_optional_and_no_residual_clipping(self):
        e = self.e
        y = np.full_like(e, 100.); y[110:121] = 60.
        params = dict(fit_model='exppoly2', primary_windows=[[-80,-35],[35,80]], refine=True)
        plain = self.apply(packet(e,y), **params)
        guarded = self.apply(packet(e,y), guard_negative=True, noise_level=.5, **params)
        self.assertGreater(guarded.data[115], plain.data[115])
        self.assertLess(guarded.data[115], 0)
        upward = np.exp(.01*e+4.)
        constrained = self.apply(packet(e,upward), monotone_tail=True, monotone_weight=100., **params)
        self.assertLess(constrained.background[165] / constrained.background[120], upward[165] / upward[120])
        with self.assertRaisesRegex(ValueError, '重叠'):
            self.apply(packet(e,y), protect_windows=[[0,10]], quiet_windows=[[5,15]], **params)
        with self.assertRaisesRegex(ValueError, '节点'):
            self.apply(packet(e,y), spline_nodes=1234567, **params)
        paused = self.apply(packet(e,y), protect_windows=[[-100,100]], **params)
        self.assertTrue(paused.meta['unavailable']); self.assertIsNone(paused.background)

    def test_mapped_strided_nonlast_energy_missing_and_companions(self):
        e = self.e[::-1]
        cube = np.broadcast_to(self.y[::-1], (3,4,2,len(e))).astype('f4').transpose(0,3,1,2)
        cube[1,:,1,0] = np.nan; cube[1,72,3,0] = np.nan
        original = cube.copy()
        p = packet(e, cube, ('y','E','x','q'), series={'example':cube[0,:,0,0].copy()}, haadf=np.ones((3,4)))
        params = dict(fit_model='exppoly3', refine=True, guard_negative=True, monotone_tail=True,
                      primary_windows=[[-85,-20],[20,85]], protect_windows=[[37,51]])
        oracle = self.apply(p, **params)
        with patch.object(large_arrays,'MAP_BYTES',1), patch.object(spectral,'_TILE_VALUES',401):
            out = self.apply(p, **params)
        np.testing.assert_allclose(out.data, oracle.data, atol=1e-9)
        np.testing.assert_allclose(out.series['example'], out.data[0,:,0,0], atol=1e-9)
        self.assertIs(out.haadf, p.haadf)
        self.assertTrue(np.isnan(out.data[1,:,1,0]).all()); self.assertTrue(np.isnan(out.data[1,72,3,0]))
        self.assertTrue(out.warnings)
        np.testing.assert_equal(cube, original)
        np.testing.assert_equal(np.isfinite(out.background), out.meta['toolbox_zlp']['main']['primary']['background_valid'])
        self.assertEqual(out.meta['zlp_fit']['correction']['main']['coefficients'].shape, (3,4,2,8))

    def test_positive_mixture_on_reversed_grid_protects_signal_and_keeps_zeros(self):
        e = np.arange(150.25, -20., -1.)
        bg = sum(i*(100/np.maximum(e, 1.))**p for i, p in zip([2., .8, .2], (2, 3, 4)))
        peak = ((e >= 51) & (e <= 62)) * 17.
        y = np.stack([bg, bg + peak, bg.copy(), bg.copy()], axis=1)
        y[(e > 130) & (e < 131), 2] = 0.
        y[(e > 120), 3] = np.nan
        before = y.copy()
        p = packet(e, y, ('E', 'x'), series={'extra': bg + peak})
        opts = dict(fit_model='power', power_mode='mixture', window_mode='manual',
                    primary_windows=[[16, 64], [120, 145]], protect_windows=[[25, 66]])
        out = self.apply(p, **opts)
        diag = out.meta['toolbox_zlp']['main']['primary']
        self.assertEqual(diag['success'].tolist(), [True, True, True, False])
        self.assertTrue(diag['fit_mask'][(e > 130) & (e < 131), 2].all())
        self.assertLess(out.data[(e > 130) & (e < 131), 2].item(), 0)
        valid = (e >= 16) & (e <= 145)
        np.testing.assert_allclose(out.data[valid, 1], peak[valid], atol=1.e-9)
        np.testing.assert_allclose(out.series['extra'], out.data[:, 1])
        np.testing.assert_allclose(out.background[:, 0], out.background[:, 1])
        self.assertTrue(np.isnan(out.data[~valid]).all())
        self.assertTrue(np.isnan(out.data[:, 3]).all())
        np.testing.assert_array_equal(y, before)
        for bad in [np.zeros_like(bg), -bg]:
            self.assertTrue(self.apply(packet(e, bad), **opts).meta['unavailable'])
        self.assertTrue(self.apply(packet(e, bg), **dict(opts, primary_windows=[[16, 22]])).meta['unavailable'])

    def test_positive_mixture_controls_and_drag_are_local_and_non_extrapolated(self):
        e = self.e
        p = packet(e, np.array([100., 500.])[:, None] / np.maximum(e, 1.)**2, ('q', 'E'))
        with TemporaryDirectory() as tmp:
            g = WorkbenchEngine(Path(tmp))
            root = g._create_node('ingest_synchronized', None)
            fit = g._create_node('zlp_fit', root.node_id, dict(fit_model='power', power_mode='mixture',
                                  window_mode='manual', primary_windows=[[10, 18], [80, 95]]))
            names = {s['name'] for s in g.parameter_context(fit.node_id)['params_schema'] if s['kind'] != 'hidden'}
            self.assertIn('mixture_steps', names)
            self.assertNotIn('power_upper_bounds', names)
            out = self.block.compute_fn(p, fit.params, {})
            g.cached_packets.update({root.node_id:p, fit.node_id:out})
            intervals = [[13, 19], [78, 90]]
            draft = g.spectrum_preview(fit.node_id, {'q':1}, intervals)
            formal = self.block.compute_fn(p, dict(fit.params, primary_windows=intervals), {})
            np.testing.assert_allclose(np.asarray(draft['curves']['拟合谱'], float), formal.background[1], atol=1.e-10)
            self.assertFalse(np.any(draft['extrapolated']))
            self.assertIs(g.cached_packets[fit.node_id], out)

    def test_q_pearson_drag_has_same_refinement_as_full_grid(self):
        e = self.e
        p = packet(e, 12.+1200./(1+(e/np.array([5.,20.,8.])[:,None])**2), ('q','E'))
        with TemporaryDirectory() as tmp:
            g = WorkbenchEngine(Path(tmp))
            root = g._create_node('ingest_synchronized', None)
            fit = g._create_node('zlp_fit',root.node_id, {MODE: SEGMENTED, RANGES:[[0,1],[2,3]],
                                  'refine':True, 'protect_windows':[[25,35]]})
            out = self.block.compute_fn(p,fit.params,{})
            g.cached_packets.update({root.node_id:p,fit.node_id:out})
            intervals = [[-75,-10],[10,75]]
            draft = g.spectrum_preview(fit.node_id,{'q':2},intervals)
            formal = self.block.compute_fn(p,dict(fit.params,primary_windows=intervals),{})
            np.testing.assert_allclose(np.asarray(draft['curves']['拟合谱'], float), formal.background[2], atol=1e-10)
            self.assertFalse(np.any(draft['extrapolated']))
            self.assertIn('未扣背底',g.spectrum_preview(fit.node_id,{'q':1},intervals)['background_skipped'])
            self.assertIs(g.cached_packets[fit.node_id],out)
