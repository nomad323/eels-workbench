"""Synthetic block and workflow checks; no imported project files needed."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import AxisCoord, scan_synchronized_directory
from workbench.packet import DataPacket
from workbench.plotting import export_figure_slots
from workbench.scratch_blocks import spectrum_normalize as norm, spectrum_stitch as stitch, logratio_thickness as thick


def packet(y, start=-2., step=1., unit='eV', axes=('E',), **kwargs):
    coords = {a: AxisCoord(.5,0.,'nm') for a in axes}
    coords['E'] = AxisCoord(step,start,unit)
    return DataPacket(sample_id='synth', data=np.asarray(y), axes=list(axes), coords=coords, **kwargs)


def apply(module, p, ref=None, **options):
    config = module.BLOCK_SPEC.default_params()
    config.update(options)
    if ref is not None:
        config['ref_node_id'] = 'ref'
    return module.compute(p,config,{'node_packets':{'ref':ref}})


class QuantitativeTests(unittest.TestCase):
    def test_fractional_logratio_nm_and_reversed_energy(self):
        # E centers -2..2; elastic +/-0.75 contains one whole and two quarter channels.
        row = np.array([1.,2,8,2,3]); data = np.stack([row, row*7])
        p = packet(data[:,::-1].T,2000.,-1000.,'meV',axes=('E','x'))
        t = apply(thick,p,half_ev=.75,lambda_nm=50.)
        np.testing.assert_allclose(t.data, 50*np.log(16/9))
        np.testing.assert_allclose(t.meta['logratio']['I0'], [9,63])
        self.assertEqual(t.axes,['x']); self.assertNotIn('E',t.coords)
        # Truncating measured tail changes interpretation, not data elsewhere.
        s = packet(row)
        r = apply(thick,s,half_ev=.75,total_ev='-2.5..1.5')
        self.assertEqual(r.axes,[]); self.assertAlmostEqual(float(r.data),np.log(13/9))
        with export_figure_slots({'relative_thickness':{'npy'}}):
            figs, *_ = thick.render(r,{},{}); self.assertEqual(figs[0].data_arrays['It'][0],13.)
        self.assertNotIn('logratio',p.meta)

    def test_invalid_thickness_is_not_zero_and_default_is_pending(self):
        p = packet([[0,0,0,0,0], [0,-1,4,-1,0], [1,2,4,np.nan,3], [0,0,2,0,0]], axes=('x','E'))
        t = apply(thick,p,half_ev=.5)
        np.testing.assert_array_equal(t.data, [np.nan,np.nan,np.nan,0.]); self.assertEqual(t.meta['logratio']['failures'],3)
        self.assertTrue(apply(thick,p).meta['unavailable'])
        for bad, kw in [(p.copy_with(background=p.data),{}), (packet([1,1,1],unit='ch'),{}),
                        (p,{'lambda_nm':-1}), (p,{'total_ev':'-1..8'})]:
            with self.assertRaises(ValueError): apply(thick,bad,half_ev=.5,**kw)

    def test_normalization_preserves_sign_companions_and_strict_support(self):
        a = np.array([[1.,-2,1,4,2],[np.nan,1,3,2,-1],[1,1,-2,1,-5]])
        p = packet(a, axes=('x','E'),background=np.ones_like(a)*2, haadf=np.arange(3), series={'stale':a[0]})
        n = apply(norm,p)
        np.testing.assert_allclose(n.data[0],a[0]/6); self.assertTrue(np.isnan(n.data[1:]).all())
        self.assertIs(n.haadf,p.haadf); self.assertFalse(n.series)
        peak = apply(norm,p, method='peak', range_ev='0..1')
        np.testing.assert_allclose(peak.data,a/np.array([4,3,1])[:,None], equal_nan=True)
        bg = apply(norm,p,method='background_sum',range_ev='-0.75..0.75')
        np.testing.assert_allclose(bg.data,a/3); np.testing.assert_allclose(bg.background,2/3)
        rev = packet(a[:,::-1].T,2,-1,axes=('E','x'))
        expected = apply(norm,p,range_ev='-0.75..0.75')
        np.testing.assert_allclose(apply(norm,rev,range_ev='-0.75..0.75').data.T[:,::-1],expected.data)
        with self.assertRaises(ValueError): apply(norm,rev,method='background_sum')
        with self.assertRaises(ValueError): apply(norm,rev,range_ev='-3..1')

    def test_thickness_map_keeps_all_nonenergy_axes_and_masks(self):
        shape=(2,3,4,5); p=packet(np.ones(shape),axes=('t','y','x','E'), masks={'roi':np.ones((3,4),bool)})
        out=apply(thick,p,half_ev=.5)
        self.assertEqual(out.data.shape,shape[:-1]); self.assertIn('roi',out.masks)
        with export_figure_slots({'relative_thickness':{'npy'}}):
            fig=thick.render(out,{},{})[0][0]; self.assertIn('t=0',fig.title)
            self.assertEqual(fig.data_arrays['It'].shape,(3,4))


class StitchTests(unittest.TestCase):
    def test_shift_and_scale_fit_on_fixed_overlap_then_merge_native_counts(self):
        f=lambda x: 7+np.sin(1.3*x)+.1*x**2
        a=np.arange(-2.,8.); b=np.arange(2.,14.)
        p=packet(f(a),a[0]); r=packet(f(b+1)/3,b[0])
        out=apply(stitch,p,r)
        self.assertFalse(out.meta.get('unavailable')); d=out.meta['stitch']
        self.assertAlmostEqual(d['gain'],3.); self.assertAlmostEqual(d['shift'],1.)
        np.testing.assert_allclose(out.data, f(out.axis_values('E')))
        np.testing.assert_array_equal(p.data, f(a)); self.assertNotIn('stitch',r.meta)

    def test_bin_conservation_different_dispersion_axes_and_background(self):
        # Uniform density [-.5,7.5]. Fine bins (step .5) have half the raw counts of coarse bins.
        a = np.array([np.ones(12), 3*np.ones(12)])
        b = np.array([2*np.ones(5), 6*np.ones(5)])
        p = packet(a[...,::-1].T,5250,-500,'meV',('E','x'),background=a.T*2)
        r = packet(b,3., axes=('x','E'),background=b*2)
        out = apply(stitch,p,r,stitch_mode='manual')
        self.assertEqual(out.axes,['E','x']); np.testing.assert_allclose(out.axis_values('E'),np.arange(8.))
        np.testing.assert_allclose(out.data, np.tile([2,6],(8,1))); np.testing.assert_allclose(out.background,out.data*2)
        self.assertAlmostEqual(out.data[:,0].sum(),16.)
        # Missing native fine bin, far from overlap: exactly one output bin becomes invalid.
        p.data[-1,0]=np.nan
        out=apply(stitch,p,r,stitch_mode='manual'); self.assertEqual(np.sum(~np.isfinite(out.data)),1)
        self.assertTrue(np.isnan(out.data[0,0])); self.assertTrue(np.isfinite(out.data[0,1]))

    def test_no_overlap_both_displayed_on_real_axis_and_failed_fit_never_applied(self):
        p=packet([1,2,-3,2],0); r=packet([8,4,-6,2],10)
        for mode in ('manual','auto'):
            o=apply(stitch,p,r,stitch_mode=mode); self.assertTrue(o.meta['unavailable'])
            with export_figure_slots({'stitch_inputs':{'npy'}}):
                figs,_,status,_=stitch.render(o,{},{}); self.assertEqual(status,'needs_review')
                A=figs[0].data_arrays; np.testing.assert_array_equal(A['x'],[0,1,2,3,10,11,12,13])
                np.testing.assert_array_equal(A['curve_1'],[1,2,-3,2,np.nan,np.nan,np.nan,np.nan])
                np.testing.assert_array_equal(A['curve_2'],[np.nan,np.nan,np.nan,np.nan,8,4,-6,2]); self.assertEqual(len(figs),1)
        moved=apply(stitch,p,r,stitch_mode='manual',shift_ev=-8.,gain=.5)
        self.assertFalse(moved.meta.get('unavailable')); self.assertEqual(moved.meta['stitch_editor']['shift'],-8.)
        bad=apply(stitch,p,packet([0,0,0,0],0)); self.assertTrue(bad.meta.get('unavailable'))
        self.assertTrue(apply(stitch,p).meta.get('unavailable'))

    def test_manual_join_controls_ownership_and_partial_channel(self):
        p=packet([1.]*6,0); r=packet([3.]*6,2)
        left=apply(stitch,p,r,stitch_mode='manual',join_pct=0)
        right=apply(stitch,p,r,stitch_mode='manual',join_pct=100)
        np.testing.assert_allclose(left.data,[1,1,2,3,3,3,3,3])
        np.testing.assert_allclose(right.data,[1,1,1,1,1,2,3,3])
        # Disjoint inputs may both be viewed even if their non-energy grids cannot be stitched.
        cube=packet(np.ones((3,6)),22,axes=('x','E'))
        view=apply(stitch,p,cube); self.assertTrue(view.meta['unavailable'])
        self.assertIn('两谱无共同', ';'.join(view.warnings))

    def test_refuses_unmatched_grid_masks_or_alignment_only_reference(self):
        p=packet(np.ones((2,5)),axes=('x','E'))
        for r in [packet(np.ones((3,5)),axes=('x','E')),p.copy_with(meta={'source_role':'alignment_reference'}),
                  p.copy_with(coords={**p.coords,'x':AxisCoord(1,0,'nm')}),p.copy_with(masks={'a':np.ones(2,bool)}),
                  packet([1,2]),p.copy_with(background=np.ones((2,5)))]:
            with self.assertRaises(ValueError): apply(stitch,p,r)

    def test_reference_graph_replay_disjoint_pause_and_manual_recovery(self):
        load_builtin_blocks()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); n=12
            for i,offset in [(1,-2),(2,20)]:
                stem=root/f'Acquire Synchronized EELS {i}'
                np.save(stem.with_suffix('.npy'), np.arange(n)+i)
                stem.with_suffix('.json').write_text(json.dumps({'dimensional_calibrations':[{'scale':1,'offset':offset,'units':'eV'}]}))
            items=scan_synchronized_directory(root); engine=WorkbenchEngine(root)
            a,b=(engine.add_root_block(item=item).node_id for item in items)
            nid=engine.add_child_block(a,'spectrum_stitch',{'ref_node_id':b}).node_id
            child=engine.add_child_block(nid,'spectrum_normalize').node_id
            self.assertTrue(engine.cached_packets[child].meta['unavailable'])
            engine.update_node_params(nid,{'stitch_mode':'manual','shift_ev':-17.,'gain':2.})
            self.assertFalse(engine.cached_packets[child].meta.get('unavailable'))
            self.assertAlmostEqual(engine.cached_packets[child].data.sum(),1.)
            state=next(v for v in engine.serialize_state()['nodes'] if v['node_id']==nid)
            self.assertEqual(state['stitch_editor']['shift'],-17.)
            self.assertEqual(set(state['input_ids']),{a,b})
            with self.assertRaisesRegex(ValueError,'循环'): engine.update_node_params(nid,{'ref_node_id':child})
            recipe=engine.export_recipe_dict(); saved=engine.cached_packets[nid].data.copy()
            engine.load_recipe_dict(recipe); np.testing.assert_allclose(engine.cached_packets[nid].data,saved)
            self.assertEqual(recipe,engine.export_recipe_dict())
