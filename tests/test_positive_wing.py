"""Positive-side workflow: elastic selection, strict orders and a real offline export."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from workbench.backend_job import run_job
from workbench.block_spec import BLOCK_REGISTRY
from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels import large_arrays
from workbench.packet import AxisCoord, DataPacket
from workbench.recipe_graph import node_params
from workbench.workflow_composer import compose_workflow_for_goal


RECIPE = Path(__file__).resolve().parents[1] / 'recipes/positive-wing.workflow.json'
WINDOWS = [[15.5, 26.5], [120.5, 138.5]]
FIT = dict(fit_model='power', power_mode='mixture', primary_windows=WINDOWS)


def sample():
    energy = np.arange(-20., 161.)
    q = np.array([.1, 1., 2., 1., .2, 1.6])
    x = np.arange(1., 4.)
    y = 300. / (np.maximum(energy, 10.) / 10.)**3
    y += 1000. * np.exp(-.5*(energy/2.)**2)
    data = x[:,None,None] * q[None,:,None] * y
    data[...,energy == 58] += 9
    return DataPacket('test', axes=['x','q','E'], data=data, haadf=x,
                      masks={'roi':x > 1,'map':np.ones((3,6),bool)},
                      coords={'x':AxisCoord(2.,1.,'nm'), 'q':AxisCoord(-2.,4.,'ch'),
                              'E':AxisCoord(1.,-20.,'meV')}, meta={'zlp_axis_rezeroed':True})


def apply(block,pkt,**options):
    return BLOCK_REGISTRY[block].compute_fn(pkt, node_params(block, options), {})


class PositiveWing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def test_nonlast_energy_gaps_masks_and_strict_mean(self):
        pkt = sample()
        pkt.data[0,5,78] = 1e10  # cannot attract the band to another elastic island
        pkt.data[0,1,0] = np.nan  # outside support; fixed denominator even here
        pkt.masks['map'][1,1] = False
        pkt = pkt.copy_with(data=pkt.data.transpose(0,2,1)[:,::-1,:], axes=['x','E','q'])
        pkt.coords['E'] = AxisCoord(-.001,.160,'eV')
        original = pkt.data.copy()
        with patch.object(large_arrays,'TILE_VALUES',25):
            part = apply('q_core_band',pkt)
            avg = apply('q_core_band',pkt,keep_q=False)
        self.assertEqual(part.meta['q_core_band']['selected'],[1,4])
        np.testing.assert_array_equal(part.axis_values('q'),[2,0,-2])
        self.assertEqual(avg.axes,['x','E'])
        np.testing.assert_allclose(avg.data,pkt.data[:,:,1:4].mean(2),equal_nan=True)
        np.testing.assert_array_equal(avg.haadf,pkt.haadf)
        np.testing.assert_array_equal(avg.masks['map'],[True,False,True])
        np.testing.assert_array_equal(part.masks['map'],pkt.masks['map'][:,1:4])
        np.testing.assert_array_equal(pkt.data,original)
        self.assertNotIn('q',avg.coords)
        fit = apply('zlp_fit',part,**FIT,wing_review=True)
        review = fit.meta['zlp_fit']['wing_review']
        self.assertEqual(review['axes'],avg.axes)
        np.testing.assert_allclose(review['mean_then_fit'],apply('zlp_fit',avg,**FIT).data,equal_nan=True)
        np.testing.assert_allclose(review['fit_then_mean'],fit.data.mean(2),equal_nan=True)
        np.testing.assert_allclose(review['mean_then_fit'][:,102],9.,atol=1e-6)
        self.assertFalse(fit.meta['zlp_fit']['physical_acceptance'])

    def test_rejects_uncalibrated_or_unsupported_input(self):
        p = sample()
        with self.assertRaisesRegex(ValueError,'校零'):
            apply('q_core_band',p.copy_with(meta={}))
        for opts in [dict(core_fraction=0),dict(core_half_mev=-1),dict(support_mev=170),
                     dict(parts=4),dict(parts=2,part=3)]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                apply('q_core_band',p,**opts)
        for other in (p.copy_with(background=p.data), p.copy_with(meta={'source_role':'alignment_reference'}),
                      p.copy_with(coords={}),p.copy_with(meta={'zlp_valid':np.ones(6,bool)})):
            with self.assertRaises(ValueError):
                apply('q_core_band',other,verified_zero=True)
        p.coords['q'].indices = (0,1,2,5,6,7)
        with self.assertRaisesRegex(ValueError,'缺口'):
            apply('q_core_band',p)

    def test_no_crossing_failed_alignment_or_incomplete_support(self):
        p = sample()
        p.data[0,3,85] = np.nan
        p.meta['zlp_valid'] = np.ones((3,6),bool)
        p.meta['zlp_valid'][1,1] = False
        result = apply('q_core_band',p)
        self.assertEqual(result.meta['q_core_band']['selected'],[2,3])
        p.data[...] = 0.
        with self.assertRaisesRegex(ValueError,'核心'):
            apply('q_core_band',p)

    def test_partition_and_failed_individual_fit_do_not_reweight(self):
        p = sample()
        first = apply('q_core_band',p,parts=2,part=1)
        last = apply('q_core_band',p,parts=2,part=2)
        self.assertEqual(first.meta['q_core_band']['selected'],[1,3])
        self.assertEqual(last.meta['q_core_band']['selected'],[3,4])
        p.data[0,1,141:159] = 0.
        band = apply('q_core_band',p)
        result = apply('zlp_fit',band,**FIT,wing_review=True)
        controls = result.meta['zlp_fit']['wing_review']
        self.assertEqual(controls['complete'].tolist(),[False,True,True])
        self.assertTrue(np.isnan(controls['fit_then_mean'][0]).all())
        self.assertTrue(controls['pooled_ok'].all())
        self.assertEqual(result.meta['toolbox_zlp']['main']['primary']['failure_reason'][0,0],
                         'empty anchor band')
        with self.assertRaisesRegex(ValueError,'正能锚窗'):
            apply('zlp_fit',band,**{**FIT,'primary_windows':[[12,24],[130,151]]},wing_review=True)
        with self.assertRaisesRegex(ValueError,'保留 q'):
            apply('zlp_fit',apply('q_core_band',p,keep_q=False),**FIT,wing_review=True)

    def test_composer_and_cursor_keep_explicit_choices(self):
        for g in ('正能翼扣底','振动 EELS 弱峰','phonon loss','非负幂律组合'):
            nodes = compose_workflow_for_goal(g,'EELS Image')['nodes']
            self.assertEqual([n['block_id'] for n in nodes],['ingest_synchronized','q_core_band','zlp_fit'])
            self.assertFalse(nodes[1]['params']['verified_zero'])
            self.assertTrue(nodes[2]['params']['wing_review'])
            self.assertFalse(nodes[2]['params']['primary_windows'])
        self.assertFalse(compose_workflow_for_goal('正能翼')['nodes'][-1]['params']['wing_review'])
        for g in ('声子 Pearson','声子 单幂','声子 温度','对齐并对比','core-loss'):
            self.assertNotIn('q_core_band',[n['block_id'] for n in compose_workflow_for_goal(g,'EELS Image')['nodes']])
        choice = compose_workflow_for_goal('声子 单幂', 'EELS Image')['nodes'][-1]
        self.assertEqual(choice['params'], {'fit_model':'power'})
        with TemporaryDirectory() as tmp:
            g = WorkbenchEngine(Path(tmp))
            g.load_recipe_dict(json.loads(RECIPE.read_text()))
            p = apply('q_core_band',sample())
            out = apply('zlp_fit',p,**FIT,wing_review=True)
            g.cached_packets.update(band=p, wing=out)
            g.nodes['wing'].params.update(FIT)
            draft = g.spectrum_preview('wing',{'x':1,'q':1},WINDOWS)
            np.testing.assert_allclose(np.asarray(draft['curves']['拟合谱'],float),out.background[1,1],equal_nan=True)
            self.assertIs(g.cached_packets['wing'],out)

    def test_real_job_template_and_data_export(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = sample()
            stem = 'Acquire Synchronized EELS Image 73'
            np.save(d/(stem+'.npy'),p.data)
            (d/(stem+'.json')).write_text(json.dumps({'dimensional_calibrations':[
                {'scale':p.coords[k].scale,'offset':p.coords[k].offset,'units':p.coords[k].unit}
                for k in p.axes]}))
            job = dict(inputs={'src':{'eels':stem+'.npy','eels_json':stem+'.json'}},
                       recipe=json.loads(RECIPE.read_text()),target='wing',
                       exports=[dict(slot='wing_orders',format='npy',file='orders.zip')])
            job['recipe']['nodes'][1]['params']['verified_zero'] = True
            job['recipe']['nodes'][2]['params']['primary_windows'] = WINDOWS
            path = d/'task.json'
            path.write_text(json.dumps(job))
            report = run_job(path)
            self.assertEqual(report['executed'],['src','band','wing'])
            self.assertEqual(report['metrics']['逐 q 完整位置'],3)
            self.assertEqual(report['status'],'needs_review')
            with ZipFile(d/'orders.zip') as z:
                arrs = [np.load(io.BytesIO(z.read(k))) for k in z.namelist() if k.endswith('.npy')]
            self.assertTrue(any(a.shape==(3,181) and np.allclose(a[:,78],9.,atol=1e-6) for a in arrs))
