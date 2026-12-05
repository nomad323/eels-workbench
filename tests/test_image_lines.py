"""Named-grid display and manual channel edges; synthetic arrays only."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.blocks.integrate_blocks import _compute_spatial_integrate
from workbench.engine import WorkbenchEngine
from workbench.image_lines import CLIP, PARTITION, source_guides, slice_packet, segment_edges
from workbench.kernels.npy_io import AxisCoord, scan_synchronized_directory
from workbench.linked_output import HAADF, EELS, FIT, RESIDUAL, make_export, slots
from workbench.packet import DataPacket
from workbench.spectrum_preview import spectrum_preview


class ImageLineTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()

    def graph(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        g = WorkbenchEngine(folder, manual_execution=True)
        e = np.arange(40) + 100.
        h = np.arange(15.).reshape(3,5) + 1.
        data = h[:,:,None,None] * (1+np.arange(4)[None,None,:,None]) * (e/100)**-2
        f = folder / 'Acquire Synchronized EELS Image 1.npy'
        np.save(f,data)
        f.with_suffix('.json').write_text(json.dumps({'dimensional_calibrations':[
            {'units':'nm'}, {'units':'nm'}, {'units':'px'}, {'units':'eV','offset':100.}]}))
        np.save(folder / 'Acquire Synchronized HAADF 1.npy', h)
        item, = scan_synchronized_directory(folder)
        root = g.add_root_block(item=item,apply_import=True).node_id
        return g, root, h, data

    def test_four_dimensions_through_q_integration_area_and_background_after_release(self):
        g,r,h,data = self.graph()
        def run(parent, block, params):
            nid = g.add_child_block(parent,block,params).node_id
            self.assertFalse(g.execute_subtree(nid)['skipped'])
            return nid
        integral = run(r,'eels_spatial_integrate',{'axes':['q'],'agg_mode':'sum_valid'})
        out = g.cached_packets[integral]
        self.assertEqual(out.axes, ['y','x','E'])
        np.testing.assert_equal(out.haadf,h)
        np.testing.assert_allclose(g.spectrum_preview(integral,{'y':0,'x':4})['curves']['原始谱'],data[0,4].sum(axis=0))
        self.assertEqual(set(slots('eels_spatial_integrate',out)),{HAADF,EELS})
        part = run(integral,'auto_partition',{'method':'manual','n_regions':2,'one_direction':True,'cuts':[.4]})
        area = part+'_area_2'
        fit = run(area,'powerlaw_background',{'primary_windows':[[101000,114000]],'use_advisor_hint':False})
        self.assertNotIn(area,g.cached_packets)
        preview = g.spectrum_preview(fit,{'y':1,'x':0})
        self.assertEqual((preview['haadf']['width'],preview['haadf']['height']), (3,3))
        np.testing.assert_allclose(preview['curves']['原始谱'],data[1,2].sum(axis=0))
        self.assertIn('残差',preview['curves'])
        self.assertEqual(set(slots('powerlaw_background',g.cached_packets[fit])), {HAADF,FIT,RESIDUAL})

    def test_manual_edit_replay_after_input_release_and_segment_ports(self):
        g,r,h,data = self.graph()
        base = g.add_child_block(r,'eels_spatial_integrate',{'axes':[]}).node_id
        c = g.add_child_block(base,CLIP,{'ranges':{'q':[1,4],'x':[1,4]}}).node_id
        self.assertFalse(g.execute_subtree(c)['skipped'])
        self.assertNotIn(base,g.cached_results)
        g.update_node_params(c, {'line_axis':'x'})
        guide = g.geometry_editor(c)
        self.assertEqual([(a['axis'],a['size']) for a in guide['grid']], [('y',3),('x',5)])
        np.testing.assert_equal(g.cached_packets[c].haadf,h[:,1:4])
        p = g.add_child_block(c,PARTITION,{'line_axis':'E','cuts':[13]}).node_id
        self.assertFalse(g.execute_subtree(p)['skipped'])
        for i,sl in enumerate((slice(None,13),slice(13,None)),1):
            a = p+f'_area_{i}'
            self.assertFalse(g.execute_subtree(a)['skipped'])
            out = g.cached_packets[a]
            np.testing.assert_equal(out.data,data[:,1:4,1:4,sl])
            np.testing.assert_equal(out.axis_values('E'),(100+np.arange(40))[sl])
            np.testing.assert_equal(out.haadf,h[:,1:4])
            self.assertIn('eq_map',g.spectrum_preview(a,{'y':1,'x':2}))
        recipe = g.export_recipe_dict()
        g.load_recipe_dict(recipe)
        self.assertFalse(g.execute_subtree(p+'_area_2')['skipped'])
        self.assertEqual(g.nodes[c].params['ranges'],{'q':[1,4],'x':[1,4]})

    def test_nonlast_energy_gapped_grid_static_haadf_masks_and_line_profile(self):
        data = np.arange(4*2*5*3*6.).reshape(4,2,5,3,6)
        data[0,1,1,0,1] = np.nan
        h = np.arange(15.).reshape(5,3)
        pkt = DataPacket('permuted',axes=['E','t','x','y','q'],data=data,haadf=h,
            background=data*.5,masks={'scan':h>0,'resolved':data[0]>0},
            coords={'x':AxisCoord(-2,20,'nm',(0,1,3,5,6)),'q':AxisCoord(.1,-1.,'1/Å')})
        cut = slice_packet(pkt,{'x':[1,4],'E':[0,2],'q':[1,5]},'clip')
        expected = data[:2,:,1:4,:,1:5]
        np.testing.assert_equal(cut.data,expected)
        np.testing.assert_equal(cut.background,expected*.5)
        np.testing.assert_equal(cut.masks['resolved'],(data[0]>0)[:,1:4,:,1:5])
        np.testing.assert_equal(cut.axis_values('x'),[18,14,10])
        self.assertEqual(source_guides(cut)['x']['grid'][0]['axis'],'x')
        out = _compute_spatial_integrate(cut,{'axes':['q','y'],'agg_mode':'sum_valid'}, {})
        view = spectrum_preview(out,out,{'t':1,'x':2},background=False)
        np.testing.assert_equal(view['haadf']['profile'],h[1:4].sum(axis=1))
        np.testing.assert_equal(view['curves']['原始谱'],expected[:,1,2].sum(axis=(1,2)))
        fig = make_export('eels_spatial_integrate',out,{},HAADF,{'svg','npy'})
        np.testing.assert_equal(fig.data_arrays['data'],view['haadf']['profile'])
        for bad in ({'q':[0,0]}, {'q':[1,7]}, {'bad':[0,1]}):
            with self.assertRaises(ValueError): slice_packet(pkt,bad,'clip')
        with self.assertRaises(ValueError): segment_edges({'n_regions':3,'cuts':[2,2]},6)

    def test_bare_qe_manual_segments_do_not_require_a_scan_or_haadf(self):
        from workbench.scratch_blocks.eels_image_partition import compute
        from workbench.scratch_blocks.partition_area import compute as area
        data = np.arange(20.).reshape(5,4)
        pkt = DataPacket('bare', axes=['E','q'], data=data, masks={'q-valid':np.array([1,1,0,1],bool)},
                         coords={'q':AxisCoord(-.5,.5,'1/Å')})
        part = compute(pkt,{'line_axis':'q','n_regions':2,'cuts':[3]}, {})
        out = area(part,{'area_index':2}, {})
        self.assertEqual(out.axes,['E','q'])
        np.testing.assert_array_equal(out.data,data[:,3:])
        np.testing.assert_array_equal(out.masks['q-valid'],[True])
        view = spectrum_preview(out,out,{},momentum_map=True)
        self.assertIsNone(view['haadf'])
        self.assertEqual(view['axes'],[])
        self.assertEqual((view['eq_map']['height'],view['eq_map']['width']), (1,5))
        self.assertEqual(view['eq_map']['y_coord']['offset'], -1.)

    def test_new_blocks_inherit_output_view_unless_explicitly_disabled(self):
        from unittest.mock import patch
        from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition
        block = BlockDefinition('test_curve', 'Test', 'geometry', 'Test', [])
        pkt = DataPacket('single', axes=['E'], data=np.array([2.]))
        with patch.dict(BLOCK_REGISTRY, {block.block_id: block}):
            self.assertEqual(set(slots(block.block_id, pkt)), {EELS})
            self.assertEqual(slots(block.block_id, pkt.copy_with(axes=['x'])), {})
            block.show_local_eels = False
            self.assertEqual(slots(block.block_id, pkt), {})

    def test_area_hole_initial_position_valid_but_explicit_hole_kept(self):
        m = np.eye(3,dtype=bool); m[1,1] = False
        pkt = DataPacket('masked',axes=['y','x','E'],data=np.where(m[:,:,None],np.ones((3,3,4)),np.nan),
                         masks={'area 1':m},meta={'area_index':1})
        self.assertEqual(spectrum_preview(pkt,pkt,{})['indices'], {'y':0,'x':0})
        hole = spectrum_preview(pkt,pkt,{'y':1,'x':1})
        self.assertEqual(hole['curves']['原始谱'],[None]*4)
        self.assertTrue(hole['warnings'])
