"""Synthetic support/geometry, linked output pixels, and temporary recipe-library regressions."""
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import label

from workbench.block_spec import BLOCK_REGISTRY
from workbench.blocks import load_builtin_blocks
from workbench.blocks.partition_blocks import _compute_auto_partition as partition
from workbench.blocks.geometry_blocks import _compute_haadf_align as align
from workbench.engine import WorkbenchEngine
from workbench.packet import DataPacket
from workbench.scratch_blocks.partition_area import compute as area


class RegionEditingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def setUp(self):
        y,x=np.indices((8,12)); self.image=((x+y)%2).astype(float)
        self.pkt=DataPacket('check', axes=['y','x','E'],data=np.repeat(self.image[...,None],4,axis=-1),haadf=self.image)

    def test_partition_defaults_to_connected_with_xy_direction_labels(self):
        block = BLOCK_REGISTRY['auto_partition']
        params = {p['name']: p for p in block.to_catalog_item()['params']}
        self.assertIs(params['connected']['default'], True)
        self.assertEqual(params['direction']['default'], 'horizontal')
        self.assertEqual(params['direction']['options'], [
            {'value': 'horizontal', 'label': 'x'},
            {'value': 'vertical', 'label': 'y'},
        ])

    def test_joint_finite_support_connected_and_unconstrained(self):
        self.image[1,1]=np.nan
        self.pkt.data[3,2]=np.nan
        self.pkt.data[1,2,0]=np.inf
        valid=np.isfinite(self.image) & np.isfinite(self.pkt.data).any(axis=-1)
        for method in ('haadf_quantile','spectral_kmeans'):
            out=partition(self.pkt,{'n_regions':2,'method':method},{})
            ids=out.meta['partition_label_map']
            np.testing.assert_array_equal(ids>=0,valid)
            for i in (0,1): self.assertEqual(label(ids==i)[1],1)
        ids=partition(self.pkt,{'n_regions':2,'connected':False},{}).meta['partition_label_map']
        self.assertGreater(max(label(ids==i)[1] for i in (0,1)),1)

    def test_islands_do_not_get_bridged(self):
        self.image[:,[3,7]]=np.nan
        out=partition(self.pkt,{'n_regions':3},{})
        for mask in out.meta['partition_area_masks'].values(): self.assertEqual(label(mask)[1],1)
        out=partition(self.pkt,{'n_regions':2},{})
        self.assertTrue(out.meta['unavailable'])
        self.assertIn('独立岛',out.warnings[-1])

    def test_manual_polygons_and_directional_cuts_broadcast_over_q(self):
        data=np.repeat(self.pkt.data[:,:,None,:],3,axis=2)
        data[1,2,0]=np.nan
        pkt=self.pkt.copy_with(data=data,axes=['y','x','q','E'])
        params={'method':'manual','n_regions':2,'polygons':[[[0,0],[.5,0],[.5,1],[0,1]]]}
        part=partition(pkt,params,{})
        ids=part.meta['partition_label_map']; self.assertTrue((ids[:,:6]==0).all() and (ids[:,6:]==1).all())
        masked=area(part,{'area_index':1},{})
        self.assertTrue(np.isnan(masked.haadf[:,6:]).all() and np.isnan(masked.data[:,6:]).all())
        self.assertTrue(np.isnan(masked.data[1,2,0]).all() and np.isfinite(masked.data[1,2,1]).all())
        for direction,axis in [('horizontal',1),('vertical',0)]:
            for method in ['manual','haadf_quantile']:
                out=partition(pkt,{'method':method,'n_regions':2,'one_direction':True,'direction':direction,'cuts':[.5]}, {})
                labels=out.meta['partition_label_map']
                self.assertEqual(len(out.meta['partition_cuts']),1)
                self.assertTrue((np.diff(labels,axis=1-axis)==0).all())
                self.assertTrue(np.any(np.diff(labels,axis=axis)))

    def test_cropped_partition_editor_and_export_share_calibrated_grid(self):
        from workbench.kernels.npy_io import AxisCoord
        from workbench.scratch_blocks.spatial_crop import compute as crop
        src = self.pkt.copy_with(coords={'x': AxisCoord(-2,20,'nm'), 'y': AxisCoord(.5,-1,'nm')})
        cut = crop(src, {'x_start':2,'x_stop':8,'y_start':1,'y_stop':5}, {})
        out = partition(cut, {'method':'manual','n_regions':2,'one_direction':True,'cuts':[.5]}, {})
        with tempfile.TemporaryDirectory() as folder:
            eng = WorkbenchEngine(folder)
            n = eng._create_node('auto_partition','root')
            eng.cached_packets[n.node_id] = out
            editor = eng.geometry_editor(n.node_id)
        self.assertEqual(editor['shape'],[4,6])
        self.assertTrue(editor['haadf_guide'])
        self.assertEqual([g['offset'] for g in editor['grid']],[-.5,16])
        np.testing.assert_array_equal(out.meta['partition_label_map'][0],[0,0,0,1,1,1])
        from workbench.blocks.partition_blocks import _render_auto_partition
        fig, mask_fig, _ = _render_auto_partition(out,{}, {})[0]
        for image_fig in (fig, mask_fig):
            self.assertEqual(image_fig.data_description['display']['coordinate_origin'], 'lower_left_pixel_center')
        np.testing.assert_array_equal(fig.data_arrays['x'],[16,14,12,10,8,6])
        np.testing.assert_array_equal(fig.data_arrays['y'],[-.5,0,.5,1])

    def test_geometry_viewer_only_samples_output_and_never_runs_workflow(self):
        with tempfile.TemporaryDirectory() as folder:
            engine=WorkbenchEngine(folder); root=engine._create_node('ingest_synchronized',None)
            engine.cached_packets[root.node_id]=self.pkt
            for bid in ('haadf_row_align', 'zlp_energy_align', 'spatial_crop', 'spatial_pooling', 'frame_stack', 'partition_area', 'eels_spatial_integrate'):
                node=engine._create_node(bid,root.node_id)
                out=self.pkt.copy_with(data=self.pkt.data[1:4,2:6]+100,haadf=self.image[1:4,2:6])
                engine.cached_packets[node.node_id]=out
                with patch.object(engine,'execute_dirty',side_effect=AssertionError()):
                    view=engine.spectrum_preview(node.node_id,{'x':2,'y':1})
                np.testing.assert_array_equal(view['curves']['原始谱'],out.data[1,2])
                self.assertEqual((view['haadf']['width'],view['haadf']['height']),(4,3))

    def test_old_recipes_retire_trim_override_but_keep_clustering(self):
        with tempfile.TemporaryDirectory() as folder:
            e=WorkbenchEngine(folder)
            nodes=[{'node_id':'r','parent_id':None,'block_id':'ingest_synchronized'}]
            for bid, params in [('haadf_row_align', {'trim_empty': True}), ('frame_stack', {}), ('auto_partition', {})]:
                nodes.append({'node_id':bid,'parent_id':'r','block_id':bid,'params':params})
            e.load_recipe_dict({'nodes':nodes})
            for bid in ('haadf_row_align', 'frame_stack'):
                self.assertNotIn('trim_empty', e.nodes[bid].params)
                self.assertNotIn('trim_empty', e._create_node(bid, 'r').params)
            self.assertFalse(e.nodes['auto_partition'].params['connected'])
            self.assertTrue(e._create_node('auto_partition', 'r').params['connected'])

    def test_boundary_recipe_replays_as_original_median_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            eng = WorkbenchEngine(folder)
            eng.load_recipe_dict({'nodes':[dict(node_id='r', parent_id=None,block_id='ingest_synchronized'),
                dict(node_id='a',parent_id='r',block_id='haadf_row_align',
                     params={'ref_mode':'boundary','edge_index':2,'edge_points':[[0,0],[1,1]]})]})
            params = eng.nodes['a'].params
            self.assertEqual(params['ref_mode'],'median_profile')
            self.assertNotIn('edge_points',params)
            self.assertNotIn('edge_index',params)

    def test_recipe_names_cannot_implicitly_clobber_or_escape_library(self):
        with tempfile.TemporaryDirectory() as folder:
            e=WorkbenchEngine(folder); e._create_node('ingest_synchronized',None)
            old=e.save_recipe('原线'); before=old.read_bytes()
            with self.assertRaises(ValueError): e.save_recipe('原线')
            copy=e.save_recipe('副本'); self.assertEqual(old.read_bytes(),before)
            with self.assertRaises(ValueError): e.save_recipe('错误覆盖',overwrite=old.name)
            with self.assertRaises(ValueError): e.manage_recipe(old.name,'副本')
            with self.assertRaises(ValueError): e.manage_recipe('../'+old.name)
            e.load_recipe_file(old.name); e.save_recipe('原线',overwrite=old.name)
            active=e.manage_recipe(old.name,'改名');self.assertFalse(old.exists()); self.assertEqual(e.recipe_filename,active)
            self.assertEqual(json.loads((e.recipes_dir/active).read_text())['name'],'改名')
            e.manage_recipe(active);self.assertIsNone(e.recipe_filename);self.assertTrue(copy.is_file());self.assertTrue(e.nodes)
