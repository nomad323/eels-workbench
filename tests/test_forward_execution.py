"""Forward-only UI contract, on synthetic packets. No experimental files or multi-GiB allocations."""
import gc
import io
import json
import tempfile
import unittest
import weakref
import zipfile
from time import monotonic_ns
from unittest.mock import patch

import numpy as np
from workbench.blocks import load_builtin_blocks
from workbench.demo_data import ensure_demo_datasets
from workbench.engine import WorkbenchEngine
from workbench.figure_data_export import build_figure_data_export, figure_image_export
from workbench.kernels.npy_io import scan_synchronized_directory
from workbench.workflow_export import build_workflow_exports


class ForwardTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.g = WorkbenchEngine(tmp.name, manual_execution=True)
        self.item = scan_synchronized_directory(ensure_demo_datasets(self.g.workspace_dir / 'data'))[0]
        self.r = self.g.add_root_block(item=self.item,apply_import=True).node_id

    def add(self, parent, block='eels_spatial_integrate', **params):
        if block == 'eels_spatial_integrate':
            params.setdefault('register_members', False)  # Core-loss fixture.
        return self.g.add_child_block(parent,block,params).node_id

    def test_live_fit_cancels_cleanly_and_never_runs_manual_upstream(self):
        from workbench.fit_jobs import FitCancelled, FitJob
        g, root = self.g, self.r
        upstream = self.add(root, 'spatial_pooling')
        target = self.add(upstream, 'powerlaw_background', primary_windows=[[410000,425000]])
        job, private = FitJob(), []
        with self.assertRaisesRegex(ValueError, '只有背底拟合'):
            g.live_execute(upstream, job)
        with self.assertRaisesRegex(ValueError, '上游待执行'):
            g.live_execute(target, job)
        self.assertEqual(set(g.cached_packets), {root})
        g.execute_subtree(upstream)
        source = g.cached_packets[upstream]
        publish = WorkbenchEngine._publish_node
        def interrupt(staged, node):
            publish(staged, node)
            private.append(weakref.ref(staged.cached_packets[node.node_id]))
            job.control('cancel', 1)
        with patch.object(WorkbenchEngine, '_publish_node', interrupt), self.assertRaises(FitCancelled):
            with job.computing():
                g.live_execute(target, job)
        gc.collect()
        self.assertEqual(len(private), 1)
        self.assertIsNone(private[0]())
        self.assertFalse(g.nodes[target].consumed)
        self.assertIs(g.cached_packets[upstream], source)
        self.assertNotIn(target, g.cached_packets)
        job = FitJob()
        with job.computing():
            self.assertEqual(g.live_execute(target, job)['update']['recomputed_nodes'], [target])
            leaf = g.cached_packets[target]
            self.assertEqual(g.live_execute(target, job)['update']['recomputed_nodes'], [])
            self.assertIs(g.cached_packets[target], leaf)
            self.assertEqual(g.export_node, upstream)

    def test_fit_and_inputs_outlive_consumption_and_play_but_not_deletion(self):
        from workbench.fit_jobs import FitJob
        g, root = self.g, self.r
        source = self.add(root, 'spatial_pooling')
        fit = self.add(source, 'powerlaw_background', primary_windows=[[410000,425000]])
        downstream = self.add(fit)
        unrelated = self.add(root, 'haadf_row_align')
        g.execute_all()
        self.assertEqual(set(g.cached_packets), {root, source, fit})
        self.assertFalse(g.nodes[fit].released or g.nodes[source].released)
        self.assertTrue(g.nodes[downstream].released and g.nodes[unrelated].released)
        g.execute_subtree(unrelated)
        old_fit, old_input = g.cached_packets[fit], g.cached_packets[source]
        self.assertIs(g.cached_results[fit].raw_input.data, old_input.data)
        self.assertTrue(g._can_export_result(fit))
        with self.assertRaisesRegex(ValueError, '不可释放'):
            g.release_leaf(fit)
        g.update_node_params(source, {'pool_mode':'mean'})
        with self.assertRaisesRegex(ValueError, '上游待执行'):
            g.live_execute(fit, FitJob())
        self.assertIs(g.cached_packets[fit], old_fit)
        g.execute_subtree(source)
        self.assertIs(g.cached_packets[fit], old_fit)  # only a stale preview, not exportable
        self.assertFalse(g._can_export_result(fit))
        g.execute_subtree(unrelated)
        g.update_node_params(fit, {'primary_windows': [[411000,426000]]})
        job = FitJob()
        with job.computing():
            g.live_execute(fit, job)
        self.assertIsNot(g.cached_packets[fit], old_fit)
        self.assertEqual(g.export_node, unrelated)
        self.assertIn(downstream, g.dirty_nodes)
        self.assertTrue(g._can_export_result(fit))
        with zipfile.ZipFile(io.BytesIO(build_figure_data_export(g,fit,'linked_fit','npy'))) as z:
            self.assertTrue(any(name.endswith('.npy') for name in z.namelist()))
        g.delete_subtree(downstream)
        endpoint = g.add_endpoint().node_id
        g.execute_all()
        self.assertIn(fit, g.nodes[endpoint].consumed)
        self.assertIn(fit, g.cached_packets)  # producer remains resident even as a Play leaf
        self.assertFalse(g.nodes[fit].released)
        g.delete_subtree(fit)
        self.assertNotIn(fit, g.cached_packets)
        g.release_leaf(source)  # obsolete graph retention doesn't leak
        self.assertNotIn(source, g.cached_packets)

    def test_fork_export_window_and_all_consumers_including_refs(self):
        g, r = self.g,self.r
        a = self.add(r, 'spatial_pooling')
        b = self.add(r)
        c = self.add(b, 'cross_branch_compare',ref_node_ids=[a])
        d = self.add(a)
        root_input = weakref.ref(g.cached_packets[r].data)
        g.execute_subtree(a)
        self.assertIn(r,g.cached_results)
        with self.assertRaisesRegex(ValueError,'下一步'):
            build_figure_data_export(g,r,'linked_eels','npy')
        g.toggle_figure_check(r,'linked_eels',True,target='data')
        g.execute_subtree(b)
        gc.collect()
        self.assertIs(root_input(), g.cached_packets[r].data)
        self.assertFalse(g.nodes[r].released)
        self.assertIn(a,g.cached_packets)
        g.execute_subtree(c)
        self.assertEqual(g.nodes[c].consumed, {a,b})
        self.assertIn(a,g.cached_packets)
        self.assertNotIn(b,g.cached_results)
        g.execute_subtree(d)
        self.assertNotIn(a,g.cached_packets)
        self.assertEqual(g.execute_subtree(b)['recomputed_nodes'],[b])
        self.assertNotIn(a,g.cached_packets)
        self.assertIn('linked_eels',g.nodes[r].checked_exports)
        json.dumps(g.nodes[r].slot_info)  # finite scalars/labels, no packet/base64 figure

    def test_checkpoint_barrier_composes_with_shared_fork_and_reupload(self):
        g,r = self.g,self.r
        a,side = self.add(r),self.add(r)
        cp = self.add(a)
        tail = self.add(cp)
        g.execute_subtree(cp)
        pinned = g.cached_packets[cp]
        g.set_checkpoint(cp,True)
        self.assertIs(g.cached_packets[cp],pinned)
        self.assertFalse(g.nodes[cp].released)
        self.assertIn(r,g.cached_packets)  # other unconsumed branch remains usable
        self.assertNotIn(a,g.cached_results)
        with self.assertRaisesRegex(ValueError,'存档'):
            g.execute_subtree(a)
        with self.assertRaisesRegex(ValueError,'存档'):
            g.update_node_params(a,{'axes':[]})
        g.execute_subtree(side)
        self.assertNotIn(r,g.cached_packets)
        self.assertTrue(g.nodes[r].upload_after)
        self.assertEqual(g.execute_subtree(tail)['recomputed_nodes'],[tail])
        self.assertIs(g.cached_packets[cp],pinned)
        self.assertEqual(g.export_node,tail)
        self.assertTrue(g._can_export_result(cp))
        self.assertTrue(build_figure_data_export(g,cp,'integrated_eels_1d','npy'))
        with patch.object(g,'_evaluate',side_effect=AssertionError('must not replay sealed inputs')):
            self.assertEqual(g.execute_subtree(cp)['resumed_checkpoint'],cp)
            self.assertEqual(g.export_node,cp)
        self.assertTrue(g.nodes[a].released)
        recipe = g.export_recipe_dict()
        g.save_recipe('flag')
        self.assertTrue(next(n for n in g.preview_recipe(g.recipe_filename) if n['node_id']==cp)['checkpoint'])
        g.set_checkpoint(cp,False)
        with self.assertRaisesRegex(ValueError,'上传'):
            g.execute_subtree(r)
        with self.assertRaisesRegex(ValueError,'上传'):
            g.set_root_dataset(r,self.item)
        g.load_recipe_dict(recipe)
        self.assertFalse(g.nodes[cp].pinned)
        with self.assertRaisesRegex(ValueError,'上传'):
            g.execute_subtree(r)
        g.set_root_dataset(r,self.item,uploaded_at=monotonic_ns())
        g.execute_subtree(tail)
        self.assertTrue(g.nodes[cp].pinned)
        self.assertEqual(g.execute_subtree(tail)['recomputed_nodes'],[tail])

    def test_checkpoint_cannot_pin_an_already_released_result_but_survives_later_play(self):
        g, r = self.g, self.r
        leaf = self.add(r)
        g.execute_all()
        self.assertTrue(g.nodes[leaf].released)
        with self.assertRaisesRegex(ValueError, '先点 ▶ 执行'):
            g.set_checkpoint(leaf, True)
        self.assertFalse(g.nodes[leaf].checkpoint or g.nodes[leaf].pinned)
        g.execute_subtree(leaf)
        packet = g.cached_packets[leaf]
        g.set_checkpoint(leaf, True)
        g.execute_all()
        state = next(n for n in g.serialize_state()['nodes'] if n['node_id'] == leaf)
        self.assertTrue(state['pinned'] and state['can_export'])
        self.assertFalse(state['can_release'] or state['released'])
        self.assertIs(g.cached_packets[leaf], packet)

    def test_automatic_join_priority_and_release_during_run_not_at_return(self):
        g,r = self.g,self.r
        a,b,unrelated = self.add(r),self.add(r),self.add(r)
        a_tail = self.add(a)
        join = self.add(b,'cross_branch_compare',ref_node_ids=[a_tail])
        seen = []
        def observe(nid):
            seen.append(nid)
            self.assertEqual(g.progress['current'],nid)
            if nid == join:
                self.assertNotIn(a,g.cached_results)
                self.assertIn(a_tail,g.cached_results)
            if nid == unrelated:
                self.assertTrue(g.nodes[a_tail].released)
                self.assertTrue(g.nodes[b].released)
        # join is visually below unrelated but becomes ready just after b
        result = g.execute_all(priority=[a,a_tail,b,unrelated,join,r],visit=observe)
        self.assertEqual(seen,[r,a,a_tail,b,join,unrelated])
        self.assertEqual(result['skipped'],{})
        self.assertIsNone(g.progress)
        self.assertEqual(set(g.cached_packets),{r})
        self.assertTrue(g.nodes[unrelated].released)

    def test_join_replay_stops_at_different_resident_frontiers(self):
        g, r = self.g, self.r
        left, right = self.add(r), self.add(r)
        gap = self.add(left)
        join = self.add(gap, 'cross_branch_compare', ref_node_ids=[right])
        tail = self.add(join)
        final = self.add(tail)
        self.add(left)   # unread edges hold both sides of the join's frontier
        self.add(right)
        self.assertFalse(g.execute_subtree(tail)['skipped'])
        self.assertTrue(g.nodes[gap].released and g.nodes[join].released)
        before = {i: g.cached_packets[i] for i in (r, left, right, tail)}
        self.assertEqual(g.execute_subtree(join)['recomputed_nodes'], [gap, join])
        for i, pkt in before.items():
            self.assertIs(g.cached_packets[i], pkt)
        self.assertTrue(g.nodes[gap].released)
        self.assertNotIn(tail, g.dirty_nodes)
        self.assertEqual(g.execute_subtree(final)['recomputed_nodes'], [final])
        self.assertTrue(g.nodes[join].released)

    def test_manual_leaf_lifetime_and_release_guards_with_two_collectors(self):
        g, r = self.g, self.r
        a, b = self.add(r), self.add(r)
        g.execute_subtree(a)
        first = g.cached_packets[a]
        g.execute_subtree(b)
        self.assertIs(g.cached_packets[a], first)
        self.assertNotEqual(g.export_node, a)
        g.add_endpoint()
        g.add_endpoint()
        g.set_checkpoint(b, True)
        with self.assertRaisesRegex(ValueError, '末端'):
            g.release_leaf(b)
        with self.assertRaisesRegex(ValueError, '末端'):
            g.release_leaf(r)
        g.toggle_figure_check(a, 'integrated_eels_1d', True, 3, target='ppt')
        g.release_leaf(a)
        self.assertTrue(g.nodes[a].released)
        self.assertNotIn(a, set(g.cached_packets) | set(g.cached_results) | set(g._claim_checks))
        self.assertEqual(g.nodes[a].checked_figures['integrated_eels_1d'], 3)
        with self.assertRaisesRegex(ValueError, '末端'):
            g.release_leaf(a)

    def test_collectors_never_wait_for_or_retain_scientific_leaf_packets(self):
        g, r = self.g, self.r
        a, b = self.add(r), self.add(r)
        ends = [g.add_endpoint().node_id for _ in range(2)]
        def observe(nid):
            if nid in (b, *ends):
                self.assertNotIn(a, g.cached_results.keys())
                self.assertTrue(all(a in g.nodes[e].consumed for e in ends))
            if nid in ends:
                self.assertNotIn(b, g.cached_packets.keys())
        self.assertFalse(g.execute_all(visit=observe, priority=[r,a,b,*ends])['skipped'])

    def test_open_ended_play_writes_selected_leaf_before_releasing_it(self):
        g, r = self.g, self.r
        a = self.add(r)
        g.execute_subtree(a)
        slot = 'integrated_eels_1d'
        for target in ('data', 'image', 'ppt'):
            g.toggle_figure_check(a, slot, True, 2, target=target)
        with zipfile.ZipFile(io.BytesIO(build_workflow_exports(g, []))) as z:
            self.assertTrue(any(k.endswith(slot+'.npy') for k in z.namelist()))
            png = z.read(next(k for k in z.namelist() if k.endswith(slot+'.png')))
            with zipfile.ZipFile(io.BytesIO(z.read(next(k for k in z.namelist() if k.endswith('.pptx'))))) as ppt:
                self.assertIn(png, [ppt.read(k) for k in ppt.namelist() if k.startswith('ppt/media/')])
            self.assertFalse(any(n['block_id']=='export_sink' for n in json.loads(z.read('pipeline.workflow.json'))['nodes']))
        self.assertTrue(g.nodes[a].released)
        self.assertNotIn(a, g.cached_packets.keys())
        with patch('workbench.forward_export.write_figure_data', side_effect=OSError('leaf write failed')):
            with self.assertRaisesRegex(OSError, 'leaf write failed'):
                build_workflow_exports(g, [])
        self.assertIn(a, g.cached_packets.keys())  # not freed before the last requested write succeeds
        self.assertFalse(g.nodes[a].released)
        self.assertNotIn(r, g.nodes[a].consumed)

    def test_mapped_intermediate_is_gone_before_later_computation(self):
        g,r = self.g,self.r
        pool = self.add(r,'spatial_pooling')
        reduced = self.add(pool)
        tail = self.add(reduced)
        mapped = []
        def observe(nid):
            if nid == pool:
                data = g.cached_packets[pool].data
                self.assertIsInstance(data,np.memmap)
                mapped.append(weakref.ref(data))
            if nid == tail:
                gc.collect()
                self.assertIsNone(mapped[0]())
                self.assertNotIn(pool,g._claim_checks)
        with patch('workbench.kernels.large_arrays.MAP_BYTES',1):
            self.assertFalse(g.execute_all(visit=observe)['skipped'])

    def test_batch_streams_each_samples_own_field(self):
        g,r = self.g,self.r
        items = [i for i in scan_synchronized_directory(self.item.eels_path.parent) if i.modality == self.item.modality]
        self.assertGreaterEqual(len(items),2)
        g.add_endpoint({'scope':'batch'})
        g.toggle_figure_check(r,'linked_eels',True,target='data')
        with zipfile.ZipFile(io.BytesIO(build_workflow_exports(g,items))) as z:
            samples = json.loads(z.read('outputs.json'))[0]['samples']
            self.assertEqual(len(samples),len(items))
            for entry in samples:
                member = next(k for k in z.namelist() if f"/{entry['sample_id']}/" in k and k.endswith('_linked_eels.npy'))
                item = next(i for i in items if i.group_key == entry['root_datasets'][r]['group_key'])
                np.testing.assert_array_equal(np.load(io.BytesIO(z.read(member))),np.load(item.eels_path))

    def test_streaming_export_uses_captured_picture_and_pre_release_field(self):
        g,r = self.g,self.r
        origin = g.cached_packets[r].data.copy()
        a = self.add(r)
        end = g.add_endpoint().node_id
        g.toggle_figure_check(r,'linked_eels',True,2,target='ppt')
        g.toggle_figure_check(r,'linked_eels',True,target='image')
        g.toggle_figure_check(r,'linked_eels',True,target='data')
        with zipfile.ZipFile(io.BytesIO(build_workflow_exports(g,[]))) as z:
            field = next(k for k in z.namelist() if k.endswith('_linked_eels.npy'))
            png = z.read(field[:-4]+'.png')
            with zipfile.ZipFile(io.BytesIO(z.read(next(k for k in z.namelist() if k.endswith('.pptx'))))) as ppt:
                self.assertIn(png,[ppt.read(k) for k in ppt.namelist() if k.startswith('ppt/media/')])
            np.testing.assert_array_equal(np.load(io.BytesIO(z.read(field))),origin)
        self.assertEqual(set(g.cached_packets),{r,end})
        self.assertEqual(g.cached_packets[end].data.nbytes,0)
        with self.assertRaises(ValueError):
            figure_image_export(g,r,'linked_eels','png')
        # Failure writing an artifact never marks the child's unread edge consumed.
        with patch('workbench.forward_export.write_figure_data',side_effect=OSError('test disk full')):
            with self.assertRaisesRegex(OSError,'disk full'):
                build_workflow_exports(g,[])
        self.assertIsNone(g.progress)
        self.assertNotIn(r,g.nodes[a].consumed)
