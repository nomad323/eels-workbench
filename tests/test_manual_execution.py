"""Interactive API: editing a graph is not permission to run its operators."""
import io
import json
import tempfile
import unittest
import zipfile
from unittest.mock import patch

from fastapi import HTTPException
from workbench import server
from workbench.demo_data import ensure_demo_datasets
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import scan_synchronized_directory


class ManualExecutionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.graph = WorkbenchEngine(tmp.name, manual_execution=True)
        swap = patch.object(server, 'engine', self.graph)
        swap.start()
        self.addCleanup(swap.stop)
        self.source = scan_synchronized_directory(ensure_demo_datasets(self.graph.workspace_dir / 'data'))[0]
        self.root = self.graph.add_root_block(item=self.source, apply_import=True).node_id

    def add(self, parent, block):
        params = {'register_members': False} if block == 'eels_spatial_integrate' else {}
        return server.api_add_node(server.AddNodeReq(parent_id=parent, block_id=block, params=params))['added_node_id']

    def run_node(self, nid):
        return server.api_execute_node(nid)['update']

    def state(self):
        return {n['node_id']: n for n in self.graph.serialize_state()['nodes']}

    def test_drafts_keep_published_results_and_run_only_dependency_cone(self):
        a = self.add(self.root, 'haadf_row_align')
        b = self.add(a, 'eels_spatial_integrate')
        other = self.add(self.root, 'eels_spatial_integrate')
        self.assertEqual(set(self.graph.cached_results), {self.root})
        self.assertFalse(self.state()[b]['execution_blocker'])
        self.assertEqual(self.run_node(a)['recomputed_nodes'], [a])
        self.assertTrue(self.state()[b]['pending'])
        self.assertEqual(self.run_node(b)['recomputed_nodes'], [b])
        before = dict(self.graph.cached_results)
        for patch_values in ({'cmap': 'viridis'}, {'max_shift': 2}):
            update = server.api_update_params(a, server.UpdateParamsReq(params=patch_values))
            self.assertEqual(update['update']['recomputed_nodes'], [])
            self.assertEqual(self.graph.cached_results, before)
        with self.assertRaisesRegex(ValueError, '执行'):
            server.figure_image_export(self.graph, b, self.graph.cached_results[b].figures[0].slot_id, 'png')
        self.assertFalse(self.state()[b]['execution_blocker'])
        self.graph.delete_subtree(other)
        self.assertIn(self.root, self.graph.cached_results)  # unsealed imports remain reusable
        self.assertEqual(self.run_node(a)['recomputed_nodes'], [a])
        self.assertFalse(self.state()[b]['released'])
        self.assertTrue(self.state()[b]['pending'])
        self.assertIs(self.graph.cached_results[b], before[b])  # stale preview only
        self.assertEqual(self.run_node(b)['recomputed_nodes'], [b])
        self.assertIsNot(self.graph.cached_results[b], before[b])
        self.assertEqual(self.graph.nodes[a].published_params['max_shift'], 2)

    def test_recipe_and_insertion_allow_incompatible_blocks_without_computing(self):
        recipe = {'nodes': [dict(node_id='r', block_id='ingest_synchronized'),
                            dict(node_id='sum', parent_id='r', block_id='eels_spatial_integrate'),
                            dict(node_id='bad', parent_id='sum', block_id='haadf_row_align'),
                            dict(node_id='end', parent_id='bad', block_id='eels_spatial_integrate')]}
        with patch.object(self.graph, '_evaluate', side_effect=AssertionError('unexpected evaluation')):
            server.api_load_recipe(server.LoadRecipeReq(recipe=recipe))
        self.assertEqual(set(self.graph.cached_packets), {'r'})
        self.assertEqual(self.run_node('sum')['recomputed_nodes'], ['sum'])
        self.assertTrue(self.state()['bad']['execution_blocker'])
        with patch.object(self.graph, '_evaluate', side_effect=AssertionError('must not run an incompatible operator')):
            with self.assertRaises(HTTPException):
                self.run_node('bad')
            self.assertTrue(self.state()['bad']['can_bypass'])
            server.api_delete_node('bad', keep_children=True)
            self.assertEqual(self.graph.nodes['end'].parent_id, 'sum')
            added = server.api_insert_node(server.InsertNodeReq(parent_id='sum', child_id='end', block_id='frame_stack'))['added_node_id']
            self.assertTrue(self.state()[added]['execution_blocker'])
            self.graph.delete_subtree(added, keep_children=True)
        self.assertEqual(self.run_node('end')['recomputed_nodes'], ['end'])

    def test_replace_keeps_identity_connections_and_downstream_settings_without_computing(self):
        current = self.add(self.root, 'haadf_row_align')
        tail = self.add(current, 'eels_spatial_integrate')
        sibling = self.add(self.root, 'eels_spatial_integrate')
        comparison = self.add(sibling, 'cross_branch_compare')
        self.graph.update_node_params(comparison, {'ref_node_ids': [current]})
        terminal = self.graph.add_endpoint({'report_name': 'Keep this output'}).node_id
        self.run_node(tail)
        self.run_node(sibling)
        self.graph.nodes[current].checked_figures = {'old_plot': 2}
        self.graph.nodes[current].checked_exports = {'old_plot': ['data']}
        self.graph.nodes[tail].checked_figures = {'tail_plot': 4}
        self.graph.nodes[terminal].params['figure_keys'] = [f'{current}::old_plot']
        before = self.graph.export_recipe_dict()
        order = list(self.graph.node_order)
        self.assertIn(self.root, self.graph.cached_packets)
        sibling_result = self.graph.cached_results[sibling]
        self.assertTrue(self.state()[current]['can_replace'])
        with patch.object(self.graph, '_evaluate', side_effect=AssertionError('replacement must not compute')):
            response = server.api_replace_node(current, server.ReplaceNodeReq(block_id='spatial_pooling'))
        self.assertEqual(response['replaced_node_id'], current)
        self.assertEqual(self.graph.node_order, order)
        self.assertEqual(self.graph.nodes[current].block_id, 'spatial_pooling')
        self.assertEqual(self.graph.nodes[current].parent_id, self.root)
        self.assertNotIn('max_shift', self.graph.nodes[current].params)
        self.assertEqual(self.graph.nodes[current].checked_figures, {})
        self.assertEqual(self.graph.nodes[current].checked_exports, {})
        self.assertFalse(self.graph.nodes[current].has_executed)
        self.assertTrue(self.graph.nodes[tail].has_executed)
        self.assertEqual([n for n in self.graph.export_recipe_dict()['nodes'] if n['node_id'] != current],
                         [n for n in before['nodes'] if n['node_id'] != current])
        for nid in (current, tail, comparison, terminal):
            self.assertNotIn(nid, self.graph.cached_results)
            self.assertNotIn(nid, self.graph.cached_packets)
            self.assertNotIn(nid, self.graph._claim_checks)
            self.assertIn(nid, self.graph.dirty_nodes)
        self.assertIs(self.graph.cached_results[sibling], sibling_result)
        self.assertIn(self.root, self.graph.cached_packets)
        self.assertTrue(self.state()[current]['pending'])
        self.assertEqual(self.run_node(tail)['recomputed_nodes'], [current, tail])

    def test_replace_rejects_protected_or_invalid_blocks_atomically(self):
        current = self.add(self.root, 'haadf_row_align')
        partition = self.add(self.root, 'auto_partition')
        self.run_node(partition)
        area = next(nid for nid, node in self.graph.nodes.items() if node.block_id == 'partition_area')
        terminal = self.graph.add_endpoint().node_id
        for nid in (self.root, partition, area, terminal):
            self.assertFalse(self.state()[nid]['can_replace'])
        cases = [(nid, 'spatial_pooling') for nid in (self.root, partition, area, terminal, 'missing')]
        cases += [(current, block) for block in ('missing', 'ingest_synchronized', 'partition_area',
                                                'export_sink', 'spatial_crop', 'haadf_row_align')]
        for nid, block in cases:
            with self.subTest(node=nid, replacement=block):
                before = self.graph.export_recipe_dict()
                cached = dict(self.graph.cached_results)
                dirty = set(self.graph.dirty_nodes)
                with self.assertRaises(HTTPException):
                    server.api_replace_node(nid, server.ReplaceNodeReq(block_id=block))
                self.assertEqual(self.graph.export_recipe_dict(), before)
                self.assertEqual(self.graph.dirty_nodes, dirty)
                self.assertEqual(set(self.graph.cached_results), set(cached))
                for key in cached:
                    self.assertIs(self.graph.cached_results[key], cached[key])

    def test_offline_replacement_computes_and_rolls_back_failed_evaluation(self):
        self.graph.manual_execution = False
        current = self.add(self.root, 'haadf_row_align')
        tail = self.add(current, 'eels_spatial_integrate')
        self.graph.replace_block(current, 'spatial_pooling')
        self.assertIn(current, self.graph.cached_results)
        self.assertIn(tail, self.graph.cached_results)
        self.assertEqual(self.graph.nodes[tail].parent_id, current)
        before = self.graph.export_recipe_dict()
        cached = dict(self.graph.cached_results)
        dirty = set(self.graph.dirty_nodes)
        with patch.object(self.graph, '_evaluate', side_effect=ValueError('test evaluation failure')):
            with self.assertRaisesRegex(ValueError, 'test evaluation failure'):
                self.graph.replace_block(current, 'spectrum_normalize')
        self.assertEqual(self.graph.export_recipe_dict(), before)
        self.assertEqual(self.graph.dirty_nodes, dirty)
        for nid in cached:
            self.assertIs(self.graph.cached_results[nid], cached[nid])
        with self.assertRaisesRegex(ValueError, '不兼容'):
            self.graph.replace_block(current, 'frame_stack')
        self.assertEqual(self.graph.export_recipe_dict(), before)

    def test_replacing_multi_input_block_discards_old_inputs_not_outgoing_references(self):
        reference = self.add(self.root, 'eels_spatial_integrate')
        current = self.add(self.root, 'cross_branch_compare')
        self.graph.update_node_params(current, {'ref_node_ids': [reference]})
        tail = self.add(current, 'eels_spatial_integrate')
        with patch.object(self.graph, '_evaluate', side_effect=AssertionError('replacement must not compute')):
            self.graph.replace_block(current, 'frame_stack')  # incompatible without t, but still editable
        self.assertNotIn('ref_node_ids', self.graph.nodes[current].params)
        self.assertEqual(self.graph.nodes[tail].parent_id, current)
        self.assertTrue(self.state()[current]['execution_blocker'])
        self.assertIn(reference, self.graph.nodes)

    def test_can_build_before_import_without_computing_or_binding_another_root(self):
        self.graph.clear_session()
        root = server.api_add_root(server.AddRootReq())['added_node_id']
        extra = server.api_add_root(server.AddRootReq())['added_node_id']
        child = self.add(root, 'haadf_row_align')
        self.assertEqual(self.graph.cached_results, {})
        self.graph.set_root_dataset(root, self.source)
        self.assertEqual(set(self.graph.cached_results), {root})
        self.assertFalse(self.state()[child]['execution_blocker'])
        self.assertTrue(self.state()[extra]['execution_blocker'])
        self.assertIsNone(self.state()[extra]['dataset'])
        self.graph.set_root_dataset(extra, self.source)
        self.assertEqual(self.graph.nodes[extra].params['dataset_key'], self.source.group_key)
        self.assertNotIn(child, self.graph.cached_results)

    def test_missing_pinned_source_and_invalid_structure_are_distinct(self):
        self.graph.load_recipe_dict({'nodes': [dict(node_id='no_file', block_id='ingest_synchronized', params={'dataset_key':'missing'})]})
        self.assertIn('尚未导入', self.state()['no_file']['execution_blocker'])
        with self.assertRaisesRegex(ValueError, '引用节点不存在'):
            self.graph.load_recipe_dict({'nodes':[dict(node_id='bad', parent_id='missing', block_id='haadf_row_align')]})
        self.assertEqual(set(self.state()), {'no_file'})

    def test_generated_ports_and_reference_dependents_are_in_scope(self):
        part = self.add(self.root, 'auto_partition')
        other = self.add(self.root, 'eels_spatial_integrate')
        compare = self.graph.add_child_block(part, 'cross_branch_compare', {'ref_node_ids':[other]}).node_id
        with patch.object(self.graph, '_evaluate', wraps=self.graph._evaluate) as evaluate:
            update = self.run_node(part)
            ports = {n.node_id for n in self.graph.nodes.values() if n.block_id == 'partition_area'}
            self.assertTrue(ports)
            self.assertEqual(update, {'recomputed_nodes':[part], 'skipped':{}})
            self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(self.run_node(compare)['recomputed_nodes'], [other, compare])
        self.assertEqual(self.run_node(other)['recomputed_nodes'], [other])
        port = sorted(ports)[0]
        self.assertEqual(self.run_node(port)['recomputed_nodes'], [port])
        self.assertEqual(set(self.run_node(part)['recomputed_nodes']), {part})
        self.assertTrue(ports - {port} <= self.graph.dirty_nodes)

    def test_loaded_tree_middle_pulls_only_its_chain_and_reuses_clean_inputs(self):
        self.graph.load_recipe_dict({'nodes': [
            dict(node_id='r', block_id='ingest_synchronized', params={'override_dispersion':0.02}),
            dict(node_id='align', parent_id='r', block_id='haadf_row_align'),
            dict(node_id='mid', parent_id='align', block_id='eels_spatial_integrate'),
            dict(node_id='tail', parent_id='mid', block_id='eels_spatial_integrate'),
            dict(node_id='side', parent_id='r', block_id='auto_partition')]})
        self.assertEqual(self.graph.cached_results, {})
        self.assertFalse(self.state()['mid']['execution_blocker'])
        self.assertEqual(self.run_node('mid')['recomputed_nodes'], ['r','align','mid'])
        self.assertEqual(self.run_node('mid')['recomputed_nodes'], ['align','mid'])
        self.assertEqual(self.graph.dirty_nodes, {'tail','side'})
        self.graph.update_node_params('align', {'max_shift':2})
        self.assertEqual(self.run_node('tail')['recomputed_nodes'], ['align','mid','tail'])
        self.assertNotIn('side', self.graph.cached_packets)

    def test_play_exports_valid_data_without_claiming_a_missing_root_or_replaying(self):
        from workbench.workflow_export import build_workflow_exports
        self.graph.load_recipe_dict({'nodes': [
            dict(node_id='active', block_id='ingest_synchronized'),
            dict(node_id='unbound', block_id='ingest_synchronized', params={'dataset_key':'missing'})]})
        self.graph.add_endpoint()
        self.graph.toggle_figure_check('active', 'linked_eels', True, target='data')
        with patch.object(self.graph, '_evaluate', wraps=self.graph._evaluate) as evaluate:
            archive = build_workflow_exports(self.graph, [])
            self.assertEqual(evaluate.call_count, 2)  # producer and terminal, no post hoc replay
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            sample = json.loads(z.read('outputs.json'))[0]['samples'][0]
            self.assertEqual(set(sample['root_datasets']), {'active'})
            self.assertIn('unbound', ' '.join(sample['warnings']))
            self.assertTrue(any(name.endswith('_linked_eels.npy') for name in z.namelist()))

    def test_global_play_without_terminal_publishes_new_ports_and_skips_bad_branch(self):
        part = self.add(self.root, 'auto_partition')
        integrated = self.add(self.root, 'eels_spatial_integrate')
        bad = self.add(integrated, 'haadf_row_align')
        tail = self.add(bad, 'eels_spatial_integrate')
        self.assertFalse(self.state()[tail]['execution_blocker'])  # input shape not yet known
        for n in self.graph.nodes.values():
            n.checked_figures.clear()  # explicitly request computation only
        data = json.loads(server.api_play().body)
        done = data['update']['recomputed_nodes']
        self.assertEqual(set(done), set(self.graph.nodes) - {bad, tail})
        self.assertEqual(len(set(done)), len(done))
        self.assertTrue(any(self.graph.nodes[n].block_id == 'partition_area' for n in done))
        self.assertEqual(set(data['update']['skipped']), {bad, tail})
        self.assertTrue(self.state()[tail]['execution_blocker'])
        self.assertTrue(self.state()[part]['released'])
        self.assertTrue(self.state()[part]['figures'][0]['historical'])
