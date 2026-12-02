"""Independent source roots, trusted source resolution and fixed-reference replay.

Temporary synthetic data only; no raw experiment reads or recipe writes.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import scan_synchronized_directory


class MultiIngestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        data_dir = self.root / "sample_data"
        data_dir.mkdir()
        e = np.arange(40.)
        for acq, factor in [(1, 1.), (2, 2.), (3, 3.)]:
            stem = data_dir / f"Sequence Synchronized EELS {acq}"
            np.save(str(stem) + ".npy", factor * (50. + e))
            Path(str(stem) + ".json").write_text(json.dumps({
                "dimensional_calibrations": [{"offset": 0., "scale": .1, "units": "eV"}]
            }))
        self.items = scan_synchronized_directory(data_dir)
        self.engine = WorkbenchEngine(self.root)
        self.engine.register_datasets(self.items)
        self.primary = self.engine.add_root_block(item=self.items[0])

    def extra(self):
        return self.engine.add_root_block(item=self.items[1])

    def test_new_source_is_parentless_independent_and_isolated_on_source_selection(self):
        primary = self.engine.cached_packets[self.primary.node_id]
        extra = self.extra()
        self.assertIsNone(extra.parent_id)
        self.assertEqual(extra.params["dataset_key"], self.items[1].group_key)
        np.testing.assert_array_equal(self.engine.cached_packets[extra.node_id].data, primary.data * 2)
        self.assertIs(self.engine.cached_packets[self.primary.node_id], primary)
        self.engine.set_root_dataset(extra.node_id, self.items[2])
        self.assertIs(self.engine.cached_packets[self.primary.node_id], primary)
        fixed = self.engine.cached_packets[extra.node_id]
        self.engine.set_root_dataset(self.primary.node_id, self.items[1])
        self.assertIs(self.engine.cached_packets[extra.node_id], fixed)
        np.testing.assert_array_equal(self.engine.cached_packets[self.primary.node_id].data, primary.data * 2)
        state = {n["node_id"]: n for n in self.engine.serialize_state()["nodes"]}
        self.assertEqual(state[extra.node_id]["dataset"]["group_key"], self.items[2].group_key)
        self.assertTrue(state[self.primary.node_id]["can_delete"])
        self.assertTrue(state[extra.node_id]["can_delete"])

    def test_cross_file_comparison_invalidates_references_and_pins_source_during_batch_replay(self):
        extra = self.extra()
        compare = self.engine.add_child_block(self.primary.node_id, "cross_branch_compare", {
            "ref_node_ids": [extra.node_id], "normalize": False
        })
        before = self.engine.cached_packets[compare.node_id]
        self.engine.set_root_dataset(extra.node_id, self.items[2])
        self.assertIsNot(self.engine.cached_packets[compare.node_id], before)
        run = self.engine.run_recipe_on_dataset(self.items[1])
        primary = run["results"][self.primary.node_id].packet
        fixed = run["results"][extra.node_id].packet
        np.testing.assert_array_equal(fixed.data, primary.data * 1.5)
        self.assertEqual(run["root_datasets"][extra.node_id]["group_key"], self.items[2].group_key)
        self.assertEqual(run["root_datasets"][self.primary.node_id]["group_key"], self.items[1].group_key)
        self.assertEqual(self.engine.active_dataset.group_key, self.items[0].group_key)

    def test_deleting_an_extra_root_removes_dependent_comparisons_but_keeps_main_source(self):
        extra = self.extra()
        child = self.engine.add_child_block(extra.node_id, "eels_spatial_integrate")
        compare = self.engine.add_child_block(self.primary.node_id, "cross_branch_compare", {
            "ref_node_ids": [child.node_id]
        })
        self.engine.delete_subtree(extra.node_id)
        self.assertEqual(set(self.engine.nodes), {self.primary.node_id})
        self.assertNotIn(compare.node_id, self.engine.cached_packets)
        self.engine.delete_subtree(self.primary.node_id)
        self.assertFalse(self.engine.nodes)

    def test_deleting_primary_keeps_survivor_pinned_and_rejects_fake_batch_replays(self):
        from workbench.workflow_export import build_workflow_exports
        extra = self.extra()
        terminal = self.engine.add_endpoint({'scope': 'batch'})
        pinned = extra.params['dataset_key']
        self.engine.delete_subtree(self.primary.node_id)
        self.assertIn(extra.node_id, self.engine.nodes)
        self.assertEqual(self.engine.nodes[extra.node_id].params['dataset_key'], pinned)
        self.assertEqual(self.engine.active_dataset.group_key, pinned)
        self.assertEqual(self.engine.nodes[terminal.node_id].parent_id, extra.node_id)
        with self.assertRaisesRegex(ValueError, '固定来源'):
            build_workflow_exports(self.engine, self.items)

    def test_missing_fixed_source_and_key_collision_fail_without_retargeting_or_partial_graph_changes(self):
        extra = self.extra()
        recipe = self.engine.export_recipe_dict()
        packet = self.engine.cached_packets[extra.node_id]
        with self.assertRaisesRegex(ValueError, "尚未导入"):
            self.engine.update_node_params(extra.node_id, {"dataset_key": "not-imported"})
        self.assertEqual(self.engine.export_recipe_dict(), recipe)
        self.assertIs(self.engine.cached_packets[extra.node_id], packet)
        other = self.root / "collision"
        other.mkdir()
        (other / self.items[1].eels_path.name).write_bytes(b"not even a scientific array")
        duplicate = scan_synchronized_directory(other)[0]
        with self.assertRaisesRegex(ValueError, "数据键冲突"):
            self.engine.set_root_dataset(extra.node_id, duplicate)
        self.assertEqual(self.engine.export_recipe_dict(), recipe)
        self.assertIs(self.engine.datasets[self.items[1].group_key], self.items[1])

    def test_fixed_sources_roundtrip_from_registered_files_without_saving_recipes(self):
        extra = self.extra()
        self.engine.add_child_block(extra.node_id, "eels_spatial_integrate")
        recipe = self.engine.export_recipe_dict()
        clone = WorkbenchEngine(self.root)
        clone.register_datasets(self.items)
        clone.active_dataset = self.items[0]
        clone.load_recipe_dict(recipe)
        self.assertEqual(clone.export_recipe_dict(), recipe)
        np.testing.assert_array_equal(clone.cached_packets[extra.node_id].data,
                                      self.engine.cached_packets[extra.node_id].data)
        frozen = self.engine.snapshot()
        self.engine.set_root_dataset(extra.node_id, self.items[2])
        self.assertEqual(frozen.nodes[extra.node_id].params["dataset_key"], self.items[1].group_key)
        self.assertFalse(list(self.engine.recipes_dir.iterdir()))

    def test_sources_cannot_be_children_or_intermediate_edge_insertions(self):
        recipe = self.engine.export_recipe_dict()
        with self.assertRaises(ValueError):
            self.engine.add_child_block(self.primary.node_id, "ingest_synchronized")
        with self.assertRaises(ValueError):
            self.engine.add_root_block("eels_spatial_integrate")
        self.assertEqual(self.engine.export_recipe_dict(), recipe)


if __name__ == "__main__":
    unittest.main()
