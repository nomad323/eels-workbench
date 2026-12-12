"""Regression boundaries for adding blocks. Synthetic packets and temporary libraries only."""
from copy import deepcopy
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY, ParamSpec, register_block
from workbench.blocks import FIT_BLOCKS, load_builtin_blocks
from workbench.background_scope import MODE
from workbench.engine import WorkbenchEngine
from workbench.packet import DataPacket, ValueStats
from workbench.recipe_graph import parse_recipe


class CollaborationContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def test_full_catalog_reinstalls_after_registry_reset_without_double_wrapping_fits(self):
        with patch.dict(BLOCK_REGISTRY, clear=True):
            load_builtin_blocks()
            installed = dict(BLOCK_REGISTRY)
            self.assertIn("ingest_synchronized", installed)
            self.assertIn("ai_window_advisor", installed)
            self.assertEqual({i for i, d in installed.items() if MODE in d.default_params()}, FIT_BLOCKS)
            load_builtin_blocks()
            self.assertEqual(list(BLOCK_REGISTRY), list(installed))
            self.assertTrue(all(BLOCK_REGISTRY[i] is d for i, d in installed.items()))
            for i in FIT_BLOCKS:
                self.assertEqual(sum(p.name == MODE for p in installed[i].params), 1)

    def test_invalid_definitions_cannot_silently_replace_defaults_or_an_existing_block(self):
        original = BLOCK_REGISTRY["haadf_row_align"]
        for params in ([ParamSpec("flag", ""), ParamSpec("flag", "")], [ParamSpec("flag", "", tier="typo")]):
            with self.assertRaises(ValueError):
                register_block(replace(original, block_id="example", params=params))
            self.assertNotIn("example", BLOCK_REGISTRY)
        with self.assertRaisesRegex(ValueError, "同 ID"):
            register_block(replace(original, title="changed"))
        self.assertIs(BLOCK_REGISTRY[original.block_id], original)

    def test_preview_and_load_reject_the_same_invalid_structure_without_mutation(self):
        root = {"node_id": "r", "block_id": "ingest_synchronized"}
        with TemporaryDirectory() as tmp:
            graph = WorkbenchEngine(tmp, manual_execution=True)
            graph.load_recipe_dict({"nodes": [root]})
            before = graph.export_recipe_dict()
            revision = graph._graph_revision
            path = graph.recipes_dir / "check.workflow.json"
            for extra in ({"node_id": "", "block_id": "ingest_synchronized"},
                          {"node_id": "port", "parent_id": "r", "block_id": "partition_area"},
                          {"node_id": "out", "parent_id": "r", "block_id": "export_sink", "checkpoint": True},
                          {"node_id": "ref", "parent_id": "r", "block_id": "cross_branch_compare",
                           "params": {"ref_node_ids": ["ref"]}}):
                saved = {"nodes": [root, extra]}
                path.write_text(json.dumps(saved), encoding="utf8")
                with self.subTest(extra=extra):
                    with self.assertRaises(ValueError) as preview:
                        graph.preview_recipe(path.name)
                    with self.assertRaisesRegex(ValueError, str(preview.exception)):
                        graph.load_recipe_dict(saved)
                    self.assertEqual(graph.export_recipe_dict(), before)
                    self.assertEqual(graph._graph_revision, revision)

    def test_migrate_legacy_image_data_checks_as_well_as_pages_and_collector_keys(self):
        recipe = {"nodes": [
            {"node_id": "root", "block_id": "ingest_synchronized"},
            {"node_id": "align", "block_id": "haadf_row_align", "parent_id": "root",
             "checked_figures": {"haadf_align_comparison": 2},
             "checked_exports": {"haadf_align_comparison": ["data"], "haadf_shift_trace": ["image"]}},
            {"node_id": "end", "block_id": "export_sink", "parent_id": "root",
             "params": {"figure_keys": ["align::haadf_align_comparison", "deleted::figure"]}}]}
        saved = deepcopy(recipe)
        nodes, order = parse_recipe(recipe)
        self.assertEqual(order, ["root", "align", "end"])
        self.assertEqual(nodes["align"].checked_figures, {"aligned_haadf_clean": 2, "haadf_shift_trace": 2})
        self.assertEqual(nodes["align"].checked_exports, {"aligned_haadf_clean": ["data"], "haadf_shift_trace": ["image"]})
        self.assertEqual(nodes["end"].params["figure_keys"],
                         ["align::aligned_haadf_clean", "align::haadf_shift_trace", "deleted::figure"])
        self.assertEqual(recipe, saved)

    def test_reverse_saved_long_chain_needs_no_recursion(self):
        nodes = [{"node_id": str(i), "parent_id": str(i - 1), "block_id": "spectrum_normalize"}
                 for i in range(1100, 0, -1)]
        nodes.append({"node_id": "0", "block_id": "ingest_synchronized"})
        _, order = parse_recipe({"nodes": nodes})
        self.assertEqual(order, list(map(str, range(1101))))

    def test_packet_copy_preserves_empty_reference_and_rejects_misspelled_fields(self):
        raw = DataPacket('copy', lowloss_ref={}, meta={'label': 'source'})
        copy = raw.copy_with()
        self.assertIs(copy.data, raw.data)
        self.assertEqual(copy.lowloss_ref, {})
        copy.lowloss_ref['test'] = True
        copy.meta['label'] = 'derived'
        self.assertEqual(raw.lowloss_ref, {})
        self.assertEqual(raw.meta['label'], 'source')
        with self.assertRaises(TypeError):
            raw.copy_with(backgound=raw.data)

    def test_claim_check_reports_only_finite_extrema_in_fused_and_streamed_paths(self):
        packet = DataPacket("finite", axes=["E"], data=np.array([np.inf, np.nan, -np.inf, 4., -2.]))
        stats = ValueStats()
        stats.add(packet.data[:3], 0)
        stats.add(packet.data[3:], 2)
        result = packet.claim_check_summary()
        self.assertEqual(result, packet.claim_check_summary(stats=stats))
        self.assertEqual(result["value_range"], [-2., 4.])
        self.assertEqual(result["finite_support_fraction"], .4)

    def test_nonrecipe_json_does_not_hide_valid_library_entries(self):
        with TemporaryDirectory() as tmp:
            graph = WorkbenchEngine(tmp)
            for name, value in (("bad", []), ("bad_nodes", {"nodes": None}), ("good", {"nodes": []})):
                (graph.recipes_dir / (name + ".workflow.json")).write_text(json.dumps(value), encoding="utf8")
            self.assertEqual([r["filename"] for r in graph.list_recipes()], ["good.workflow.json"])
