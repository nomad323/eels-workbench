"""Cache regressions and an optional synthetic state-serialization microbenchmark.

No changes to scientific normalization, figure rendering or export layouts.
Run: .venv/bin/python -m tests.test_state_efficiency --benchmark
"""
import base64
import json
import sys
import tempfile
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY, BlockResult
from workbench.blocks import load_builtin_blocks
from workbench.engine import GraphNode, WorkbenchEngine
from workbench.packet import DataPacket
from workbench.plotting import RenderedFigure


def fixture(directory, shape=(8, 9, 16), count=4):
    load_builtin_blocks()
    engine = WorkbenchEngine(directory)
    data = np.ones(shape)
    data.flat[0] = np.nan
    for i in range(count):
        nid = f"n{i}"
        block = "ingest_synchronized" if i == 0 else "eels_spatial_integrate"
        params = BLOCK_REGISTRY[block].default_params()
        if i:
            params["axes"] = []
        engine.nodes[nid] = GraphNode(nid, block, f"n{i-1}" if i else None, params)
        engine.node_order.append(nid)
        packet = DataPacket(sample_id="synthetic_cache", axes=["y", "x", "E"], data=data)
        engine.cached_packets[nid] = packet
        # Mock preview bytes: this test concerns encoding, not PNG rendering validity.
        figure = RenderedFigure("preview", "Synthetic", png_bytes=b"synthetic-preview" * 2048)
        engine.cached_results[nid] = BlockResult(packet, [figure])
    return engine


class StateEfficiencyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = fixture(tmp.name)

    def test_summary_cache_keeps_identical_json_and_does_not_rescan_unchanged_packets(self):
        original = DataPacket.claim_check_summary
        calls = []
        def counted(packet):
            calls.append(packet)
            return original(packet)
        with patch.object(DataPacket, "claim_check_summary", counted):
            first = self.engine.serialize_state()
            self.assertEqual(len(calls), 4)
            second = self.engine.serialize_state()
            self.assertEqual(json.dumps(first, ensure_ascii=False), json.dumps(second, ensure_ascii=False))
            self.assertEqual(len(calls), 4)
            first["nodes"][0]["claim_check"]["axis_ranges"]["E"]["min"] = -999
            self.assertEqual(self.engine.serialize_state(), second)
            self.engine._claim_checks.clear()
            self.assertEqual(self.engine.serialize_state(), second)
            self.assertEqual(len(calls), 8)

    def test_packet_replacement_invalidates_summary_and_snapshot_keeps_its_packet(self):
        before = self.engine.serialize_state()
        frozen = self.engine.snapshot()
        old = self.engine.cached_packets["n2"]
        new = old.copy_with(data=old.data * 2, warnings=["new packet"])
        self.engine.cached_packets["n2"] = new
        self.engine.cached_results["n2"] = BlockResult(new)
        state = self.engine.serialize_state()
        self.assertEqual(state["nodes"][2]["claim_check"]["value_range"], [2., 2.])
        self.assertEqual(frozen.serialize_state(), before)
        self.assertIs(frozen.cached_packets["n2"], old)

    def test_preview_base64_cache_reuses_bytes_and_invalidates_on_replacement(self):
        fig = self.engine.cached_results["n0"].figures[0]
        with patch("workbench.plotting.base64.b64encode", wraps=base64.b64encode) as encode:
            one = fig.png_data_url
            self.assertEqual(fig.png_data_url, one)
            self.assertEqual(encode.call_count, 1)
            fig.png_bytes = b"replacement"
            self.assertEqual(fig.png_data_url, "data:image/png;base64,cmVwbGFjZW1lbnQ=")
            self.assertEqual(encode.call_count, 2)
            fig.png_bytes = b""
            self.assertEqual(fig.png_data_url, "")
            self.assertEqual(encode.call_count, 2)

    def test_noop_skips_render_but_a_changed_light_parameter_renders_once(self):
        self.engine.serialize_state()
        definition = BLOCK_REGISTRY["eels_spatial_integrate"]
        packet = self.engine.cached_packets["n3"]
        with patch.object(definition, "render_fn", return_value=([], {}, "ok", "")) as render:
            self.assertEqual(self.engine.update_node_params("n3", {"axes": []})["recomputed_nodes"], [])
            render.assert_not_called()
            result = self.engine.update_node_params("n3", {"weight_mode": "e2"})
            self.assertEqual(result["mode"], "light_fast")
            render.assert_called_once()
        with patch.object(DataPacket, "claim_check_summary", side_effect=AssertionError("unnecessary scan")):
            self.engine.serialize_state()
        self.assertIs(self.engine.cached_packets["n3"], packet)

    def test_dependency_walk_includes_multireferences_and_deletion_releases_cache(self):
        self.engine.serialize_state()
        self.engine.nodes["n2"].params["ref_node_ids"] = ["n0"]
        self.assertEqual(self.engine._descendants_of("n0"), {"n1", "n2", "n3"})
        self.engine.delete_subtree("n1")
        self.assertEqual(set(self.engine._claim_checks), {"n0"})
        self.assertEqual(set(self.engine.nodes), {"n0"})

    def test_transaction_restores_cached_summary_after_failure(self):
        state = self.engine.serialize_state()
        with self.assertRaises(ValueError):
            self.engine.load_recipe_dict({"nodes": [{"node_id": "bad", "parent_id": "missing", "block_id": "eels_spatial_integrate"}]})
        self.assertEqual(self.engine.serialize_state(), state)
        self.assertEqual(len(self.engine._claim_checks), 4)


def benchmark():
    with tempfile.TemporaryDirectory() as directory:
        engine = fixture(directory, shape=(64, 64, 1024))
        iterations = 8
        times = {}
        states = []
        for mode in ("cache_cleared", "cache_reused"):
            start = perf_counter()
            for _ in range(iterations):
                if mode == "cache_cleared":
                    engine._claim_checks.clear()
                    for result in engine.cached_results.values():
                        for figure in result.figures:
                            figure._preview_source = None
                state = engine.serialize_state()
            times[mode] = (perf_counter() - start) * 1000 / iterations
            states.append(state)
        assert states[0] == states[1]
        print(json.dumps({"synthetic_shape": [64, 64, 1024], "nodes": 4, "iterations": iterations,
                          "ms_per_serialize": times, "identical_state": True}, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
