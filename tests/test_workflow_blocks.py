"""Synthetic contracts for named axes, independent areas, DAG dependencies and Play outputs."""
from __future__ import annotations

import io
import json
from types import SimpleNamespace
import tempfile
import unittest
import zipfile

import numpy as np
from pptx import Presentation

from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition, register_block
from workbench.blocks import load_builtin_blocks
from workbench.blocks.integrate_blocks import _compute_spatial_integrate, _render_spatial_integrate
from workbench.blocks.partition_blocks import _compute_cross_compare, _compute_auto_partition
from workbench.engine import WorkbenchEngine
from workbench.figure_data_export import figure_context
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket
from workbench.plotting import make_spectra_figure
from workbench.workflow_export import build_workflow_exports


class WorkflowBlockTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = WorkbenchEngine(tmp.name)
        energies = np.arange(32, dtype=float)
        data = np.arange(16).reshape(4, 4, 1) + energies + 1.0
        self.packet = DataPacket(sample_id="synthetic", axes=["y", "x", "E"], data=data,
                                 haadf=np.arange(16.0).reshape(4, 4), masks={"original": np.ones((4, 4), bool)},
                                 coords={"y": AxisCoord(2, -1, "nm"), "x": AxisCoord(3, 4, "nm"), "E": AxisCoord(1, 400, "eV")})
        def compute(pkt, params, ctx):
            return ctx["paired_item"].packet.copy_with()
        def render(pkt, params, ctx):
            fig = make_spectra_figure(pkt.axis_values("E"), {"mean": np.mean(pkt.data, axis=(0, 1))}, slot_id="mean", title="Synthetic")
            return [fig], {}, "ok", ""
        register_block(BlockDefinition("test_source", "Synthetic input", "ingest", "Test only", [], is_root=True,
                                        compute_fn=compute, render_fn=render))
        self.addCleanup(lambda: BLOCK_REGISTRY.pop("test_source", None))
        self.item = self.dataset("sample_A", self.packet)
        self.engine.active_dataset = self.item
        self.root = self.engine._create_node("test_source", None)
        self.engine.execute_dirty()

    @staticmethod
    def dataset(key, packet):
        return SimpleNamespace(group_key=key, modality="EELS", packet=packet,
                               to_summary=lambda: {"group_key": key, "modality": "EELS"})

    def partition(self):
        return self.engine.add_child_block(self.root.node_id, "auto_partition")

    def plain_integral(self, parent, **params):
        # This workflow fixture is high-loss; its reductions don't use a ZLP.
        return self.engine.add_child_block(parent, "eels_spatial_integrate", {"register_members": False, **params})

    def test_named_axis_multiselection_including_energy_and_empty_selection(self):
        p = {**BLOCK_REGISTRY["eels_spatial_integrate"].default_params(), "register_members": False}
        for axes in (["x"], ["y", "x"], ["E"], ["y", "E"], ["x", "y", "E"], []):
            with self.subTest(axes=axes):
                result = _compute_spatial_integrate(self.packet, {**p, "axes": axes}, {})
                expected = np.mean(self.packet.data, axis=tuple(self.packet.axes.index(a) for a in axes)) if axes else self.packet.data
                np.testing.assert_allclose(result.data, expected)
                self.assertEqual(result.axes, [a for a in self.packet.axes if a not in axes])
                figures = _render_spatial_integrate(result, p, {})[0]
                self.assertTrue(figures)
                if result.data.ndim == 1:
                    self.assertEqual(figures[0].title, "积分 (synthetic)")
        with self.assertRaisesRegex(ValueError, "积分轴"):
            _compute_spatial_integrate(self.packet, {**p, "axes": ["q"]}, {})

    def test_zlp_warning_stays_at_origin_on_compute_and_light_refresh(self):
        channels = np.arange(128, dtype=float)
        peaks = np.array([[24., 28.], [30., 26.]])
        data = 1. + 2000. * np.exp(-.5 * ((channels - peaks[..., None]) / 2.8) ** 2)
        data[1, 1] = 1.
        packet = self.packet.copy_with(data=data, haadf=self.packet.haadf[:2, :2],
                                       masks={name: mask[:2, :2] for name, mask in self.packet.masks.items()},
                                       coords={**self.packet.coords, "E": AxisCoord(.2, -9., "eV")})
        self.engine.set_dataset(self.dataset("zlp_warning", packet))
        align = self.engine.add_child_block(self.root.node_id, "zlp_energy_align")
        integral = self.plain_integral(align.node_id, axes=["y"])
        leaf = self.plain_integral(integral.node_id, axes=[])
        warning = self.engine.cached_packets[align.node_id].warnings[-1]
        self.assertIn("1 条谱寻峰失败", warning)

        def check():
            nodes = {n["node_id"]: n for n in self.engine.serialize_state()["nodes"]}
            self.assertEqual(nodes[align.node_id]["status"], "needs_review")
            self.assertIn(warning, nodes[align.node_id]["status_reason"])
            for node in (integral, leaf):
                self.assertEqual(nodes[node.node_id]["status"], "ok", nodes[node.node_id]["status_reason"])
                self.assertEqual(nodes[node.node_id]["status_reason"], "")
                result = self.engine.cached_results[node.node_id]
                self.assertIn(warning, result.packet.warnings)
                self.assertIn(warning, figure_context(self.engine, node.node_id, result)["warnings"])
            np.testing.assert_array_equal(self.engine.cached_packets[align.node_id].meta["zlp_valid"],
                                          [[True, True], [True, False]])
        check()
        self.assertEqual(self.engine.update_node_params(align.node_id, {"zoom_halfwidth": 12.})["mode"], "light_fast")
        self.assertEqual(self.engine.update_node_params(integral.node_id, {"log_y": True})["mode"], "light_fast")
        check()
        self.engine.update_node_params(integral.node_id, {"axes": ["y", "x"]})
        check()

    def test_warning_view_handles_reference_inputs_and_preserves_new_occurrences(self):
        ref = self.engine._create_node("test_source", None)
        compare = self.engine._create_node("cross_branch_compare", self.root.node_id, {"ref_node_ids": [ref.node_id]})
        packets = {self.root.node_id: self.packet.copy_with(warnings=["shared", "parent"]),
                   ref.node_id: self.packet.copy_with(warnings=["shared", "reference"])}
        output = self.packet.copy_with(warnings=["shared", "parent", "reference", "own", "shared"])
        display = self.engine._display_packet(compare, output, packets)
        self.assertEqual(display.warnings, ["own", "shared"])
        self.assertEqual(output.warnings, ["shared", "parent", "reference", "own", "shared"])
        self.assertIs(display.data, output.data)

    def test_legacy_axes_and_cropped_coordinate_companions(self):
        p = {**BLOCK_REGISTRY["eels_spatial_integrate"].default_params(), "register_members": False}
        result = _compute_spatial_integrate(self.packet, {**p, "axes_mode": "dim0_only"}, {})
        np.testing.assert_allclose(result.data, self.packet.data.mean(axis=0))
        result = _compute_spatial_integrate(self.packet, {**p, "axes": ["y"], "subrange_lo_pct": 25, "subrange_hi_pct": 75}, {})
        self.assertEqual(result.axes, ["x", "E"])
        self.assertEqual(result.coords["x"].offset, 7)
        self.assertEqual(self.packet.coords["x"].offset, 4)
        np.testing.assert_allclose(result.haadf, self.packet.haadf[:, 1:3].mean(axis=0))
        self.assertEqual(result.masks["original"].shape, (2,))

    def test_named_axes_use_input_not_output(self):
        integral = self.plain_integral(self.root.node_id, axes=["x", "y"])
        node = next(n for n in self.engine.serialize_state()["nodes"] if n["node_id"] == integral.node_id)
        self.assertEqual(node["title"], "积分")
        self.assertEqual(node["params_schema"][0]["label"], "积分轴")
        self.assertEqual(node["axes"], ["E"])
        self.assertEqual([o["value"] for o in node["params_schema"][0]["options"]], ["y", "x", "E"])
        self.assertEqual(node["params_values"]["axes"], ["x", "y"])

    def test_integral_registration_defaults_on_for_new_nodes_only(self):
        self.item.eels_path = None  # In-memory source; no upload barrier.
        self.engine.manual_execution = True
        integral = self.engine.add_child_block(self.root.node_id, "eels_spatial_integrate", {"axes": ["x"]})

        def schema():
            node = next(n for n in self.engine.serialize_state()["nodes"] if n["node_id"] == integral.node_id)
            return node["params_values"], {p["name"]: p for p in node["params_schema"]}

        values, specs = schema()
        self.assertIs(values["register_members"], True)
        self.assertEqual(specs["register_members"]["kind"], "checkbox")
        self.assertEqual(specs["register_members"]["label"], "先对齐 EELS，再积分")
        self.assertEqual(specs["zlp_method"]["kind"], "select")
        self.assertEqual(values["zlp_method"], "voigt_mle")
        self.assertEqual([o["value"] for o in specs["zlp_method"]["options"]], ["voigt_mle", "cross_correlation"])
        self.assertNotIn(integral.node_id, self.engine.cached_results)
        self.engine.load_recipe_dict(self.engine.export_recipe_dict())
        self.assertIs(schema()[0]["register_members"], True)

        self.engine.update_node_params(integral.node_id, {"register_members": False})
        recipe = self.engine.export_recipe_dict()
        self.engine.load_recipe_dict(recipe)
        self.assertIs(schema()[0]["register_members"], False)
        self.assertEqual(schema()[1]["zlp_method"]["kind"], "hidden")

        raw = next(n for n in recipe["nodes"] if n["node_id"] == integral.node_id)
        del raw["params"]["register_members"]
        self.engine.load_recipe_dict(recipe)
        self.assertIs(schema()[0]["register_members"], False)
        self.assertNotIn("register_members", raw["params"])
        for bid in ("spatial_pooling", "auto_partition"):
            self.assertIs(BLOCK_REGISTRY[bid].default_params()["register_members"], False)

    def test_new_integral_uses_default_registration_on_low_loss_spectra(self):
        e = np.arange(65)
        peaks = np.array([[27., 30.], [32., 35.]])
        data = 1. + 2000. * np.exp(-.5 * ((e - peaks[..., None]) / 2.) ** 2)
        pkt = DataPacket("low_loss", axes=["y", "x", "E"], data=data, coords={"E": AxisCoord(.02, -.60, "eV")})
        self.engine.set_dataset(self.dataset("low_loss", pkt))
        aligned = self.engine.add_child_block(self.root.node_id, "eels_spatial_integrate")
        plain = self.plain_integral(self.root.node_id)
        result = self.engine.cached_results[aligned.node_id]
        self.assertIn("空间组内：Pseudo-Voigt", result.metrics["积分前对齐"])
        self.assertGreater(np.nanmax(result.packet.data), 1.2 * np.nanmax(self.engine.cached_packets[plain.node_id].data))

    def test_z_alias_and_four_dimensional_named_axes_retain_semantics(self):
        qpacket = self.packet.copy_with(axes=["z", "q", "E"], coords={"z": AxisCoord(2, -1, "nm"), "q": AxisCoord(.1, -.2, "1/Å"), "E": self.packet.coords["E"]})
        self.engine.set_dataset(self.dataset("q_sample", qpacket))
        integral = self.plain_integral(self.root.node_id)
        node = next(n for n in self.engine.serialize_state()["nodes"] if n["node_id"] == integral.node_id)
        self.assertEqual(node["params_schema"][0]["options"], [
            {"value": "z", "label": "x"}, {"value": "q", "label": "q"}, {"value": "E", "label": "E"}])
        data = np.arange(2 * 3 * 4 * 16, dtype=float).reshape(2, 3, 4, 16)
        packet = DataPacket(sample_id="4d", axes=["y", "x", "q", "E"], data=data)
        result = _compute_spatial_integrate(packet, {"axes": ["x", "q"]}, {})
        self.assertEqual(result.axes, ["y", "E"])
        np.testing.assert_allclose(result.data, data.mean(axis=(1, 2)))
        packet.data = np.moveaxis(data, -1, 0)
        packet.axes = ["E", "y", "x", "q"]
        result = _compute_spatial_integrate(packet, {"axes": ["x", "q"]}, {})
        np.testing.assert_allclose(result.data, data.mean(axis=(1, 2)).T)

    def test_comparison_preserves_nan_gaps_and_rejects_unit_mismatch(self):
        main = DataPacket(sample_id="main", axes=["E"], data=np.ones(7), coords={"E": AxisCoord(.5, 0, "eV")})
        ref = DataPacket(sample_id="ref", axes=["E"], data=np.array([3., np.nan, 1., 0.]), coords={"E": AxisCoord(-1, 3, "eV")})
        compared = _compute_cross_compare(main, {"ref_node_ids": ["ref"]}, {"node_packets": {"ref": ref}})
        curve = list(compared.series.values())[-1]
        self.assertTrue(np.isnan(curve[3:6]).all())
        self.assertEqual(curve[2], 1.)
        ref.coords["E"].unit = "meV"
        with self.assertRaisesRegex(ValueError, "单位不同"):
            _compute_cross_compare(main, {"ref_node_ids": ["ref"]}, {"node_packets": {"ref": ref}})

    def test_partition_fallback_discloses_actual_method_to_area_outputs(self):
        packet = self.packet.copy_with(haadf=np.ones((2, 2)))
        part = _compute_auto_partition(packet, {"method": "haadf_quantile", "n_regions": 3}, {})
        self.assertEqual(part.meta["partition_method"], "spectral_kmeans")
        self.assertIn("谱形聚类", part.warnings[-1])
        area = BLOCK_REGISTRY["partition_area"].compute_fn(part, {"area_index": 1}, {})
        self.assertTrue(any("谱形聚类" in warning for warning in area.warnings))
        self.assertIsNone(area.haadf)

    def test_play_snapshot_does_not_follow_subsequent_ui_edits(self):
        sink = self.engine.add_child_block(self.root.node_id, "export_sink")
        frozen = self.engine.snapshot()
        self.engine.update_node_params(sink.node_id, {"report_name": "changed"})
        self.assertEqual(frozen.nodes[sink.node_id].params["report_name"], "EELS")
        self.assertIs(frozen.cached_packets[self.root.node_id], self.engine.cached_packets[self.root.node_id])

    def test_areas_trim_empty_lines_preserve_masking_and_are_independent(self):
        part = self.partition()
        areas = [node for node in self.engine.nodes.values() if node.block_id == "partition_area"]
        self.assertEqual(len(areas), 3)
        total = np.zeros((4, 4), int)
        source_data = self.packet.data.copy()
        for area in areas:
            packet = self.engine.cached_packets[area.node_id]
            mask = packet.meta["area_mask"]
            kept = packet.meta.get("nan_line_indices", {})
            grid = np.ix_(*(kept.get(a, np.arange(self.packet.data.shape[i])) for i, a in enumerate(("y", "x"))))
            total[grid] += mask
            self.assertEqual(packet.axes, self.packet.axes)
            np.testing.assert_array_equal(packet.data[mask], self.packet.data[grid][mask])
            self.assertTrue((~np.isnan(packet.data)).any(axis=(1, 2)).all())
            self.assertTrue((~np.isnan(packet.data)).any(axis=(0, 2)).all())
            self.assertTrue(np.all(np.isnan(packet.data[~mask])))
            self.assertTrue(np.all(np.isnan(packet.haadf[~mask])))
        np.testing.assert_array_equal(total, 1)
        other = self.engine.cached_packets[areas[1].node_id]
        child = self.plain_integral(areas[0].node_id)
        self.engine.update_node_params(child.node_id, {"axes": ["y"]})
        self.assertIs(other, self.engine.cached_packets[areas[1].node_id])
        np.testing.assert_array_equal(self.packet.data, source_data)
        self.assertEqual(self.engine.nodes[areas[0].node_id].parent_id, part.node_id)

    def test_fewer_regions_pause_old_ports_without_destroying_work_then_restore(self):
        part = self.partition()
        last = f"{part.node_id}_area_3"
        child = self.plain_integral(last, axes=["y", "x"])
        self.engine.update_node_params(part.node_id, {"n_regions": 2})
        self.assertIn(child.node_id, self.engine.nodes)
        self.assertTrue(self.engine.cached_packets[last].meta["unavailable"])
        self.assertEqual(self.engine.cached_results[child.node_id].status, "needs_review")
        self.assertEqual(self.engine.cached_results[child.node_id].figures, [])
        self.engine.update_node_params(part.node_id, {"n_regions": 3})
        self.assertFalse(self.engine.cached_packets[last].meta["unavailable"])
        self.assertTrue(self.engine.cached_results[child.node_id].figures)

    def test_multihead_comparison_dependency_order_cycle_rejection_and_recipe_roundtrip(self):
        part = self.partition()
        ids = [f"{part.node_id}_area_{i}" for i in range(1, 4)]
        compare = self.engine.add_child_block(ids[0], "cross_branch_compare", {"ref_node_ids": ids[1:]})
        self.assertEqual(len(self.engine.cached_packets[compare.node_id].series), 3)
        order = self.engine._topological_order()
        self.assertTrue(all(order.index(nid) < order.index(compare.node_id) for nid in ids))
        result = self.engine.update_node_params(part.node_id, {"n_regions": 4})
        self.assertIn(compare.node_id, result["recomputed_nodes"])
        with self.assertRaisesRegex(ValueError, "循环"):
            self.engine.update_node_params(compare.node_id, {"ref_node_ids": [compare.node_id]})
        self.assertEqual(self.engine.nodes[compare.node_id].params["ref_node_ids"], ids[1:])
        recipe = self.engine.export_recipe_dict()
        self.engine.load_recipe_dict(recipe)
        self.assertEqual(self.engine.export_recipe_dict(), recipe)
        legacy = self.engine.export_recipe_dict()
        comp = next(n for n in legacy["nodes"] if n["node_id"] == compare.node_id)
        comp["params"].pop("ref_node_ids")
        comp["params"]["ref_node_id"] = ids[1]
        self.engine.load_recipe_dict(legacy)
        self.assertEqual(self.engine.nodes[compare.node_id].params["ref_node_ids"], [ids[1]])

    def test_extra_area_deletion_is_explicit_and_recreated_only_when_region_count_restored(self):
        part = self.partition()
        extra = f"{part.node_id}_area_3"
        valid = f"{part.node_id}_area_1"
        child = self.plain_integral(extra)
        self.engine.delete_subtree(valid)
        self.assertEqual(part.params["n_regions"], 3)
        self.assertNotIn(valid, self.engine.nodes)
        self.engine.update_node_params(part.node_id, {"n_regions": 2})
        ui = next(n for n in self.engine.serialize_state()["nodes"] if n["node_id"] == extra)
        self.assertTrue(ui["can_delete"])
        self.assertEqual(ui["delete_count"], 2)
        self.engine.delete_subtree(extra)
        self.assertNotIn(extra, self.engine.nodes)
        self.assertNotIn(child.node_id, self.engine.nodes)
        self.engine.update_node_params(part.node_id, {"n_regions": 2, "method": "spectral_kmeans"})
        self.assertNotIn(extra, self.engine.nodes)
        self.engine.update_node_params(part.node_id, {"n_regions": 3})
        self.assertIn(extra, self.engine.nodes)
        self.assertNotIn(valid, self.engine.nodes)  # explicit active-port suppression survives recompute
        self.assertNotIn(child.node_id, self.engine.nodes)

    def test_insert_parent_edge_preserves_sibling_identity_settings_and_cached_output(self):
        part = self.partition()
        sibling = self.plain_integral(self.root.node_id)
        old_sibling = self.engine.cached_packets[sibling.node_id]
        old_params = dict(self.engine.nodes[part.node_id].params)
        inserted = self.engine.insert_on_edge(self.root.node_id, part.node_id, "eels_spatial_integrate", {"axes": []})
        self.assertEqual(self.engine.nodes[part.node_id].parent_id, inserted.node_id)
        self.assertEqual(self.engine.nodes[sibling.node_id].parent_id, self.root.node_id)
        self.assertEqual(self.engine.nodes[part.node_id].params, old_params)
        self.assertIs(self.engine.cached_packets[sibling.node_id], old_sibling)
        order = self.engine._topological_order()
        self.assertLess(order.index(inserted.node_id), order.index(part.node_id))
        recipe = self.engine.export_recipe_dict()
        self.engine.load_recipe_dict(recipe)
        self.assertEqual(self.engine.export_recipe_dict(), recipe)

    def test_reference_edge_insert_replaces_only_one_comparison_head(self):
        part = self.partition()
        ids = [f"{part.node_id}_area_{i}" for i in range(1, 4)]
        compare = self.engine.add_child_block(ids[0], "cross_branch_compare", {"ref_node_ids": ids[1:]})
        inserted = self.engine.insert_on_edge(ids[1], compare.node_id, "eels_spatial_integrate",
                                              {"register_members": False}, edge_kind="reference")
        self.assertEqual(self.engine.nodes[compare.node_id].parent_id, ids[0])
        self.assertEqual(self.engine.nodes[compare.node_id].params["ref_node_ids"], [inserted.node_id, ids[2]])
        self.assertEqual(len(self.engine.cached_packets[compare.node_id].series), 3)

    def test_insert_failure_rolls_back_graph_cache_and_figure_selections(self):
        part = self.partition()
        recipe = self.engine.export_recipe_dict()
        cache = dict(self.engine.cached_packets)
        for parent, child, block, kind in [
            (self.root.node_id, part.node_id, "eels_spatial_integrate", "parent"),  # output [E] incompatible with partition
            (self.root.node_id, part.node_id, "export_sink", "parent"),
            (part.node_id, f"{part.node_id}_area_1", "eels_spatial_integrate", "parent"),
            (self.root.node_id, part.node_id, "eels_spatial_integrate", "reference"),
        ]:
            with self.subTest(block=block, child=child, kind=kind):
                with self.assertRaises(ValueError):
                    self.engine.insert_on_edge(parent, child, block, edge_kind=kind)
                self.assertEqual(self.engine.export_recipe_dict(), recipe)
                self.assertEqual(set(self.engine.cached_packets), set(cache))
                for nid, packet in cache.items():
                    self.assertIs(self.engine.cached_packets[nid], packet)

    def test_legacy_haadf_figure_checks_migrate_in_memory_without_rewriting_files(self):
        align = self.engine.add_child_block(self.root.node_id, "haadf_row_align")
        sink = self.engine.add_child_block(align.node_id, "export_sink")
        recipe = self.engine.export_recipe_dict()
        for node in recipe["nodes"]:
            if node["node_id"] == align.node_id:
                node["checked_figures"] = {"haadf_align_comparison": 4}
            if node["node_id"] == sink.node_id:
                node["params"]["figure_keys"] = [f"{align.node_id}::haadf_align_comparison"]
        self.engine.load_recipe_dict(recipe)
        self.assertEqual(self.engine.nodes[align.node_id].checked_figures, {"aligned_haadf_clean": 4, "haadf_shift_trace": 4})
        self.assertEqual(self.engine.nodes[sink.node_id].params["figure_keys"],
                         [f"{align.node_id}::aligned_haadf_clean", f"{align.node_id}::haadf_shift_trace"])
        self.assertFalse(list(self.engine.recipes_dir.iterdir()))

    def test_failed_add_is_atomic_and_terminal_rejects_children(self):
        before = self.engine.export_recipe_dict()
        with self.assertRaises(ValueError):
            self.engine.add_child_block(self.root.node_id, "eels_spatial_integrate", {"axes": ["nonexistent"]})
        self.assertEqual(self.engine.export_recipe_dict(), before)
        sink = self.engine.add_child_block(self.root.node_id, "export_sink")
        with self.assertRaisesRegex(ValueError, "终结"):
            self.engine.add_child_block(sink.node_id, "eels_spatial_integrate")
        self.assertFalse(list(self.engine.workspace_dir.glob("*.zip")))

    def test_endpoint_connects_only_terminal_frontier_and_light_edits_keep_the_count(self):
        original = self.engine.cached_packets[self.root.node_id]
        terminal = self.engine.add_endpoint({"report_name": "Unified", "formats": ["png"]})
        child = self.plain_integral(self.root.node_id)
        self.assertIs(self.engine.cached_packets[self.root.node_id], original)
        self.assertEqual(set(self.engine._dependencies(terminal)), {child.node_id})
        second = self.engine.add_endpoint()
        self.assertNotIn(second.node_id, self.engine._dependencies(terminal))
        self.engine.update_node_params(terminal.node_id, {"report_name": "Edited"})
        self.assertEqual(self.engine.cached_results[terminal.node_id].metrics["接收块数"], 1)
        ui = next(n for n in self.engine.serialize_state()["nodes"] if n["node_id"] == terminal.node_id)
        self.assertTrue(ui["is_endpoint"])
        self.assertEqual(ui["title"], "终点")
        self.assertEqual(set(ui["input_ids"]), {child.node_id})
        with self.assertRaises(ValueError):
            self.engine.insert_on_edge(child.node_id, terminal.node_id, "eels_spatial_integrate")
        with self.assertRaises(ValueError):
            self.engine.update_node_params(child.node_id, {"ref_node_ids": [terminal.node_id]})

    def test_legacy_sink_settings_survive_producer_deletion_and_reanchor_without_dropping_selections(self):
        child = self.plain_integral(self.root.node_id)
        stale = f"{child.node_id}::integrated_eels_1d"
        selections = [stale, f"{self.root.node_id}::mean"]
        terminal = self.engine.add_child_block(child.node_id, "export_sink", {
            "report_name": "Keep", "formats": ["png"], "figure_keys": selections})
        self.engine.delete_subtree(child.node_id)
        self.assertIn(terminal.node_id, self.engine.nodes)
        self.assertEqual(terminal.parent_id, self.root.node_id)
        self.assertEqual(terminal.params["figure_keys"], selections)
        recipe = self.engine.export_recipe_dict()
        self.engine.load_recipe_dict(recipe)
        self.assertEqual(self.engine.export_recipe_dict(), recipe)
        blob = build_workflow_exports(self.engine, [self.item])
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            manifest = json.loads(zf.read("outputs.json"))
            self.assertIn(stale, " ".join(manifest[0]["samples"][0]["warnings"]))
            self.assertEqual(len([name for name in zf.namelist() if name.endswith(".png")]), 1)

    def test_paused_areas_do_not_pause_global_endpoint_and_new_ports_precede_it(self):
        part = self.partition()
        terminal = self.engine.add_endpoint()
        self.engine.update_node_params(part.node_id, {"n_regions": 5})
        area5 = f"{part.node_id}_area_5"
        order = self.engine._topological_order()
        self.assertLess(order.index(area5), order.index(terminal.node_id))
        self.assertIn(area5, self.engine._dependencies(terminal))
        self.assertEqual(self.engine.cached_results[terminal.node_id].metrics["接收块数"], 5)
        self.engine.update_node_params(part.node_id, {"n_regions": 3})
        self.assertTrue(self.engine.cached_packets[area5].meta["unavailable"])
        self.assertFalse(self.engine.cached_packets[terminal.node_id].meta.get("unavailable", False))
        self.engine.delete_subtree(area5)
        self.assertIn(terminal.node_id, self.engine.nodes)
        self.assertNotIn(area5, self.engine._dependencies(terminal))

    def test_independent_image_data_ppt_checks_global_formats_and_recipe_roundtrip(self):
        integral = self.plain_integral(self.root.node_id)
        for node in self.engine.nodes.values():
            node.checked_figures.clear()
        terminal = self.engine.add_endpoint()
        self.assertEqual(terminal.params["selection_mode"], "per_figure")
        self.engine.toggle_figure_check(self.root.node_id, "mean", True, target="image")
        self.engine.toggle_figure_check(integral.node_id, "integrated_eels_1d", True, target="data")
        self.engine.toggle_figure_check(self.root.node_id, "mean", True, 3, target="ppt")
        packet = self.engine.cached_packets[integral.node_id]
        recipe = self.engine.export_recipe_dict()
        self.engine.load_recipe_dict(recipe)
        self.assertEqual(self.engine.export_recipe_dict(), recipe)
        for image_format, data_format in (("png", "npy"), ("svg", "mat")):
            cached = self.engine.cached_packets[integral.node_id]
            self.engine.update_export_settings({"image_format": image_format, "data_format": data_format})
            self.assertIs(self.engine.cached_packets[integral.node_id], cached)
            with zipfile.ZipFile(io.BytesIO(build_workflow_exports(self.engine, [self.item]))) as archive:
                files = archive.namelist()
                self.assertEqual(len([f for f in files if f.endswith("." + image_format)]), 1)
                self.assertTrue(any(f.endswith("_mean." + image_format) for f in files))
                self.assertFalse(any(f.endswith("_mean." + data_format) for f in files))
                self.assertTrue(any(f.endswith("_integrated_eels_1d." + data_format) for f in files))
                manifest = json.loads(archive.read("outputs.json"))[0]
                self.assertEqual(set(manifest["figure_formats"][f"{self.root.node_id}::mean"]), {image_format, "pptx"})
                self.assertEqual(manifest["figure_formats"][f"{integral.node_id}::integrated_eels_1d"], [data_format])
                ppt = next(f for f in files if f.endswith(".pptx"))
                self.assertEqual(len(Presentation(io.BytesIO(archive.read(ppt))).slides), 1)
        self.assertEqual(self.engine.cached_packets[integral.node_id].data.shape, packet.data.shape)
        self.engine.toggle_figure_check(self.root.node_id, "mean", False, target="ppt")
        self.engine.toggle_figure_check(self.root.node_id, "mean", False, target="image")
        with zipfile.ZipFile(io.BytesIO(build_workflow_exports(self.engine, [self.item]))) as archive:
            self.assertFalse(any(f.endswith((".png", ".svg", ".pptx")) for f in archive.namelist()))
            self.assertTrue(any(f.endswith(".mat") for f in archive.namelist()))
        self.engine.toggle_figure_check(integral.node_id, "integrated_eels_1d", False, target="data")
        with self.assertRaisesRegex(ValueError, "至少需要一项输出"):
            build_workflow_exports(self.engine, [self.item])

    def test_global_export_settings_and_checks_are_validated_frozen_and_transactional(self):
        self.engine.toggle_figure_check(self.root.node_id, "mean", True, target="data")
        frozen = self.engine.snapshot()
        self.engine.toggle_figure_check(self.root.node_id, "mean", False, target="data")
        self.engine.update_export_settings({"data_format": "txt"})
        self.assertEqual(frozen.export_settings["data_format"], "npy")
        self.assertEqual(frozen.nodes[self.root.node_id].checked_exports["mean"], ["data"])
        before = self.engine.export_recipe_dict()
        with self.assertRaises(ValueError):
            self.engine.update_export_settings({"image_format": "pdf", "data_format": "mat"})
        self.assertEqual(self.engine.export_recipe_dict(), before)
        invalid = self.engine.export_recipe_dict()
        invalid["export_settings"] = {"data_format": "mat"}
        invalid["nodes"][0]["checked_exports"] = {"mean": ["unsupported"]}
        with self.assertRaises(ValueError):
            self.engine.load_recipe_dict(invalid)
        self.assertEqual(self.engine.export_recipe_dict(), before)

    def test_play_numeric_formats_share_one_sidecar_and_keep_independent_sample_sources(self):
        key = f"{self.root.node_id}::mean"
        terminal = self.engine.add_endpoint({"formats": ["mat", "txt", "npy"], "figure_keys": [key], "scope": "batch"})
        item2 = self.dataset("sample_B", self.packet.copy_with(sample_id="synthetic_B", data=self.packet.data + .12345678901234567))
        before = self.engine.export_recipe_dict()
        with zipfile.ZipFile(io.BytesIO(build_workflow_exports(self.engine, [self.item, item2]))) as archive:
            files = archive.namelist()
            self.assertEqual(len([f for f in files if f.endswith(".mat")]), 2)
            self.assertEqual(len([f for f in files if f.endswith(".txt")]), 2)
            self.assertFalse(any(f.endswith((".png", ".svg", ".pptx")) for f in files))
            sidecars = [f for f in files if f.endswith(".json") and f not in ("outputs.json", "pipeline.workflow.json")]
            self.assertEqual(len(sidecars), 2)
            for path in sidecars:
                metadata = json.loads(archive.read(path))
                context = metadata["context"]
                expected_item = self.item if context["sample_id"] == "synthetic" else item2
                self.assertEqual(context["root_datasets"][self.root.node_id]["group_key"], expected_item.group_key)
                self.assertEqual(context["node_id"], self.root.node_id)
                self.assertEqual(context["workflow"], before)
                primary = metadata["arrays"]["curve_1"]["npy_file"]
                array = np.load(io.BytesIO(archive.read(path.rsplit("/", 1)[0] + "/" + primary)), allow_pickle=False)
                np.testing.assert_array_equal(array, np.mean(expected_item.packet.data, axis=(0, 1)))
            self.assertIn(terminal.node_id, self.engine.nodes)
        self.assertEqual(self.engine.export_recipe_dict(), before)

    def test_play_multiple_ppts_images_and_batch_have_independent_selections(self):
        integral = self.plain_integral(self.root.node_id)
        key1 = f"{self.root.node_id}::mean"
        key2 = f"{integral.node_id}::integrated_eels_1d"
        first = self.engine.add_child_block(self.root.node_id, "export_sink", {
            "report_name": "../same", "formats": ["pptx", "png"], "figure_keys": [key1]})
        second = self.engine.add_child_block(integral.node_id, "export_sink", {
            "report_name": "../same", "formats": ["pptx", "svg", "html"], "figure_keys": [key2], "scope": "batch"})
        item2 = self.dataset("sample_B", self.packet.copy_with(sample_id="synthetic_B"))
        payload = build_workflow_exports(self.engine, [self.item, item2])
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            files = archive.namelist()
            self.assertFalse(any(".." in name for name in files))
            decks = [name for name in files if name.endswith(".pptx")]
            self.assertEqual(len(decks), 2)
            a = next(name for name in decks if first.node_id in name)
            b = next(name for name in decks if second.node_id in name)
            self.assertEqual(len(Presentation(io.BytesIO(archive.read(a))).slides), 1)
            self.assertEqual(len(Presentation(io.BytesIO(archive.read(b))).slides), 2)
            self.assertEqual(len([n for n in files if n.endswith(".png")]), 1)
            self.assertEqual(len([n for n in files if n.endswith(".svg")]), 2)
            self.assertIn("outputs.json", files)
        self.assertFalse(list(self.engine.workspace_dir.glob("*.zip")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
