"""Synthetic source-parity, named-axis, support and workflow tests for ZLP ports.

The frozen profile is extracted from the reviewed source, not imported from a
project backend. These tests do not read raw data or establish physical validity.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tests.fixtures.toolbox_background_legacy import profile as legacy_profile
from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition, register_block
from workbench.blocks import load_builtin_blocks
from workbench.blocks.partition_blocks import _compute_cross_compare
from workbench.engine import WorkbenchEngine
from workbench.kernels import toolbox_background
from workbench.kernels.npy_io import AxisCoord
from workbench.kernels.toolbox_background import PARAMETERS, fit_profile, default_settings
from workbench.packet import DataPacket
from workbench.zlp_toolbox import compute_background, params_for, render_background

METHOD_IDS = {"toolbox-pearson": "zlp_toolbox_pearson", "exppoly2": "zlp_exppoly2", "exppoly3": "zlp_exppoly3",
              "exppoly4": "zlp_exppoly4", "power": "zlp_power", "exp2": "zlp_exp2"}
PRIMARY = [[-80., -30.], [60., 145.]]
ALTERNATE = [[-75., -35.], [65., 140.]]


def synthetic(method):
    e = np.arange(-100., 161.) if method != "power" else np.arange(1., 262.)
    x = e / 100.
    if method == "toolbox-pearson":
        bg = 1000 * np.exp(-1.8 * np.log1p(np.expm1(np.log(2) / 1.8) * (2 * (e - .2) / 12) ** 2))
    elif method.startswith("exppoly"):
        coefficients = [5., -.3, -.12, .004, -.002][:int(method[-1]) + 1]
        bg = np.exp(np.polynomial.polynomial.polyval(x, coefficients))
    elif method == "power":
        bg = 400 * np.exp(-1.3 * np.log(x))
    else:
        bg = 800 * np.exp(-.8 * x) + 200 * np.exp(-.05 * x)
    windows = PRIMARY if method != "power" else [[5., 35.], [150., 235.]]
    alternate = ALTERNATE if method != "power" else [[8., 32.], [160., 230.]]
    y = bg.copy()
    signal = (e > 10) & (e < 25) if method != "power" else (e > 75) & (e < 90)
    y[signal] += .1 * bg.max()
    y[np.argmin(abs(e - (40 if method != "power" else 105)))] -= .01 * bg.max()
    return e, y, bg, windows, alternate


def packet_for(method="exppoly2", units="meV"):
    e, y, _, primary, _ = synthetic(method)
    factor = .001 if units == "eV" else 1.
    packet = DataPacket(sample_id="synthetic_zlp", axes=["E"], data=y.copy(), coords={"E": AxisCoord(factor, e[0] * factor, units)})
    params = {p.name: p.default for p in params_for(method)}
    params.update(primary_windows=json.dumps(primary))
    return packet, params


class ToolboxKernelTests(unittest.TestCase):
    def test_all_six_defaults_match_frozen_source_background_parameters_masks_and_scores(self):
        for method in METHOD_IDS:
            with self.subTest(method=method):
                e, y, _, windows, _ = synthetic(method)
                y[3] = np.nan
                expected = legacy_profile(e, y, windows, method)
                actual = fit_profile(e, y, windows, method)
                self.assertIsNotNone(expected)
                self.assertTrue(actual["success"], actual["reason"])
                for key in ("background", "parameters", "mse", "r2"):
                    np.testing.assert_allclose(actual[key], expected[key], rtol=2e-9, atol=1e-10)
                self.assertEqual(actual["boundary"], expected["boundary"])
                self.assertEqual(actual["fit_channels"], expected["fit_channels"])
                self.assertTrue(np.isnan(actual["background"][e < min(w[0] for w in windows)]).all())
                np.testing.assert_array_equal(np.isnan(actual["background"]), np.isnan(expected["background"]))

    def test_failure_nan_and_nonpositive_sidebands_match_source_without_flooring(self):
        for method in METHOD_IDS:
            e, y, _, windows, _ = synthetic(method)
            for bad in (np.zeros_like(y), np.full_like(y, np.nan)):
                self.assertIsNone(legacy_profile(e, bad, windows, method))
                self.assertFalse(fit_profile(e, bad, windows, method)["success"])
            if method.startswith("exppoly") or method == "power":
                y[(e > windows[0][0]) & (e < windows[0][0] + 4)] = -1
                actual = fit_profile(e, y, windows, method)
                expected = legacy_profile(e, y, windows, method)
                np.testing.assert_allclose(actual["background"], expected["background"], rtol=2e-9)
                self.assertFalse(actual["fit_mask"][y <= 0].any())

    def test_analytic_exp_polynomials_and_power_recover_known_background(self):
        for method in ("exppoly2", "exppoly3", "exppoly4", "power"):
            e, y, truth, windows, _ = synthetic(method)
            result = fit_profile(e, y, windows, method)
            valid = np.isfinite(result["background"])
            np.testing.assert_allclose(result["background"][valid], truth[valid], rtol=2e-9)
            self.assertLess(np.nanmin(y - result["background"]), 0)

    def test_strict_fit_edges_but_closed_prediction_envelope_and_power_positive_domain(self):
        e, y, _, windows, _ = synthetic("exppoly2")
        result = fit_profile(e, y, windows, "exppoly2")
        for endpoint in np.asarray(windows).ravel():
            self.assertFalse(result["fit_mask"][e == endpoint].any())
        self.assertTrue(np.isfinite(result["background"][e == windows[0][0]]).all())
        e = np.arange(-50., 200.)
        y = np.full_like(e, 50.)
        power = fit_profile(e, y, [[10, 30], [120, 180]], "power")
        self.assertTrue(power["success"])
        self.assertTrue(np.isnan(power["background"][e <= 0]).all())

    def test_nonconvergence_and_parameter_bounds_are_reported_not_silently_replaced(self):
        e, y, _, windows, _ = synthetic("toolbox-pearson")
        failed = fit_profile(e, y, windows, "toolbox-pearson", {"max_nfev": 1})
        self.assertFalse(failed["success"])
        self.assertEqual(failed["reason"], "solver did not converge")
        bounded = fit_profile(e, y, windows, "toolbox-pearson", {"boundary_fraction": .5})
        self.assertTrue(bounded["boundary"])
        for change in ({"max_nfev": 0}, {"max_nfev": 1.5}, {"energy_scale_mev": 0},
                       {"lower_bounds": [0, 0, 0, -1]}, {"initial_guess": [99, 10, 1.5, 0]}):
            with self.assertRaises(ValueError):
                fit_profile(e, y, windows, "toolbox-pearson", change)


class ToolboxPacketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def test_every_method_is_a_registered_single_file_block_with_explicit_advanced_controls(self):
        for method, bid in METHOD_IDS.items():
            block = BLOCK_REGISTRY[bid]
            self.assertEqual(block.category, "zlp")
            self.assertEqual(block.default_params()["primary_windows"], "")
            self.assertNotIn("alternate_windows", block.default_params())
            self.assertNotIn("show_sensitivity", block.default_params())
            names = {p.name for p in block.params}
            self.assertTrue({"energy_scale_mev", "min_window_channels", "extra_fit_channels"} <= names)
            self.assertTrue(any(p.advanced for p in block.params))
            tree = ast.parse((Path(__file__).parents[1] / "workbench/scratch_blocks" / f"{bid}.py").read_text())
            self.assertTrue(any(isinstance(n, ast.Name) and n.id == "BLOCK_SPEC" for n in ast.walk(tree)))
            pkt, params = packet_for(method)
            output = block.compute_fn(pkt, params, {})
            self.assertTrue(np.isfinite(output.data).any())
            self.assertFalse(output.meta["toolbox_zlp"]["physical_acceptance"])

    def test_composer_names_all_six_without_supplying_experimental_windows(self):
        from workbench.pi_bridge import compose_workflow_for_goal
        for request, bid in [("Toolbox Pearson", "zlp_toolbox_pearson"), ("ExpPoly 2", "zlp_exppoly2"),
                             ("exppoly3", "zlp_exppoly3"), ("exppoly4", "zlp_exppoly4"),
                             ("ZLP Power", "zlp_power"), ("双指数", "zlp_exp2")]:
            recipe = compose_workflow_for_goal(request)
            self.assertEqual(recipe["nodes"][-1]["block_id"], bid)
            self.assertEqual(recipe["nodes"][-1]["params"], {})

    def test_named_energy_axes_1d_through_4d_companions_masks_and_input_are_preserved(self):
        base, params = packet_for()
        for axes, shape in [(["E"], ()), (["E", "q"], (2,)), (["y", "E", "q"], (2, 3)),
                            (["y", "x", "E", "q"], (2, 2, 3))]:
            with self.subTest(axes=axes):
                cube = np.broadcast_to(base.data, shape + base.data.shape).copy()
                scales = np.arange(np.prod(shape) if shape else 1).reshape(shape or ()) + 1
                cube *= np.asarray(scales)[..., None]
                cube[..., 100] = np.nan
                if shape:
                    cube.reshape(-1, cube.shape[-1])[-1] = np.nan
                data = np.moveaxis(cube, -1, axes.index("E"))
                original = data.copy()
                pkt = base.copy_with(axes=axes, data=data, haadf=np.arange(4.).reshape(2, 2), masks={"roi": np.ones((2, 2), bool)})
                out = compute_background(pkt, params, {}, method="exppoly2")
                self.assertEqual(out.axes, axes)
                self.assertEqual(out.data.shape, data.shape)
                np.testing.assert_array_equal(data, original)
                self.assertIs(out.haadf, pkt.haadf)
                np.testing.assert_array_equal(out.masks["roi"], pkt.masks["roi"])
                self.assertTrue(np.isnan(out.data[~np.isfinite(data)]).all())
                np.testing.assert_allclose(out.data, data - out.background, equal_nan=True)
                main = out.meta["toolbox_zlp"]["main"]
                self.assertEqual(main["primary"]["parameters"].shape, shape + (3,))
                self.assertNotIn("alternate", main)
                self.assertEqual(main["primary"]["fit_mask"].shape, data.shape)
                self.assertEqual(int(main["attempted"].sum()), int(np.isfinite(cube).any(axis=-1).sum()))
                self.assertNotIn("window_delta", main)

    def test_retired_windows_are_ignored_without_extra_fits_or_diagnostics(self):
        pkt, params = packet_for()
        pkt = pkt.copy_with(axes=['E', 'q'], data=np.stack([pkt.data, -pkt.data], axis=-1))
        baseline = compute_background(pkt, params, {}, method='exppoly2')
        for alternate in ('', params['primary_windows'], json.dumps(ALTERNATE), 'not a window'):
            with self.subTest(alternate=alternate), patch.object(toolbox_background, '_fit_prepared', wraps=toolbox_background._fit_prepared) as fit:
                out = compute_background(pkt, {**params, 'alternate_windows': alternate, 'show_sensitivity': True}, {}, method='exppoly2')
                self.assertEqual(fit.call_count, 2)
                info = out.meta['toolbox_zlp']
                for key in ('independent_alternate', 'alternate_windows_mev'):
                    self.assertNotIn(key, info)
                for key in ('alternate', 'window_delta'):
                    self.assertNotIn(key, info['main'])
                self.assertNotIn('alternate', out.meta['window_editor'])
                np.testing.assert_array_equal(info['main']['primary']['success'], [True, False])
                np.testing.assert_allclose(out.data, baseline.data, equal_nan=True)
                self.assertEqual(out.warnings, baseline.warnings)

    def test_ev_and_mev_and_reversed_energy_coordinates_give_equivalent_results(self):
        pkt, params = packet_for()
        mev = compute_background(pkt, params, {}, method="exppoly2")
        evpkt, _ = packet_for(units="eV")
        ev = compute_background(evpkt, params, {}, method="exppoly2")
        np.testing.assert_allclose(ev.data, mev.data, atol=1e-10)
        rev = pkt.copy_with(data=pkt.data[::-1], coords={"E": AxisCoord(-1, pkt.axis_values("E")[-1], "meV")})
        result = compute_background(rev, params, {}, method="exppoly2")
        np.testing.assert_allclose(result.data[::-1], mev.data, atol=1e-10)
        self.assertEqual(pkt.coords["E"].scale, 1.)

    def test_missing_calibration_and_bad_windows_refuse_instead_of_guessing(self):
        pkt, params = packet_for()
        for coords in ({}, {"E": AxisCoord(1, -100, "ch")}, {"E": AxisCoord(0, 0, "meV")}):
            with self.assertRaises(ValueError):
                compute_background(pkt.copy_with(coords=coords), params, {}, method="exppoly2")
        for value in ('[[3, 2]]', '[]', 'NaN', '[[true, 3]]', '[[1, Infinity]]', 'not json'):
            with self.assertRaises(ValueError):
                compute_background(pkt, {**params, "primary_windows": value}, {}, method="exppoly2")
        with self.assertRaisesRegex(ValueError, "E > 0"):
            compute_background(pkt, params, {}, method="power")

    def test_series_are_fitted_independently_and_downstream_comparison_sees_residual_not_raw(self):
        pkt, params = packet_for()
        curves = {"area 1": pkt.data.copy(), "area 2": pkt.data * 3}
        pkt = pkt.copy_with(series=curves)
        out = compute_background(pkt, params, {}, method="exppoly2")
        self.assertEqual(set(out.series), set(curves))
        np.testing.assert_allclose(out.series["area 2"], out.series["area 1"] * 3, atol=1e-10)
        compare = _compute_cross_compare(out, {"ref_node_ids": []}, {"node_packets": {}})
        np.testing.assert_array_equal(compare.series["area 1"], out.series["area 1"])
        np.testing.assert_array_equal(pkt.series["area 1"], curves["area 1"])
        self.assertIsNot(out.series["area 1"], curves["area 1"])

    def test_primary_failure_and_partial_support_preserve_diagnostics_and_signed_output(self):
        pkt, params = packet_for()
        out = compute_background(pkt, {**params, "primary_windows": "[[-500, -30], [60, 145]]"}, {}, method="exppoly2")
        report = out.meta["toolbox_zlp"]
        self.assertTrue(report["main"]["primary"]["success"])
        self.assertTrue(any("未被测量能区完整覆盖" in w for w in out.warnings))
        self.assertLess(np.nanmin(out.data), 0)
        failed = compute_background(pkt.copy_with(data=np.zeros_like(pkt.data)), params, {}, method="exppoly2")
        self.assertTrue(failed.meta["unavailable"])
        self.assertTrue(np.isnan(failed.background).all())
        self.assertTrue(any("主拟合" in w for w in failed.warnings))
        self.assertEqual(render_background(failed, params, {})[0], [])

    def test_render_is_result_first_supports_four_dimensions_and_never_changes_science(self):
        pkt, params = packet_for()
        data = np.broadcast_to(pkt.data, (2, 2, 3, len(pkt.data))).copy()
        pkt = pkt.copy_with(axes=["y", "x", "q", "E"], data=data)
        output = compute_background(pkt, params, {}, method="exppoly2")
        before = output.data.copy()
        figures, _, _, _ = render_background(output, params, {})
        self.assertEqual([f.slot_id for f in figures], ["zlp_toolbox_residual", "zlp_toolbox_residual_map"])
        self.assertTrue(figures[0].png_bytes.startswith(b"\x89PNG"))
        self.assertTrue(figures[0].svg_bytes)
        more = render_background(output, {**params, "show_fit": True, "show_sensitivity": True, "preview_position": 3}, {})[0]
        self.assertEqual([f.slot_id for f in more], ["zlp_toolbox_residual", "zlp_toolbox_residual_map", "zlp_toolbox_fit"])
        self.assertNotIn("替代拟合", render_background(output, params, {})[1])
        np.testing.assert_array_equal(output.data, before)
        with self.assertRaisesRegex(ValueError, "预览位置索引"):
            render_background(output, {**params, "preview_position": 99}, {})

    def test_empty_selected_position_is_not_drawn_as_a_zero_map_or_auto_replaced(self):
        pkt, params = packet_for()
        data = np.broadcast_to(pkt.data, (2, 3, len(pkt.data))).copy()
        data[0] = np.nan
        pkt = pkt.copy_with(axes=["y", "q", "E"], data=data)
        output = compute_background(pkt, params, {}, method="exppoly2")
        self.assertFalse(output.meta["unavailable"])
        figures, _, status, reason = render_background(output, params, {})
        self.assertEqual(figures, [])
        self.assertEqual(status, "needs_review")
        self.assertIn("当前预览位置无有效残差支持", reason)
        self.assertEqual(len(render_background(output, {**params, "preview_position": 1}, {})[0]), 2)

    def test_draft_nodes_pause_downstream_resume_on_configuration_and_roundtrip_with_atomic_rollback(self):
        pkt, params = packet_for()
        with tempfile.TemporaryDirectory() as root:
            engine = WorkbenchEngine(root)
            register_block(BlockDefinition("test_zlp_source", "Synthetic", "ingest", "test", [], is_root=True,
                                            compute_fn=lambda p, v, c: pkt.copy_with(), render_fn=lambda p, v, c: ([], {}, "ok", "")))
            self.addCleanup(lambda: BLOCK_REGISTRY.pop("test_zlp_source", None))
            engine.active_dataset = SimpleNamespace(to_summary=lambda: {}, packet=pkt)
            source = engine._create_node("test_zlp_source", None)
            engine.execute_dirty()
            block = engine.add_child_block(source.node_id, "zlp_exppoly2", {"window_mode": "manual"})
            child = engine.add_child_block(block.node_id, "eels_spatial_integrate")
            self.assertTrue(engine.cached_packets[block.node_id].meta["unavailable"])
            self.assertTrue(engine.cached_packets[child.node_id].meta["unavailable"])
            engine.update_node_params(block.node_id, {"primary_windows": params["primary_windows"]})
            self.assertFalse(engine.cached_packets[block.node_id].meta["unavailable"])
            self.assertNotIn("alternate_windows", engine.nodes[block.node_id].params)
            self.assertFalse(engine.cached_packets[child.node_id].meta["unavailable"])
            recipe = engine.export_recipe_dict()
            before = engine.cached_packets[block.node_id]
            with self.assertRaises(ValueError):
                engine.update_node_params(block.node_id, {"primary_windows": "[[3,2]]"})
            self.assertEqual(engine.export_recipe_dict(), recipe)
            self.assertIs(engine.cached_packets[block.node_id], before)
            result = engine.update_node_params(block.node_id, {"show_fit": True})
            self.assertEqual(result["mode"], "light_fast")
            self.assertIs(engine.cached_packets[block.node_id], before)
            recipe = engine.export_recipe_dict()
            legacy = next(n for n in recipe["nodes"] if n["node_id"] == block.node_id)
            legacy["params"].update(alternate_windows="not a window", show_sensitivity=True)
            engine.load_recipe_dict(recipe)
            self.assertNotIn("alternate", engine.cached_packets[block.node_id].meta["toolbox_zlp"]["main"])
            self.assertEqual(engine.export_recipe_dict(), recipe)
            self.assertFalse(list(engine.recipes_dir.iterdir()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
