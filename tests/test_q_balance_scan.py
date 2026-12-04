"""Synthetic detailed-balance checks; never import toolbox code or experimental data."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY
from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.figure_data_export import build_figure_data_export
from workbench.kernels.npy_io import AxisCoord, scan_synchronized_directory
from workbench.packet import DataPacket
from workbench.scratch_blocks.q_balance_scan import BLOCK_SPEC as block


def packet():
    e = np.arange(-50., 51.)
    gain = 20 + .1 * abs(e)
    noise = e <= -31
    gain[noise] += np.cos(e[noise])  # nonzero noise independent of fit window
    temp = np.asarray([240., 240., 350., 350., 450., 450.])
    data = gain * np.exp(np.maximum(e, 0) / (.08617333262 * temp[:, None]))
    return DataPacket(sample_id="synthetic", axes=["q", "E"], data=data,
                      coords={"q": AxisCoord(.5, -1., "1/nm"), "E": AxisCoord(1., -50., "meV")})


def scan(pkt, **changes):
    params = {**block.default_params(), "loss_window": "10,25", "noise_window": "-50,-31",
              "q_width": 2, "q_step": 3, **changes}
    return block.compute_fn(pkt, params, {})


class QBalanceTests(unittest.TestCase):
    def test_measured_fit_and_window_endpoints(self):
        p = packet()
        original = p.data.copy()
        out = scan(p)
        diag = out.meta["q_balance_scan"]
        t = diag["table"]
        # Full q, step aligned starts, and last possible start even off step.
        np.testing.assert_array_equal(t["q_first"], [1, 1, 4, 5])
        np.testing.assert_array_equal(t["q_last"], [6, 2, 5, 6])
        np.testing.assert_allclose(t["T0_K"][[1, -1]], [240, 450])
        np.testing.assert_allclose(t["intercept"][[1, -1]], 0, atol=1e-12)
        np.testing.assert_allclose(t["R2_zero"][[1, -1]], 1)
        np.testing.assert_allclose(t["RMSE_zero"][[1, -1]], 0, atol=1e-14)
        np.testing.assert_array_equal(t["n_valid"], [16] * 4)
        self.assertTrue(np.isfinite(t["gain_snr"]).all())
        # Mixed q: integrate intensities before log, not the individual temperatures or log ratios.
        e = diag["energy"].astype(int)
        pooled = p.data.sum(axis=0)
        y = np.log(pooled[50 + e] / pooled[50 - e])
        np.testing.assert_allclose(diag["log_ratio"], y)
        self.assertAlmostEqual(t["T0_K"][0], (e @ e) / (.08617333262 * (e @ y)))
        self.assertIs(p.data, out.data)
        np.testing.assert_array_equal(p.data, original)
        self.assertNotIn("q_balance_scan", p.meta)
        for width in (0, len(p.data)):
            self.assertEqual(len(scan(p, q_width=width).meta["q_balance_scan"]["table"]["T0_K"]), 1)

    def test_reversed_ev_permuted_named_axes(self):
        p = packet()
        flipped = p.copy_with(axes=["E", "q"], data=p.data[:, ::-1].T,
                              coords={**p.coords, "E": AxisCoord(-.001, .050, "eV")})
        actual = scan(flipped).meta["q_balance_scan"]["table"]
        for k, v in scan(p).meta["q_balance_scan"]["table"].items():
            np.testing.assert_allclose(actual[k], v, atol=1e-12)

    def test_holes_nonpositive_gain_and_common_shift_support(self):
        p = packet()
        # Exact missing channel in q1 poisons only windows containing q1.
        p.data[0, 50 - 15] = np.nan
        p.data[:, 50 - 17] = -1
        p.data[:, 50 + 19] = 0  # loss <= gain, never repaired by taking abs or adding epsilon
        d = scan(p, shift_mev=1).meta["q_balance_scan"]
        np.testing.assert_array_equal(d["table"]["n_valid"], [13, 13, 14, 14])
        self.assertTrue(np.isnan(d["log_ratio"][[5, 7, 9]]).all())
        self.assertTrue(np.isnan(d["table"]["shift_delta_K"]).all())
        p.data[:, 50 - 25:50 - 9] = np.inf
        out = scan(p)
        self.assertTrue(np.isnan(out.meta["q_balance_scan"]["table"]["T0_K"]).all())
        self.assertIn("无法拟合", ";".join(out.warnings))

    def test_off_grid_interpolation_does_not_bridge_missing_gain(self):
        p = packet()
        p.coords["E"].offset += .25
        # At E=15.25, the gain ordinate -15.25 lies between indices 34 and 35.
        p.data[:, 34] = np.nan
        d = scan(p, noise_window="").meta["q_balance_scan"]
        self.assertTrue(np.isnan(d["log_ratio"][5]))
        self.assertTrue(np.isfinite(d["log_ratio"][3]))

    def test_snr_and_shift_match_independent_calculations(self):
        p = packet()
        table = scan(p, shift_mev=1).meta["q_balance_scan"]["table"]
        spec = p.data.sum(axis=0)
        energy = p.axis_values("E")
        noise = energy <= -31
        r = spec[noise] - np.polyval(np.polyfit(energy[noise], spec[noise], 1), energy[noise])
        expected = spec[(energy <= -10) & (energy >= -25)].mean() / (1.4826 * np.median(abs(r - np.median(r))))
        self.assertAlmostEqual(table["gain_snr"][0], expected)
        e = np.arange(10, 26)
        def shifted_t(d):
            y = np.log(spec[50 + e + d] / spec[50 - e + d])
            return (e @ e) / (.08617333262 * (e @ y))
        self.assertAlmostEqual(table["shift_delta_K"][0], max(abs(shifted_t(d) - shifted_t(0)) for d in (-1, 1)))
        p.data[:, noise] = 2 + .125 * energy[noise]
        out = scan(p)
        self.assertTrue(np.isnan(out.meta["q_balance_scan"]["table"]["gain_snr"]).all())
        self.assertIn("SNR 保留 NaN", ";".join(out.warnings))

    def test_contract_and_configuration(self):
        p = packet()
        self.assertNotIn("table", scan(p, loss_window="").meta["q_balance_scan"])
        for bad in (p.copy_with(axes=["x", "E"]), p.copy_with(axes=["t", "q", "E"]),
                    p.copy_with(meta={"source_role": "alignment_reference"}),
                    p.copy_with(coords={"E": AxisCoord(1, -50, "ch")})):
            self.assertFalse(block.check_compatibility(bad)[0])
        with self.assertRaisesRegex(ValueError, "双侧|负侧"):
            scan(p.copy_with(coords={"E": AxisCoord(1, 0, "meV")}))
        for args in ({"loss_window": "8,58"}, {"loss_window": "0,20"}, {"loss_window": "10,11"},
                     {"noise_window": "-25,-20"}, {"noise_window": "-55,-45"}, {"loss_window": "NaN,25"},
                     {"q_width": 7}, {"q_step": 0}, {"q_width": 1.5}, {"min_pairs": 1}, {"shift_mev": -1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                scan(p, **args)

    def test_workflow_replay_light_view_and_numeric_export(self):
        load_builtin_blocks()
        self.assertIs(BLOCK_REGISTRY["q_balance_scan"], block)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stem = root / "Acquire Synchronized EELS Image 1"
            np.save(stem.with_suffix(".npy"), packet().data[None, ...])
            stem.with_suffix(".json").write_text(json.dumps({"dimensional_calibrations": [
                {"units": "nm", "scale": 1}, {"units": "px", "scale": 1},
                {"units": "meV", "scale": 1, "offset": -50}]}))
            engine = WorkbenchEngine(root)
            item, = scan_synchronized_directory(root)
            source = engine.add_root_block(item=item)
            reduced = engine.add_child_block(source.node_id, "eels_spatial_integrate", {"axes": ["z"], "agg_mode": "sum_valid"})
            nid = engine.add_child_block(reduced.node_id, "q_balance_scan").node_id
            self.assertEqual(engine.cached_results[nid].status, "needs_review")
            engine.update_node_params(nid, {"loss_window": "10,25", "noise_window": "-50,-31", "q_width": 2})
            self.assertEqual(engine.update_node_params(nid, {"view_metric": "intercept"})["mode"], "light_fast")
            recipe = engine.export_recipe_dict()
            engine.load_recipe_dict(recipe)
            self.assertEqual(engine.export_recipe_dict(), recipe)
            archive = build_figure_data_export(engine, nid, "qscan_baseline", "npy")
            with ZipFile(io.BytesIO(archive)) as z:
                meta = json.loads(z.read(next(name for name in z.namelist() if name.endswith(".json"))))
                data = np.load(io.BytesIO(z.read(meta["arrays"]["T0_K"]["npy_file"])))
                np.testing.assert_allclose(data[[1, -1]], [240, 450])
                self.assertEqual(meta["context"]["params"]["q_width"], 2)
                self.assertIn("q_last", meta["description"]["array_meanings"])
