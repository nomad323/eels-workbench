"""Synthetic ZLP contract checks; no experimental data, server import or recipe writes."""
from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.blocks.geometry_blocks import _compute_zlp_align, _render_zlp_align
from workbench.block_spec import BLOCK_REGISTRY, BlockResult
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import AxisCoord
from workbench.kernels import spectral
from workbench.kernels.spectral import EnergyShift, align_energy, centers
from workbench.packet import DataPacket


class ZLPAlignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def make_packet(self, peaks, axes):
        peaks = np.asarray(peaks, dtype=float)
        channels = np.arange(128, dtype=float)
        data = 1.0 + 2000.0 * np.exp(-0.5 * ((channels - peaks[..., None]) / 2.8) ** 2)
        return DataPacket(
            sample_id="synthetic_zlp", axes=axes, data=data,
            coords={"E": AxisCoord(0.2, -9.0, "eV"), "q": AxisCoord(0.1, -0.5, "1/Å")},
        )

    def params(self, **overrides):
        return {**BLOCK_REGISTRY["zlp_energy_align"].default_params(), **overrides}

    def assert_zero_peaks(self, packet):
        data = np.moveaxis(packet.data, packet.axes.index("E"), -1)
        channels, valid = centers(data, 3, 70)
        self.assertTrue(np.all(valid))
        energies = packet.coords["E"].offset + channels * packet.coords["E"].scale
        # Linear interpolation leaves sub-channel fitting error; tolerance is < 0.1 channel.
        np.testing.assert_allclose(energies, 0.0, atol=0.02)

    def test_eels_spectrum_and_spatial_cube_zero_without_modifying_upstream(self):
        for peaks, axes in [(28.4, ["E"]), ([[24.2, 28.4], [31.3, 34.8]], ["y", "x", "E"])]:
            with self.subTest(axes=axes):
                packet = self.make_packet(peaks, axes)
                original = packet.data.copy()
                offset = packet.coords["E"].offset
                aligned = _compute_zlp_align(packet, self.params(), {})
                self.assert_zero_peaks(aligned)
                np.testing.assert_array_equal(packet.data, original)
                self.assertEqual(packet.coords["E"].offset, offset)
                self.assertIsNot(aligned.coords["E"], packet.coords["E"])
                self.assertEqual(aligned.axes, axes)
                self.assertEqual(aligned.data.shape, packet.data.shape)

    def test_single_spectrum_defines_zero_at_the_detected_subchannel_without_shifting_samples(self):
        for scale, offset in [(0.2, 10.0), (0.2, -40.0), (-0.2, 40.0)]:
            with self.subTest(scale=scale, offset=offset):
                packet = self.make_packet(28.4, ["E"])
                packet.coords["E"] = AxisCoord(scale, offset, "eV")
                packet.data[[0, -1]] = np.nan
                packet.background = packet.data * 0.1
                fitted, valid = centers(packet.data, 3, 45)
                self.assertTrue(valid)
                aligned = _compute_zlp_align(packet, self.params(), {})
                np.testing.assert_array_equal(aligned.data, packet.data)
                np.testing.assert_array_equal(aligned.background, packet.background)
                np.testing.assert_allclose(aligned.axis_values("E"), (np.arange(128) - fitted) * scale, atol=1e-14)
                self.assertEqual(packet.coords["E"].offset, offset)
                self.assertEqual(aligned.coords["E"].scale, scale)
                self.assertTrue(aligned.meta["zlp_axis_rezeroed"])
                self.assertEqual(aligned.meta["zlp_shift_eV"], 0.0)

    def test_only_relative_drift_is_applied_when_old_axis_excludes_zero(self):
        packet = self.make_packet([22.3, 28.4, 34.1], ["q", "E"])
        packet.coords["E"].offset = 12.0
        aligned = _compute_zlp_align(packet, self.params(), {})
        np.testing.assert_array_equal(aligned.data[1], packet.data[1])
        np.testing.assert_array_equal(aligned.meta["zlp_valid"], [True, True, True])
        self.assert_zero_peaks(aligned)
        self.assertTrue(np.isnan(aligned.data[0, 0]))
        self.assertTrue(np.isnan(aligned.data[2, -1]))

    def test_each_q_and_spatial_position_is_independently_aligned(self):
        for peaks, axes in [
            ([22.3, 25.7, 30.2, 35.4], ["q", "E"]),
            ([[22.3, 25.7, 30.2], [24.8, 28.1, 35.4]], ["z", "q", "E"]),
            (np.arange(12).reshape(2, 2, 3) + 23.25, ["y", "x", "q", "E"]),
        ]:
            with self.subTest(axes=axes):
                packet = self.make_packet(peaks, axes)
                aligned = _compute_zlp_align(packet, self.params(), {})
                self.assert_zero_peaks(aligned)
                self.assertEqual(aligned.data.shape, packet.data.shape)
                self.assertGreater(np.ptp(aligned.meta["zlp_shift_eV"]), 0.5)
                self.assertTrue(np.isnan(aligned.data).any())  # Non-wrapping shifts retain unsupported edges.
                self.assertTrue(np.all(aligned.meta["zlp_valid"]))
                self.assertEqual(aligned.coords["q"].offset, packet.coords["q"].offset)

    def test_named_energy_axis_does_not_have_to_be_last(self):
        packet = self.make_packet([[23.1, 28.4, 32.7], [25.2, 30.3, 35.8]], ["z", "q", "E"])
        packet.data = np.moveaxis(packet.data, -1, 0)
        packet.axes = ["E", "z", "q"]
        aligned = _compute_zlp_align(packet, self.params(), {})
        self.assert_zero_peaks(aligned)
        self.assertEqual(aligned.axes, packet.axes)
        self.assertEqual(aligned.data.shape, packet.data.shape)

    def test_tiled_interpolation_exactly_matches_dense_needed_contributors(self):
        rng = np.random.default_rng(15)
        # Non-contiguous float32, named E moved last, gaps, large/invalid and
        # near-integral shifts (threshold can be crossed due to j + delta).
        a = rng.normal(size=(2, 903, 19)).astype(np.float32).transpose(0, 2, 1)[..., ::-1]
        a[..., ::31] = np.nan
        a[..., 20] = np.inf
        original = a.copy()
        shifts = np.array([np.nan, np.inf, 0., 2., -1., 0.25, -2.5, 1e-10, -1e-10, 1-1e-10,
                           1+1e-10, 1-1e-15, -1e-15, 903., -903., 9904., -9092., 902.5, -902.5])
        for c in (shifts, 0.):
            expected = EnergyShift.prepare(903, np.broadcast_to(c, a.shape[:-1]), 0.).apply(a)
            with patch.object(spectral, '_TILE_VALUES', 2709):
                actual = align_energy(a, c, 0.)
                stored = align_energy(a, c, 0., output_dtype=np.float32)
            self.assertEqual(actual.dtype, np.float64)
            self.assertEqual(stored.dtype, np.float32)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(stored, expected.astype('f4'))
        np.testing.assert_array_equal(a, original)

    def test_tiled_peaks_background_and_projections_on_strided_input(self):
        pkt = self.make_packet(np.arange(24).reshape(2, 3, 4) % 8 + 24.6, ['t', 'z', 'q', 'E'])
        pkt.data[1, 1] = 1.  # failed spectra retain unshifted data
        pkt.data[0, 2, 0, 5] = np.nan
        pkt.background = pkt.data[..., ::-1]
        pkt = pkt.copy_with(data=pkt.data.transpose(2, 3, 1, 0), background=pkt.background.transpose(2, 3, 1, 0),
                            axes=['q', 'E', 'z', 't'])
        with patch.object(spectral, '_TILE_VALUES', 256):
            out = _compute_zlp_align(pkt, self.params(), {})
            with patch('workbench.blocks.geometry_blocks.make_spectra_figure'), patch('workbench.blocks.geometry_blocks.make_image_figure') as image:
                _render_zlp_align(out, self.params(zoom_halfwidth=3.), {})
        sel = abs(out.axis_values('E')) <= 3.
        expected_map = np.nanmean(out.data[:, sel], axis=(2, 3))
        np.testing.assert_allclose(image.call_args_list[0].args[0], expected_map)
        np.testing.assert_allclose(out.meta['zlp_after_mean_spec'], np.nanmean(out.data, axis=(0, 2, 3)))
        np.testing.assert_allclose(out.meta['before_mean_spec'], np.nanmean(pkt.data, axis=(0, 2, 3)))
        peaks, valid = centers(np.moveaxis(pkt.data, 1, -1), 3, 45)
        np.testing.assert_array_equal(out.meta['zlp_valid'], valid)
        ref = np.median(peaks[valid])
        expected = EnergyShift.prepare(128, np.where(valid, peaks, ref), ref).apply(np.moveaxis(pkt.background, 1, -1))
        np.testing.assert_array_equal(out.background, np.moveaxis(expected, -1, 1))

    def test_channel_fallback(self):
        packet = self.make_packet([24.2, 30.7], ["q", "E"])
        packet.coords.pop("E")
        aligned = _compute_zlp_align(packet, self.params(), {})
        self.assertNotIn("E", packet.coords)
        self.assertEqual(aligned.coords["E"].unit, "ch")
        channels, valid = centers(aligned.data, 3, 70)
        self.assertTrue(np.all(valid))
        np.testing.assert_allclose(channels + aligned.coords["E"].offset, 0, atol=0.1)

    def test_old_alignment_options_load_with_new_zeroing_rule(self):
        packet = self.make_packet(28.4, ["E"])
        packet.coords["E"].offset = 12.0
        legacy = {"alignment_mode": "auto", "rezero_axis": False, "search_hi_pct": 40.0}
        self.assert_zero_peaks(_compute_zlp_align(packet, self.params(**legacy), {}))
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder, manual_execution=True)
            engine.load_recipe_dict({"nodes": [
                {"node_id": "source", "block_id": "ingest_synchronized"},
                {"node_id": "aligned", "parent_id": "source", "block_id": "zlp_energy_align", "params": legacy},
            ]})
            node = engine.serialize_state()["nodes"][1]
            schema = {p["name"]: p for p in node["params_schema"]}
            self.assertEqual([entry["value"] for entry in schema["alignment_mode"]["options"]], ["local", "binding"])
            self.assertNotIn("rezero_axis", schema)
            for values in (node["params_values"], engine.export_recipe_dict()["nodes"][1]["params"]):
                self.assertEqual(values["alignment_mode"], "local")
                self.assertEqual(values["search_hi_pct"], 40.0)
                self.assertNotIn("rezero_axis", values)
            engine.update_node_params("aligned", legacy)
            self.assertEqual(engine.nodes["aligned"].params, node["params_values"])
        self.assertEqual(legacy, {"alignment_mode": "auto", "rezero_axis": False, "search_hi_pct": 40.0})

    def test_failed_q_peak_retains_warning_and_validity_mask(self):
        packet = self.make_packet([24.2, 30.7], ["q", "E"])
        packet.data[1] = 1.0
        aligned = _compute_zlp_align(packet, self.params(), {})
        np.testing.assert_array_equal(aligned.meta["zlp_valid"], [True, False])
        self.assertTrue(np.isnan(aligned.meta["zlp_shift_eV"][1]))
        np.testing.assert_array_equal(aligned.data[1], packet.data[1])
        self.assertIn("不能视为已归零", aligned.warnings[-1])
        with patch("workbench.blocks.geometry_blocks.make_spectra_figure"), patch("workbench.blocks.geometry_blocks.make_image_figure"):
            _, _, status, reason = _render_zlp_align(aligned, self.params(), {})
        self.assertEqual(status, "needs_review")
        self.assertIn("1 条谱寻峰失败", reason)
        packet.data[:] = 1.0
        with self.assertRaisesRegex(ValueError, "未检测到"):
            _compute_zlp_align(packet, self.params(), {})

    def test_actual_render_and_serialization_include_summary_and_q_result(self):
        packet = _compute_zlp_align(self.make_packet([24.2, 30.7, 34.1], ["q", "E"]), self.params(), {})
        figures, metrics, status, reason = _render_zlp_align(packet, self.params(), {})
        self.assertEqual(figures[0].slot_id, "zlp_aligned_eq")
        self.assertTrue(figures[0].png_data_url.startswith("data:image/png;base64,"))
        self.assertEqual(list(figures[1].interactive_trace["curves"]), ["校准后 EELS"])
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            node = engine._create_node("zlp_energy_align", parent_id=None)
            engine.cached_results[node.node_id] = BlockResult(packet, figures, metrics, status, reason)
            serialized = engine.serialize_state()["nodes"][0]
        self.assertEqual(serialized["title"], "ZLP Align")
        self.assertIn("逐动量点", serialized["summary"])
        self.assertEqual(serialized["figures"][0]["slot_id"], "zlp_aligned_eq")

    def test_spectrum_preview_has_no_before_trace_and_q_preview_is_corrected_map(self):
        for axes, peaks in [(["E"], 28.3), (["z", "q", "E"], [[23.1, 28.4, 32.7], [25.2, 30.3, 35.8]])]:
            with self.subTest(axes=axes):
                packet = _compute_zlp_align(self.make_packet(peaks, axes), self.params(), {})
                with patch("workbench.blocks.geometry_blocks.make_spectra_figure") as spectra, patch("workbench.blocks.geometry_blocks.make_image_figure") as image:
                    _render_zlp_align(packet, self.params(zoom_halfwidth=3.0), {})
                    curves = spectra.call_args.args[1]
                    self.assertEqual(list(curves), ["校准后 EELS"])
                    if "q" in axes:
                        first = image.call_args_list[0]
                        self.assertEqual(first.kwargs["slot_id"], "zlp_aligned_eq")
                        energies = first.kwargs["x_vals"]
                        self.assertLessEqual(np.max(np.abs(energies)), 3.0)
                        self.assertEqual(first.args[0].shape[0], packet.data.shape[1])
                        np.testing.assert_allclose(energies[np.nanargmax(first.args[0], axis=1)], 0, atol=0.2)
                    else:
                        image.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
