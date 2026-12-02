"""Synthetic HAADF axis-switch regressions; no experiment or recipe writes."""
import unittest

import numpy as np

from workbench.blocks.geometry_blocks import _compute_haadf_align, _render_haadf_align, haadf_align_axis
from workbench.kernels.npy_io import AxisCoord
from workbench.kernels.row_resampling import align_along_axis
from workbench.packet import DataPacket


class HAADFAlignTests(unittest.TestCase):
    def packet(self, four_d=False):
        y, x = np.mgrid[:27, :41]
        image = 100 + 70 * np.exp(-((x - 17 - 2 * np.sin(y / 3)) / 3) ** 2)
        image += 35 * np.exp(-((y - 10 - np.sin(x / 4)) / 2) ** 2) + .3 * x + .1 * y
        data = image[..., None] * np.linspace(1, 2, 16)
        axes = ["y", "x", "E"]
        if four_d:
            data = np.stack([data, data * 2, data * 3], axis=2)
            axes = ["y", "x", "q", "E"]
        return DataPacket(sample_id="synthetic_haadf", axes=axes, data=data, haadf=image,
                          background=data * .1, masks={"roi": (x > 5) & (x < 35)},
                          coords={"y": AxisCoord(.2, -1, "nm"), "x": AxisCoord(.3, 2, "nm"), "E": AxisCoord(1, 400, "eV")})

    def test_named_numeric_and_legacy_choices_select_the_same_actual_axis(self):
        packet = self.packet()
        for axis, choices in [(0, ["y", "0", 0, "dim0_slow"]), (1, ["x", "1", 1, "dim1_fast"])]:
            for choice in choices:
                with self.subTest(choice=choice):
                    self.assertEqual(haadf_align_axis(packet, choice), axis)
                    result = _compute_haadf_align(packet, {"align_dim": choice}, {})
                    self.assertEqual(result.meta["aligned_axis"], packet.axes[axis])
                    self.assertEqual(len(result.meta["row_shifts_px"]), packet.data.shape[1 - axis])
        with self.assertRaises(ValueError):
            haadf_align_axis(packet, "E")

    def test_x_y_x_outputs_differ_then_restore_without_mutating_input(self):
        packet = self.packet()
        original = packet.data.copy()
        x = _compute_haadf_align(packet, {"align_dim": "x"}, {})
        y = _compute_haadf_align(packet, {"align_dim": "y"}, {})
        restored = _compute_haadf_align(packet, {"align_dim": "x"}, {})
        self.assertFalse(np.allclose(x.haadf, y.haadf, equal_nan=True))
        np.testing.assert_array_equal(x.haadf, restored.haadf)
        np.testing.assert_array_equal(x.data, restored.data)
        np.testing.assert_array_equal(packet.data, original)
        self.assertTrue(np.isnan(x.data).any())

    def test_haadf_cube_background_and_mask_follow_one_transform_in_both_axes(self):
        for four_d in (False, True):
            for axis in ("x", "y"):
                with self.subTest(four_d=four_d, axis=axis):
                    packet = self.packet(four_d)
                    output = _compute_haadf_align(packet, {"align_dim": axis}, {})
                    shifts = output.meta["row_shifts_px"]
                    index = packet.axes.index(axis)
                    expected = align_along_axis(packet.haadf, shifts, index)
                    np.testing.assert_allclose(output.haadf, expected)
                    first_channel = output.data[..., 0] if not four_d else output.data[..., 0, 0]
                    np.testing.assert_allclose(first_channel, expected)
                    np.testing.assert_allclose(output.background, output.data * .1)
                    expected_mask = align_along_axis(packet.masks["roi"].astype(float), shifts, index) > .5
                    np.testing.assert_array_equal(output.masks["roi"], expected_mask)

    def test_two_separate_outputs_and_shift_trace_use_the_other_axis_and_px_units(self):
        for axis in ("x", "y"):
            output = _compute_haadf_align(self.packet(), {"align_dim": axis}, {})
            figures, metrics, status, _ = _render_haadf_align(output, {}, {})
            self.assertEqual([f.slot_id for f in figures], ["aligned_haadf_clean", "haadf_shift_trace"])
            self.assertEqual(metrics["对齐维度"], axis)
            self.assertEqual(status, "ok")
            trace = figures[1].interactive_trace
            other = "y" if axis == "x" else "x"
            np.testing.assert_allclose(trace["x"], output.axis_values(other), atol=1e-4)
            self.assertEqual(trace["y_label"], f"Δ{axis} (px)")
            np.testing.assert_allclose(next(iter(trace["curves"].values())), output.meta["row_shifts_px"], atol=1e-5)

    def test_composer_uses_current_two_figure_slots(self):
        from workbench.pi_bridge import compose_workflow_for_goal
        recipe = compose_workflow_for_goal("对齐并对比", "EELS")
        align = next(node for node in recipe["nodes"] if node["block_id"] == "haadf_row_align")
        self.assertEqual(align["checked_figures"], {"aligned_haadf_clean": 1, "haadf_shift_trace": 1})

    def test_mismatched_companion_grid_is_not_silently_claimed_aligned(self):
        packet = self.packet()
        packet.haadf = np.ones((27, 32))
        with self.assertRaisesRegex(ValueError, "网格不匹配"):
            _compute_haadf_align(packet, {"align_dim": "x"}, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
