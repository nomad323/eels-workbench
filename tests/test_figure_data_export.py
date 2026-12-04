"""Synthetic per-figure MAT/TXT/NPY roundtrips, precision, masks and display isolation."""
import io
import json
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
import zipfile

import numpy as np
from scipy.io import loadmat

from workbench.figure_data_export import write_figure_data
from workbench.plotting import (
    RenderedFigure, export_figure_slots, make_comparison_image_figure,
    make_image_figure, make_spectra_figure,
)


class FigureDataExportTests(unittest.TestCase):
    def roundtrip(self, figure):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            write_figure_data(archive, "figure", figure, {"mat", "txt", "npy"},
                              {"warnings": ["synthetic warning"], "params": {"optional": float("nan")}})
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as archive:
            metadata = json.loads(archive.read("figure.json"),
                                  parse_constant=lambda value: self.fail(f"Non-strict JSON: {value}"))
            mat = loadmat(io.BytesIO(archive.read("figure.mat")))
            lines = archive.read("figure.txt").decode("utf-8").splitlines()
            for key, expected in figure.data_arrays.items():
                info = metadata["arrays"][key]
                self.assertEqual(info["shape"], list(expected.shape))
                np.testing.assert_array_equal(mat[key].reshape(expected.shape), expected)
                npy = np.load(io.BytesIO(archive.read(info["npy_file"])), allow_pickle=False)
                self.assertEqual(npy.dtype, expected.dtype)
                np.testing.assert_array_equal(npy, expected)
                start, count = info["txt_data_start_line"], info["txt_rows"]
                txt = np.loadtxt(io.StringIO("\n".join(lines[start:start + count])), dtype=expected.dtype)
                np.testing.assert_array_equal(txt.reshape(expected.shape), expected)
            self.assertEqual(set(metadata["files"]), set(archive.namelist()) - {"figure.json"})
            self.assertEqual(metadata["context"]["warnings"], ["synthetic warning"])
            self.assertIsNone(metadata["context"]["params"]["optional"])
            return metadata

    def test_spectrum_exports_full_precision_inputs_and_separate_display_transforms(self):
        e = np.array([-.02, 0., .02, .04, .06])
        source = np.array([1.2345678901234567, -2.345678901234567, np.nan, .1234567890123456, np.inf])
        with export_figure_slots({"spectrum": {"mat", "txt", "npy"}}):
            figure = make_spectra_figure(e, {"有符号残差": source, "第二曲线": np.arange(5.)},
                                         slot_id="spectrum", title="Synthetic residual", e_label="Energy (eV)",
                                         e_range=(0., .04), weight_mode="e2", normalize=True, stack_offset=2.)
        self.assertFalse(figure.png_bytes or figure.svg_bytes)
        np.testing.assert_array_equal(figure.data_arrays["x"], e)
        np.testing.assert_array_equal(figure.data_arrays["curve_1"], source)
        np.testing.assert_array_equal(figure.data_arrays["display_x"], [0., 20., 40.])
        expected = source[1:4] * (e[1:4] / 60.) ** 2
        expected /= max(float(np.max(np.abs(expected[np.isfinite(expected)]))), 1e-12)
        np.testing.assert_array_equal(figure.data_arrays["display_curve_1"], expected)
        self.assertEqual(figure.data_description["curves"][0]["label"], "有符号残差")
        metadata = self.roundtrip(figure)
        self.assertEqual(metadata["axis_units"]["x"], "eV")
        self.assertEqual(metadata["axis_units"]["display_x"], "meV")
        self.assertEqual(metadata["npy_primary_array"], "curve_1")

    def test_image_keeps_unscaled_values_coordinates_mask_and_dtype(self):
        image = np.array([[np.nan, -1.23456789012345, np.inf], [2., 3., -np.inf]])
        mask = np.array([[0, 1, 1], [2, 2, 0]], dtype=np.int16)
        x, y = np.array([-.02, 0., .02]), np.array([10., 8.])
        with export_figure_slots({"map": {"mat", "txt", "npy"}}):
            figure = make_image_figure(image, slot_id="map", title="Synthetic E-q map", norm_mode="asinh",
                                       x_vals=x, y_vals=y, x_label="Energy (eV)", y_label="q (1/nm)", overlay_mask=mask)
        np.testing.assert_array_equal(figure.data_arrays["data"], image)
        np.testing.assert_array_equal(figure.data_arrays["x"], x)
        np.testing.assert_array_equal(figure.data_arrays["overlay_mask"], mask)
        metadata = self.roundtrip(figure)
        self.assertEqual(metadata["arrays"]["data"]["npy_file"], "figure.npy")
        self.assertEqual(metadata["axis_units"]["y"], "1/nm")
        self.assertEqual(metadata["description"]["display"]["norm_mode"], "asinh")

    def test_haadf_images_show_lower_left_origin_but_export_native_coordinates(self):
        from workbench.blocks.ingest_blocks import _render_ingest
        from workbench.kernels.npy_io import AxisCoord
        from workbench.linked_output import make_export
        from workbench.packet import DataPacket

        image = np.arange(9.).reshape(3, 3)
        coords = {'x': AxisCoord(-2., 40., 'nm', (0, 3, 4)), 'y': AxisCoord(.5, -7., 'nm')}
        standalone = DataPacket('standalone', modality='HAADF', axes=['y', 'x'],
                                data=image, haadf=image, coords=coords)
        paired = standalone.copy_with(modality='EELS+HAADF', axes=['y', 'x', 'E'], data=image[..., None])
        with export_figure_slots({'raw_haadf': {'svg', 'npy'}}):
            raw = _render_ingest(standalone, {}, {})[0][0]
        linked = make_export('ingest_synchronized', paired, {}, 'linked_haadf', {'svg', 'npy'})
        ns = {'svg': 'http://www.w3.org/2000/svg'}
        for figure in (raw, linked):
            with self.subTest(slot=figure.slot_id):
                svg = ET.fromstring(figure.svg_bytes)
                def ticks(axis, position):
                    group = svg.find(f".//svg:g[@id='matplotlib.axis_{axis}']", ns)
                    labels = [tick.find('.//svg:text', ns) for tick in group
                              if tick.get('id', '').startswith(('xtick_', 'ytick_'))]
                    return [n.text for n in sorted(labels, key=lambda n: float(n.attrib[position]))]
                self.assertEqual(ticks(1, 'x'), ['0', '6', '8'])
                self.assertEqual(ticks(2, 'y'), ['1', '0.5', '0'])  # SVG top to bottom
                self.assertEqual(figure.data_description['display']['coordinate_origin'], 'lower_left_pixel_center')
                np.testing.assert_array_equal(figure.data_arrays['x'], [40., 34., 32.])
                np.testing.assert_array_equal(figure.data_arrays['y'], [-7., -6.5, -6.])
                np.testing.assert_array_equal(figure.data_arrays['data'], image)
        self.roundtrip(linked)

    def test_uint64_text_and_npy_do_not_round_through_float(self):
        values = np.array([[2**63 + 3, 2**64 - 1]], dtype=np.uint64)
        with export_figure_slots({"integer": {"npy"}}):
            figure = make_image_figure(values, slot_id="integer", title="Synthetic integer map")
        self.roundtrip(figure)

    def test_comparison_exports_both_images_and_shift_trace(self):
        before = np.arange(6.).reshape(2, 3)
        after = before - 1.2345678901234567
        shifts = np.array([.12345678901234567, -2.])
        with export_figure_slots({"compare": {"npy"}}):
            figure = make_comparison_image_figure(before, after, shifts, slot_id="compare", title="Synthetic comparison")
        np.testing.assert_array_equal(figure.data_arrays["shifts"], shifts)
        self.roundtrip(figure)

    def test_figure_arrays_detach_from_parent_cubes_and_only_selected_data_are_retained(self):
        cube = np.arange(2 * 3 * 4.).reshape(2, 3, 4)
        with export_figure_slots({"map": {"npy"}, "spec": {"txt"}}):
            image = make_image_figure(cube[0], slot_id="map", title="Synthetic view")
            spectrum = make_spectra_figure(np.arange(4.), {"curve": cube[0, 0]}, slot_id="spec", title="View")
            omitted = make_image_figure(cube[1], slot_id="other", title="Not selected")
        self.assertFalse(omitted.data_arrays)
        for figure in (image, spectrum):
            for array in figure.data_arrays.values():
                self.assertFalse(np.shares_memory(array, cube))
        saved = image.data_arrays["data"].copy()
        cube[:] = -100
        np.testing.assert_array_equal(image.data_arrays["data"], saved)

    def test_unsupported_or_missing_data_fail_without_fabricating_values(self):
        with zipfile.ZipFile(io.BytesIO(), "w") as archive:
            with self.assertRaisesRegex(ValueError, "未提供"):
                write_figure_data(archive, "missing", RenderedFigure("missing", "No data"), {"npy"}, {})
            invalid = RenderedFigure("bad", "Bad", data_arrays={"data": np.array([object()])})
            with self.assertRaisesRegex(ValueError, "实数数组"):
                write_figure_data(archive, "bad", invalid, {"mat"}, {})
        with export_figure_slots({"line": {"npy"}}), patch("matplotlib.figure.Figure.savefig", side_effect=AssertionError("No rendering needed")):
            self.assertTrue(make_spectra_figure(np.arange(3.), {"c": np.arange(3.)}, slot_id="line", title="Numeric only").data_arrays)


if __name__ == "__main__":
    unittest.main()
