"""Malformed sidecar JSON and NPY headers must fail with a clear message, not import silently.

Temporary synthetic files only.
"""
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.blocks.ingest_blocks import _compute_ingest
from workbench.kernels.npy_io import PairedAcquisitionItem, parse_sidecar_calibrations, read_npy_header

EV = {"offset": -2., "scale": .5, "units": "eV"}
NM = {"offset": 0., "scale": .25, "units": "nm"}


def raw_npy(header):
    body = header.encode("latin1")
    body += b" " * (64 - ((10 + len(body) + 1) % 64)) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(body)) + body


class SidecarValidationTests(unittest.TestCase):
    def test_calibration_count_must_match_array_dimensions(self):
        for cals in ([NM, EV], [NM, NM, NM, EV]):
            with self.subTest(count=len(cals)), self.assertRaisesRegex(ValueError, "维度标定"):
                parse_sidecar_calibrations({"dimensional_calibrations": cals}, 3, "EELS")
        axes, coords, info = parse_sidecar_calibrations({"dimensional_calibrations": [NM, NM, EV]}, 3, "EELS")
        self.assertEqual((axes, coords["E"].unit, info["calibrated"]), (["y", "x", "E"], "eV", True))

    def test_non_numeric_or_non_finite_calibration_values_are_rejected(self):
        for field, value in [("scale", float("nan")), ("scale", float("inf")), ("scale", [.5]),
                             ("scale", "half"), ("offset", {"value": 1}), ("offset", float("nan"))]:
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "标尺 JSON"):
                parse_sidecar_calibrations({"dimensional_calibrations": [{**EV, field: value}]}, 1, "EELS")
        for key in ("dispersion", "energy_offset", "pixel_size"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "标尺 JSON"):
                parse_sidecar_calibrations({key: "abc"}, 3, "EELS")

    def test_unexpected_json_shapes_do_not_crash(self):
        with self.assertRaisesRegex(ValueError, "顶层"):
            parse_sidecar_calibrations([EV], 1, "EELS")
        _, coords, info = parse_sidecar_calibrations({"metadata": {"hardware_source": None}}, 1, "EELS")
        self.assertEqual((coords["E"].unit, info["calibrated"]), ("ch", False))


class NpyHeaderTests(unittest.TestCase):
    def test_malformed_headers_raise_value_error(self):
        headers = {
            "bool dimension": "{'descr': '<f4', 'fortran_order': False, 'shape': (True, 4), }",
            "deeply nested": "{'descr': '<f4', 'fortran_order': False, 'shape': " + "(" * 4000 + ")" * 4000 + ", }",
            "long unary chain": "{'descr': '<f4', 'fortran_order': False, 'shape': (" + "-" * 9000 + "1,), }",
        }
        for name, header in headers.items():
            with self.subTest(name), self.assertRaises(ValueError):
                read_npy_header(io.BytesIO(raw_npy(header)))
        buffer = io.BytesIO()
        np.save(buffer, np.ones((2, 3), np.float32))
        buffer.seek(0)
        self.assertEqual(read_npy_header(buffer), ((2, 3), np.dtype("<f4")))


class IngestCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        np.save(self.root / "eels.npy", np.ones((2, 3, 8), np.float32))

    def ingest(self, meta):
        (self.root / "eels.json").write_text(json.dumps(meta))
        item = PairedAcquisitionItem("k", "Sequence", "1", "EELS", self.root / "eels.npy", self.root / "eels.json")
        return _compute_ingest(None, {}, {"paired_item": item})

    def test_zero_scale_is_rejected_at_import(self):
        with self.assertRaisesRegex(ValueError, "E 轴标尺 scale 为 0"):
            self.ingest({"dimensional_calibrations": [NM, NM, {**EV, "scale": 0.}]})

    def test_spatial_calibration_alone_still_warns_about_the_energy_axis(self):
        packet = self.ingest({"dimensional_calibrations": [NM, NM, {"offset": 0., "scale": 1., "units": ""}]})
        self.assertEqual(packet.coords["E"].unit, "ch")
        self.assertTrue(any("能量轴没有 eV/meV 标尺" in text for text in packet.warnings), packet.warnings)
        packet = self.ingest({"dimensional_calibrations": [NM, NM, EV]})
        self.assertEqual(packet.warnings, [])


if __name__ == "__main__":
    unittest.main()
