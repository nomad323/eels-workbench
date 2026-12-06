"""Ingest `rows` selection: supported forms select rows; anything else fails loudly, never "all rows".

Temporary synthetic files only.
"""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.blocks.ingest_blocks import _compute_ingest
from workbench.kernels.npy_io import PairedAcquisitionItem

Y = {"offset": 10., "scale": 2., "units": "nm"}
X = {"offset": 0., "scale": .25, "units": "nm"}
EV = {"offset": -2., "scale": .5, "units": "eV"}


class RowsSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        np.save(root / "eels.npy", np.arange(6 * 3 * 8, dtype=np.float32).reshape(6, 3, 8))
        (root / "eels.json").write_text(json.dumps({"dimensional_calibrations": [Y, X, EV]}))
        np.save(root / "haadf.npy", np.arange(6 * 3, dtype=np.float32).reshape(6, 3))
        (root / "haadf.json").write_text(json.dumps({"dimensional_calibrations": [Y, X]}))
        self.item = PairedAcquisitionItem("k", "Sequence", "1", "EELS", root / "eels.npy", root / "eels.json",
                                          root / "haadf.npy", root / "haadf.json")

    def ingest(self, rows):
        return _compute_ingest(None, {"rows": rows}, {"paired_item": self.item})

    def test_supported_forms_are_unchanged(self):
        cases = {"all": range(6), "*": range(6), "": range(6), "first": [0], "2:5": [2, 3, 4],
                 ":2": [0, 1], "4:": [4, 5], "0:99": range(6), "3": [3], "0, 2, 4": [0, 2, 4]}
        for rows, expected in cases.items():
            with self.subTest(rows=rows):
                packet = self.ingest(rows)
                self.assertEqual((packet.data[:, 0, 0] // 24).tolist(), list(expected))
                self.assertEqual((packet.haadf[:, 0] // 3).tolist(), list(expected))
        packet = self.ingest("2:5")
        self.assertEqual(packet.axis_values("y").tolist(), [14., 16., 18.])
        self.assertEqual(packet.meta["haadf_native_coordinates"][0]["offset"], 14.)

    def test_unparseable_rows_raise_instead_of_reading_all_rows(self):
        for rows in ("1-3", "abc", "0,x,2", "-1,2", "0 2", ",", "0:6:2", "a:3"):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, r"rows.*0:20.*0,2,4"):
                self.ingest(rows)

    def test_out_of_range_rows_do_not_fall_back_to_all_rows(self):
        for rows in ("99", "10:20"):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "所选行区间为空"):
                self.ingest(rows)


if __name__ == "__main__":
    unittest.main()
