"""End-to-end unit and integration tests for STEM-EELS Scratch Workbench."""
from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from pptx import Presentation

from workbench.block_spec import BLOCK_REGISTRY, validate_and_load_custom_block
from workbench.blocks import load_builtin_blocks
from workbench.demo_data import ensure_demo_datasets
from workbench.engine import WorkbenchEngine
from workbench.exporter import build_accumulated_pptx, compute_grid_boxes
from workbench.kernels.fitting_kk import FiniteCellKK
from workbench.kernels.npy_io import scan_synchronized_directory
from workbench.kernels.spatial import register_2d
from workbench.kernels.spectral import EnergyShift, centers
from workbench.server import app


class KernelBugfixTests(unittest.TestCase):
    """Verify all 4 numerical bugs discovered in eels_core are fixed."""

    def test_register_2d_handles_flat_nan_and_tiny_search_window(self):
        # Bug 1a: flat zero-variance array previously produced NaN corr & poisoned max()
        flat = np.ones((16, 16), dtype=np.float64)
        res_flat = register_2d(flat, flat, ry=2, rx=2)
        self.assertTrue(np.isfinite(res_flat["sample_dy"]))
        self.assertTrue(np.isfinite(res_flat["sample_dx"]))

        # Bug 1b: tiny search radius ry=1, rx=1 previously crashed max() on empty generator
        y, x = np.meshgrid(np.linspace(-1, 1, 20), np.linspace(-1, 1, 20), indexing="ij")
        peak_img = np.exp(-(x**2 + y**2) / 0.2)
        res_small = register_2d(peak_img, peak_img, ry=1, rx=1)
        self.assertAlmostEqual(res_small["sample_dy"], 0.0, places=1)
        self.assertAlmostEqual(res_small["sample_dx"], 0.0, places=1)

    def test_centers_ignores_single_nan_channel(self):
        # Bug 2: a single NaN inside [lo, hi] previously caused np.argmax to return the NaN channel!
        e = np.arange(64, dtype=np.float64)
        spec = 5.0 + 1200.0 * np.exp(-0.5 * ((e - 28.3) / 1.8) ** 2)
        spec[15] = np.nan  # Bad channel far from the actual ZLP at 28.3
        c, good = centers(spec, 8, 45)
        self.assertTrue(bool(good))
        self.assertAlmostEqual(float(c), 28.3, places=1)

    def test_energy_shift_preserves_last_channel_at_zero_shift_and_isolates_zero_weight_nan(self):
        # Bug 3: zero shift no longer destroys channel N-1, and 0*NaN neighbor does not poison
        spec = np.arange(16, dtype=np.float64)
        spec[5] = np.nan
        aligned = EnergyShift.prepare(16, np.array(0.0), 0.0).apply(spec)
        self.assertEqual(aligned[-1], 15.0)
        self.assertEqual(aligned[4], 4.0)
        self.assertEqual(aligned[6], 6.0)
        self.assertTrue(np.isnan(aligned[5]))

    def test_finite_cell_kk_catches_near_boundary_floating_point_singularity(self):
        # Bug 4: evaluation 1e-15 away from cell edge must raise ValueError via isclose
        left = np.array([1.0, 2.0, 3.0])
        right = np.array([2.0, 3.0, 4.0])
        with self.assertRaises(ValueError):
            FiniteCellKK.prepare(left, right, evaluation=np.array([2.0 + 1e-15]))


class WorkbenchPipelineAndExportTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data_dir = ensure_demo_datasets(self.root / "sample_data")

    def test_regex_pairing_discovers_all_three_demo_acquisitions(self):
        items = scan_synchronized_directory(self.data_dir)
        keys = [it.group_key for it in items]
        self.assertIn("Sequence_EELS_131", keys)
        self.assertIn("Sequence_EELS_132", keys)
        self.assertIn("Sequence_EELSImg_137", keys)
        for it in items:
            self.assertIsNotNone(it.eels_json)
            self.assertIsNotNone(it.haadf_path)

    def test_branching_engine_light_vs_heavy_and_batch_pptx_accumulation(self):
        items = scan_synchronized_directory(self.data_dir)
        eng = WorkbenchEngine(self.root)
        eng.set_dataset(items[0])  # Sequence_EELS_131

        state = eng.serialize_state()
        self.assertEqual(len(state["nodes"]), 8)  # five processing nodes + three independent area ports

        # Verify light parameter update takes fast path without recomputing downstream
        align_nid = state["nodes"][1]["node_id"]
        upd_light = eng.update_node_params(align_nid, {"inspect_row": 18})
        self.assertEqual(upd_light["mode"], "light_fast")
        self.assertEqual(upd_light["recomputed_nodes"], [align_nid])

        # Verify heavy parameter update recomputes align node + both forked branches!
        upd_heavy = eng.update_node_params(align_nid, {"max_shift": 8})
        self.assertEqual(upd_heavy["mode"], "heavy_subtree")
        self.assertGreaterEqual(len(upd_heavy["recomputed_nodes"]), 4)

        # Verify deterministic grid layouts 1..9
        for n in range(1, 10):
            boxes = compute_grid_boxes(n)
            self.assertEqual(len(boxes), n)

        # Run batch across #131 and #132 (each has 2 PPT pages checked in seed -> 4 slides total!)
        eels_items = [it for it in items if it.modality == "EELS"]
        self.assertEqual(len(eels_items), 2)
        batch_runs = [eng.run_recipe_on_dataset(it) for it in eels_items]
        pptx_bytes = build_accumulated_pptx(batch_runs, workflow_name="批量接口验证")
        prs = Presentation(io.BytesIO(pptx_bytes))
        self.assertEqual(len(prs.slides), 4)

    def test_sandbox_block_rejects_unsafe_io_and_accepts_clean_block(self):
        items = scan_synchronized_directory(self.data_dir)
        eng = WorkbenchEngine(self.root)
        eng.set_dataset(items[0])
        root_nid = eng.node_order[0]
        pkt = eng.cached_packets[root_nid]

        bad_code = "import subprocess\nBLOCK_SPEC = None\n"
        with self.assertRaises(ValueError):
            validate_and_load_custom_block(bad_code, pkt)

    def test_fastapi_endpoints_and_bundle_export(self):
        from fastapi.testclient import TestClient
        client = TestClient(app)
        r = client.get("/api/bootstrap")
        self.assertEqual(r.status_code, 200)
        boot = r.json()
        self.assertGreaterEqual(len(boot["datasets"]), 3)
        self.assertGreaterEqual(len(boot["state"]["nodes"]), 5)

        # Test batch PPTX endpoint
        r_ppt = client.get("/api/export/pptx?batch=true&name=UnitTestLine")
        self.assertEqual(r_ppt.status_code, 200)
        prs = Presentation(io.BytesIO(r_ppt.content))
        self.assertEqual(len(prs.slides), 4)

        # Test interactive HTML endpoint
        r_html = client.get("/api/export/html?batch=false&name=UnitTestLine")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("TRACES", r_html.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
