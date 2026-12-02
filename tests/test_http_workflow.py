"""Actual local HTTP roundtrips against isolated synthetic demo data; no httpx/TestClient dependency."""
from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from pptx import Presentation
import uvicorn

from workbench.demo_data import ensure_demo_datasets
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import scan_synchronized_directory


class WorkflowHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import-time seed saving must never touch a human recipe, including on a fresh checkout.
        with patch("workbench.engine.WorkbenchEngine.save_recipe"):
            cls.module = importlib.import_module("workbench.server")
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        data = ensure_demo_datasets(root / "sample_data")
        cls.engine = WorkbenchEngine(root)
        cls.engine.set_dataset(scan_synchronized_directory(data)[0])
        cls.overrides = patch.multiple(cls.module, engine=cls.engine, DATA_DIR=data, ROOT_DIR=root)
        cls.overrides.start()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        cls.server = uvicorn.Server(uvicorn.Config(cls.module.app, log_level="error"))
        cls.thread = threading.Thread(target=cls.server.run, kwargs={"sockets": [sock]}, daemon=True)
        cls.thread.start()
        deadline = time.monotonic() + 10
        while not cls.server.started:
            if not cls.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("测试 HTTP 服务未启动")
            time.sleep(0.02)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=10)
        cls.overrides.stop()
        cls.tmp.cleanup()

    def request(self, path, body=None, method=None, binary=False):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(self.origin + path, data=data, method=method,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=60) as response:
            payload = response.read()
            return payload if binary else json.loads(payload)

    def test_alignment_reference_vacuum_default_manual_auto_and_real_exports(self):
        recipe = self.engine.export_recipe_dict()
        original = self.engine.active_dataset
        try:
            folder = self.module.DATA_DIR
            e = np.arange(-100., 101.)
            vacuum = 5000 * np.exp(-.5 * (e / 3) ** 2)
            science = vacuum * 1.6 + 30 * np.exp(-.5 * ((e - 60) / 2) ** 2)
            for acq, values, offset in [(810, np.arange(len(e)) + 30., 500.),
                                         (811, vacuum, -100.), (812, science, -100.), (813, vacuum, -100.)]:
                stem = folder / f"Sequence Synchronized EELS {acq}"
                np.save(str(stem) + ".npy", values)
                Path(str(stem) + ".json").write_text(json.dumps({"spatial_calibrations": [
                    {"offset": offset, "scale": 1., "units": "meV"}]}))
            items = {item.acq_id: item for item in scan_synchronized_directory(folder)}
            self.request("/api/recipes/load", {"recipe": {"nodes": [
                {"node_id": "main", "block_id": "ingest_synchronized", "parent_id": None}]}})
            self.request("/api/select-dataset", {"node_id": "main", "group_key": items["810"].group_key})
            catalog = self.request("/api/root-catalog")["blocks"]
            self.assertIn("ingest_zlp_reference", [b["block_id"] for b in catalog])
            ref = self.request("/api/roots", {"block_id": "ingest_zlp_reference", "group_key": items["811"].group_key})["added_node_id"]
            pending = self.request("/api/nodes", {"parent_id": "main", "block_id": "zlp_energy_align"})
            align = pending["added_node_id"]
            self.assertTrue(next(n for n in pending["state"]["nodes"] if n["node_id"] == align)["unavailable"])
            applied = self.request(f"/api/nodes/{align}/params", {"params": {"ref_node_id": ref}}, method="PATCH")["state"]
            aligned = next(n for n in applied["nodes"] if n["node_id"] == align)
            self.assertFalse(aligned["unavailable"])
            self.assertIn(ref, aligned["input_ids"])
            with self.assertRaises(HTTPError) as error:
                self.request("/api/nodes", {"parent_id": ref, "block_id": "zlp_toolbox_pearson"})
            self.assertEqual(error.exception.code, 400); error.exception.close()
            self.request("/api/select-dataset", {"node_id": "main", "group_key": items["812"].group_key})
            vac_root = self.request("/api/roots", {"block_id": "ingest_synchronized", "group_key": items["813"].group_key})["added_node_id"]
            added = self.request("/api/nodes", {"parent_id": "main", "block_id": "zlp_vacuum",
                                               "params": {"vacuum_dataset_key": items["813"].group_key}})
            vid = added["added_node_id"]
            node = next(n for n in added["state"]["nodes"] if n["node_id"] == vid)
            self.assertFalse(node["unavailable"])
            self.assertEqual(node["window_editor"]["primary"], [[-30., 30.]])
            self.assertEqual(node["params_values"]["window_mode"], "default")
            self.assertTrue(node["figures"][0]["data_url"].startswith("data:image/png;base64,"))
            modified = self.request(f"/api/nodes/{vid}/params", {"params": {
                "primary_windows": "-30..-10, 10..30", "window_mode": "manual", "show_fit": True}}, method="PATCH")["state"]
            node = next(n for n in modified["nodes"] if n["node_id"] == vid)
            self.assertEqual(node["window_editor"]["primary"], [[-30., -10.], [10., 30.]])
            self.assertTrue(any(f["slot_id"] == "zlp_toolbox_fit" for f in node["figures"]))
            automatic = self.request(f"/api/nodes/{vid}/params", {"params": {
                "window_mode": "auto", "primary_windows": "", "alternate_windows": "",
                "vacuum_mode": "voigt", "ref_node_id": vac_root}}, method="PATCH")["state"]
            node = next(n for n in automatic["nodes"] if n["node_id"] == vid)
            self.assertFalse(node["unavailable"])
            self.assertEqual(len(node["window_editor"]["first_derivative"]), len(e))
            self.assertEqual(len(node["window_editor"]["second_derivative"]), len(e))
            self.assertIn("periodic", self.engine.cached_packets[vid].meta["toolbox_zlp"]["template"]["fft"]["boundary_policy"])
            self.request("/api/nodes", {"parent_id": vid, "block_id": "export_sink",
                                      "params": {"formats": ["png", "svg", "html", "pptx"],
                                      "figure_keys": [f"{vid}::zlp_toolbox_residual"]}})
            archive = self.request("/api/play", {}, binary=True)
            with zipfile.ZipFile(io.BytesIO(archive)) as zf:
                for suffix in (".png", ".svg", ".html", ".pptx"):
                    self.assertTrue(any(name.endswith(suffix) for name in zf.namelist()))
                exported = json.loads(zf.read("pipeline.workflow.json"))
                vacuum_node = next(n for n in exported["nodes"] if n["node_id"] == vid)
                self.assertEqual(vacuum_node["params"]["vacuum_mode"], "voigt")
                self.assertEqual(vacuum_node["params"]["ref_node_id"], vac_root)
                self.assertIn("padding", zf.read("outputs.json").decode())
            self.assertFalse(list(Path(self.tmp.name).rglob("*.workflow.json")))
        finally:
            # Restore the shared HTTP fixture, not any project/live user session.
            self.engine.set_dataset(original)
            self.engine.load_recipe_dict(recipe)

    def test_upload_is_idempotent_and_never_overwrites_different_existing_input(self):
        path = self.module.DATA_DIR / "Sequence Synchronized EELS 131.json"
        before = path.read_bytes()
        def upload(content):
            boundary = "eels-test-synthetic-boundary"
            body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{path.name}\"\r\n"
                    "Content-Type: application/json\r\n\r\n").encode() + content + f"\r\n--{boundary}--\r\n".encode()
            request = Request(self.origin + "/api/upload-files", data=body,
                              headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            with urlopen(request, timeout=30) as response:
                return json.loads(response.read())
        self.assertIn(path.name, upload(before)["saved"])
        with self.assertRaises(HTTPError) as error:
            upload(b'{"different":true}')
        self.assertEqual(error.exception.code, 409)
        self.assertIn("未覆盖", error.exception.read().decode())
        error.exception.close()
        self.assertEqual(path.read_bytes(), before)

    def test_independent_source_root_selection_comparison_and_export_provenance(self):
        recipe = self.engine.export_recipe_dict()
        try:
            catalog = self.request("/api/root-catalog")["blocks"]
            self.assertIn("ingest_synchronized", [b["block_id"] for b in catalog if b["is_root"] and b["compatible"]])
            boot = self.request("/api/bootstrap")
            primary = next(n for n in boot["state"]["nodes"] if n["is_root"])
            previous = self.engine.cached_packets[primary["node_id"]]
            other = next(d for d in boot["datasets"] if d["modality"] == "EELS" and d["group_key"] != boot["state"]["active_dataset"]["group_key"])
            added = self.request("/api/roots", {"block_id": "ingest_synchronized"})
            extra_id = added["added_node_id"]
            extra = next(n for n in added["state"]["nodes"] if n["node_id"] == extra_id)
            self.assertIsNone(extra["parent_id"])
            self.assertTrue(extra["can_delete"])
            selected = self.request("/api/select-dataset", {"node_id": extra_id, "group_key": other["group_key"]})["state"]
            self.assertIs(self.engine.cached_packets[primary["node_id"]], previous)
            self.assertEqual(next(n for n in selected["nodes"] if n["node_id"] == extra_id)["dataset"]["group_key"], other["group_key"])
            with self.assertRaises(HTTPError) as error:
                self.request("/api/roots", {"block_id": "eels_spatial_integrate"})
            self.assertEqual(error.exception.code, 400)
            error.exception.close()
            integral = self.request("/api/nodes", {"parent_id": extra_id, "block_id": "eels_spatial_integrate"})["added_node_id"]
            main_integral = next(n for n in selected["nodes"] if n["block_id"] == "eels_spatial_integrate")["node_id"]
            comp = self.request("/api/nodes", {"parent_id": main_integral, "block_id": "cross_branch_compare",
                                                "params": {"ref_node_ids": [integral]}})["added_node_id"]
            self.request("/api/nodes", {"parent_id": comp, "block_id": "export_sink",
                                        "params": {"formats": ["png"], "figure_keys": [f"{comp}::cross_branch_overlay"]}})
            archive = self.request("/api/play", {}, binary=True)
            with zipfile.ZipFile(io.BytesIO(archive)) as zf:
                provenance = json.loads(zf.read("outputs.json"))[0]["samples"][0]["root_datasets"]
                self.assertEqual(provenance[extra_id]["group_key"], other["group_key"])
                self.assertEqual(provenance[primary["node_id"]]["group_key"], boot["state"]["active_dataset"]["group_key"])
            removed = self.request(f"/api/nodes/{extra_id}", method="DELETE")["state"]
            self.assertNotIn(comp, [n["node_id"] for n in removed["nodes"]])
            self.assertIn(primary["node_id"], [n["node_id"] for n in removed["nodes"]])
            self.assertFalse(list(Path(self.tmp.name).rglob("*.workflow.json")))
        finally:
            self.engine.load_recipe_dict(recipe)

    def test_real_add_axis_multiselect_multihead_play_ppt_and_images(self):
        boot = self.request("/api/bootstrap")
        self.assertEqual(boot["categories"]["zlp"]["label"], "背底扣除")
        self.assertEqual(boot["categories"]["physics"]["label"], "物理量计算")
        nodes = boot["state"]["nodes"]
        areas = [node for node in nodes if node["block_id"] == "partition_area"]
        self.assertEqual(len(areas), 3)
        root = next(node for node in nodes if node["is_root"])
        self.assertEqual(len(root["figures"]), 2)
        align = next(n for n in nodes if n["block_id"] == "haadf_row_align")
        self.assertEqual(align["params_values"]["align_dim"], "x")
        self.assertEqual([o["value"] for o in align["params_schema"][0]["options"]], ["y", "x"])
        x_images = [f["data_url"] for f in align["figures"]]
        y_state = self.request(f"/api/nodes/{align['node_id']}/params", {"params": {"align_dim": "y"}}, method="PATCH")["state"]
        y_node = next(n for n in y_state["nodes"] if n["node_id"] == align["node_id"])
        self.assertEqual(y_node["metrics"]["对齐维度"], "y")
        self.assertNotEqual([f["data_url"] for f in y_node["figures"]], x_images)
        x_state = self.request(f"/api/nodes/{align['node_id']}/params", {"params": {"align_dim": "x"}}, method="PATCH")["state"]
        restored = next(n for n in x_state["nodes"] if n["node_id"] == align["node_id"])
        self.assertEqual([f["data_url"] for f in restored["figures"]], x_images)
        self.assertEqual([f["slot_id"] for f in restored["figures"]], ["aligned_haadf_clean", "haadf_shift_trace"])
        catalog = self.request(f"/api/catalog/{areas[0]['node_id']}")
        groups = {block["block_id"]: (block["category"], block["category_label"]) for block in catalog["blocks"]}
        self.assertEqual(groups["pearson_background"], ("zlp", "背底扣除"))
        for bid in ("zlp_toolbox_pearson", "zlp_exppoly2", "zlp_exppoly3", "zlp_exppoly4", "zlp_power", "zlp_exp2"):
            self.assertEqual(groups[bid], ("zlp", "背底扣除"))
        self.assertEqual(groups["fourier_kk_transform"], ("physics", "物理量计算"))
        self.assertEqual(groups["powerlaw_background"], ("spectral", "背底扣除"))
        self.assertNotIn("export_sink", [block["block_id"] for block in catalog["blocks"]])
        self.assertEqual(boot["categories"]["zlp"]["group"], "background")
        self.assertEqual(boot["categories"]["zlp"]["section"], "零峰")
        self.assertEqual(boot["categories"]["spectral"]["section"], "远端")
        for category in ("geometry", "integrate", "partition"):
            self.assertEqual(boot["categories"][category]["label"], "图像处理")
        self.assertNotIn("partition_area", [block["block_id"] for block in catalog["blocks"]])
        added = self.request("/api/nodes", {"parent_id": areas[0]["node_id"], "block_id": "eels_spatial_integrate"})
        nid = added["added_node_id"]
        changed = self.request(f"/api/nodes/{nid}/params", {"params": {"axes": ["x", "E"]}}, method="PATCH")
        result = next(n for n in changed["state"]["nodes"] if n["node_id"] == nid)
        self.assertEqual(result["axes"], ["y"])
        self.assertEqual([o["label"] for o in result["params_schema"][0]["options"]], ["y", "x", "E"])
        compare = self.request("/api/nodes", {"parent_id": areas[0]["node_id"], "block_id": "cross_branch_compare",
                                             "params": {"ref_node_ids": [a["node_id"] for a in areas[1:]]}})
        comp_id = compare["added_node_id"]
        comp = next(n for n in compare["state"]["nodes"] if n["node_id"] == comp_id)
        self.assertEqual(len(comp["input_ids"]), 3)
        sink = self.request("/api/endpoints", {"params": {"formats": ["pptx", "png"], "figure_keys": [f"{comp_id}::cross_branch_overlay"]}})
        terminal = next(n for n in sink["state"]["nodes"] if n["node_id"] == sink["added_node_id"])
        self.assertTrue(terminal["is_endpoint"])
        self.assertEqual(set(terminal["input_ids"]), {n["node_id"] for n in sink["state"]["nodes"] if not n["is_endpoint"]})
        self.assertFalse(self.request(f"/api/catalog/{sink['added_node_id']}")["blocks"])
        archive = self.request("/api/play", {}, binary=True)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            decks = [name for name in zf.namelist() if name.endswith(".pptx")]
            self.assertEqual(len(decks), 1)
            self.assertEqual(len(Presentation(io.BytesIO(zf.read(decks[0]))).slides), 1)
            self.assertEqual(len([name for name in zf.namelist() if name.endswith(".png")]), 1)
        self.assertFalse(list(Path(self.tmp.name).rglob("*.workflow.json")))
        before = self.request("/api/bootstrap")["state"]
        with self.assertRaises(HTTPError) as raised:
            self.request(f"/api/nodes/{comp_id}/params", {"params": {"ref_node_ids": [comp_id]}}, method="PATCH")
        self.assertEqual(raised.exception.code, 400)
        raised.exception.close()
        self.assertEqual(self.request("/api/bootstrap")["state"], before)
        inserted = self.request("/api/edges/insert", {"parent_id": areas[1]["node_id"], "child_id": comp_id,
                                                    "edge_kind": "reference", "block_id": "eels_spatial_integrate"})
        insert_id = inserted["added_node_id"]
        updated = next(n for n in inserted["state"]["nodes"] if n["node_id"] == comp_id)
        self.assertIn(insert_id, updated["input_ids"])
        self.assertNotIn(areas[1]["node_id"], updated["input_ids"])
        partition = next(n for n in nodes if n["block_id"] == "auto_partition")
        count_spec = next(p for p in partition["params_schema"] if p["name"] == "n_regions")
        self.assertEqual((count_spec["kind"], count_spec["min_val"], count_spec["max_val"], count_spec["step"]), ("number", 2, 5, 1))
        changed = self.request(f"/api/nodes/{partition['node_id']}/params", {"params": {"n_regions": 2}}, method="PATCH")
        extra = next(n for n in changed["state"]["nodes"] if n["node_id"] == areas[2]["node_id"])
        self.assertTrue(extra["can_delete"])
        deleted = self.request(f"/api/nodes/{extra['node_id']}", method="DELETE")["state"]
        self.assertNotIn(extra["node_id"], [n["node_id"] for n in deleted["nodes"]])
        # Global endpoints now survive producer deletion. Keep the authored stale
        # selection visible, reject an empty output, then explicitly choose a survivor.
        saved_terminal = next(n for n in deleted["nodes"] if n["node_id"] == sink["added_node_id"])
        self.assertEqual(saved_terminal["params_values"]["figure_keys"], [f"{comp_id}::cross_branch_overlay"])
        with self.assertRaises(HTTPError) as empty:
            self.request("/api/play", {}, binary=True)
        self.assertEqual(empty.exception.code, 400)
        self.assertIn("没有可用图件", empty.exception.read().decode())
        empty.exception.close()
        self.request(f"/api/nodes/{sink['added_node_id']}/params", {"params": {
            "figure_keys": [f"{root['node_id']}::{root['figures'][0]['slot_id']}"]}}, method="PATCH")
        # Route/export contract on a small pooled synthetic spectrum, not physical ZLP validation.
        pooled = self.request("/api/nodes", {"parent_id": root["node_id"], "block_id": "eels_spatial_integrate"})["added_node_id"]
        draft = self.request("/api/nodes", {"parent_id": pooled, "block_id": "zlp_exppoly2"})
        zlp = draft["added_node_id"]
        view = next(n for n in draft["state"]["nodes"] if n["node_id"] == zlp)
        self.assertTrue(view["unavailable"])
        self.assertEqual(view["figures"], [])
        self.assertTrue(any(p["advanced"] for p in view["params_schema"]))
        configured = self.request(f"/api/nodes/{zlp}/params", {"params": {
            "primary_windows": "[[408000,430000],[540000,550000]]",
            "alternate_windows": "[[600000,610000]]"}}, method="PATCH")["state"]
        view = next(n for n in configured["nodes"] if n["node_id"] == zlp)
        self.assertFalse(view["unavailable"])
        self.assertEqual(view["status"], "needs_review")  # deliberately unsupported alternate window
        self.assertIn("替代拟合", view["status_reason"])
        self.assertEqual(view["figures"][0]["slot_id"], "zlp_toolbox_residual")
        self.request("/api/nodes", {"parent_id": zlp, "block_id": "export_sink",
                                   "params": {"formats": ["pptx", "png", "svg", "html"],
                                              "figure_keys": [f"{zlp}::zlp_toolbox_residual"]}})
        archive = self.request("/api/play", {}, binary=True)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            for extension in (".pptx", ".png", ".svg", ".html"):
                self.assertTrue(any(name.endswith(extension) for name in zf.namelist()))
            self.assertIn("替代拟合", zf.read("outputs.json").decode())
            recipe = json.loads(zf.read("pipeline.workflow.json"))
            node = next(n for n in recipe["nodes"] if n["node_id"] == zlp)
            self.assertEqual(node["block_id"], "zlp_exppoly2")
            self.assertEqual(node["params"]["alternate_windows"], "[[600000,610000]]")
        self.assertFalse(list(Path(self.tmp.name).rglob("*.workflow.json")))



if __name__ == "__main__":
    unittest.main(verbosity=2)
