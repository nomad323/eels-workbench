"""Real localhost API and lossless downloads for the synthetic frame-stack block."""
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
import uvicorn

from tests.test_frame_stack import zlp_packet
from workbench.blocks.ingest_blocks import _compute_ingest
from workbench.engine import WorkbenchEngine
from workbench.import_data import item_from_selection, resolve_import
from workbench.kernels.npy_io import scan_synchronized_directory


class FrameStackHTTPTests(unittest.TestCase):
    def test_catalog_add_replay_numeric_export_and_failed_update_over_real_http(self):
        with patch("workbench.engine.WorkbenchEngine.save_recipe"):
            module = importlib.import_module("workbench.server")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / "inputs"
            inputs.mkdir()
            pkt = zlp_packet(((0, 0), (-1, 1), (-2, 3)))
            for role, array, axes in (("EELS Image", pkt.data, pkt.axes),
                                      ("HAADF", pkt.haadf, ["t", "y", "x"])):
                stem = inputs / f"Sequence Synchronized {role} 779"
                np.save(str(stem) + ".npy", array)
                Path(str(stem) + ".json").write_text(json.dumps({"is_sequence": True,
                    "spatial_calibrations": [pkt.coords[a].to_dict() for a in axes]}), encoding="utf-8")
            engine = WorkbenchEngine(root, manual_execution=True)
            source = engine.add_root_block(item=scan_synchronized_directory(inputs)[0], apply_import=True)
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(module.app, log_level="error"))
            thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)

            def request(path, body=None, method=None, binary=False):
                data = json.dumps(body).encode() if body is not None else None
                req = Request(origin + path, data=data, method=method, headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=30) as response:
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                    payload = response.read()
                    return payload if binary else json.loads(payload)

            with patch.multiple(module, engine=engine, ROOT_DIR=root):
                try:
                    thread.start()
                    deadline = time.monotonic() + 10
                    while not server.started:
                        if not thread.is_alive() or time.monotonic() > deadline:
                            self.fail("synthetic HTTP service did not start")
                        time.sleep(.02)
                    catalog = request(f"/api/catalog/{source.node_id}")
                    self.assertNotIn("spatial_crop", {b["block_id"] for b in catalog["blocks"]})
                    block = next(b for b in catalog["blocks"] if b["block_id"] == "frame_stack")
                    self.assertTrue(block["compatible"])
                    self.assertEqual(block["title"], "叠谱")
                    self.assertEqual(block["category_group"], "image")
                    added = request("/api/nodes", {"parent_id": source.node_id, "block_id": "frame_stack",
                                                   "params": {"max_shift": 3, "trim_empty": False}})
                    nid = added["added_node_id"]
                    ui = next(n for n in added["state"]["nodes"] if n["node_id"] == nid)
                    self.assertTrue(ui['pending'])
                    self.assertNotIn(nid, engine.cached_results)
                    executed = request(f'/api/nodes/{nid}/execute', {})
                    ui = next(n for n in executed['state']['nodes'] if n['node_id'] == nid)
                    self.assertFalse(ui['pending'])
                    self.assertEqual(ui["axes"], ["y", "x", "q", "E"])
                    self.assertEqual(ui['shape'], [10, 13, 2, 65])
                    self.assertIs(ui['params_values']['align_zlp'], True)
                    self.assertEqual(ui["params_schema"][0]["max_val"], 2)
                    schema = {p['name']: p for p in ui['params_schema']}
                    self.assertIn('−1 自动', schema['max_shift']['label'])
                    for axis, options in (('x', ['free', 'right', 'left']), ('y', ['free', 'up', 'down'])):
                        name = f'{axis}_drift_direction'
                        drift = schema[name]
                        self.assertEqual((drift['kind'], drift['tier'], drift['default']), ('select', 'heavy', 'free'))
                        self.assertEqual([p['value'] for p in drift['options']], options)
                        self.assertEqual(ui['params_values'][name], 'free')
                    self.assertNotIn("trim_empty", ui["params_values"])
                    output = engine.cached_packets[nid]
                    figures = engine.cached_results[nid].figures
                    self.assertEqual(figures[0].data_arrays["data"].shape, (10, 13))
                    for figure in figures:
                        payload = request(f"/api/nodes/{nid}/figures/{figure.slot_id}/export?format=npy", binary=True)
                        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                            metadata = json.loads(archive.read(next(f for f in archive.namelist() if f.endswith(".json"))))
                            self.assertEqual(metadata["context"]["block_id"], "frame_stack")
                            self.assertEqual(metadata["context"]["packet_axes"], output.axes)
                            self.assertEqual(metadata["context"]["params"]["stack_mode"], "sum")
                            for key, array in figure.data_arrays.items():
                                actual = np.load(io.BytesIO(archive.read(metadata["arrays"][key]["npy_file"])), allow_pickle=False)
                                np.testing.assert_array_equal(actual, array)
                            self.assertIsNone(archive.testzip())
                    self.assertEqual({f['slot_id'] for f in ui['linked_figures']},{'linked_eels','linked_haadf'})
                    reused_dir = root / 'reuse'
                    reused_dir.mkdir()
                    for kind in ('EELS', 'HAADF'):
                        stem = f'叠谱-{kind}'
                        payload = request(f'/api/nodes/{nid}/figures/linked_{kind.lower()}/export?format=npy', binary=True)
                        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                            for ext in ('npy', 'json'):
                                name = f'{stem}.{ext}'
                                (reused_dir / name).write_bytes(archive.read(name))
                    selection = resolve_import(reused_dir, combination='paired',
                        files={'eels': '叠谱-EELS.npy', 'haadf': '叠谱-HAADF.npy'})
                    item = item_from_selection(reused_dir, selection)
                    reused = _compute_ingest(None, {}, {'paired_item': item})
                    self.assertEqual(reused.axes, ['y', 'x', 'q', 'E'])
                    self.assertNotIn('t', reused.coords)
                    self.assertEqual(reused.coords, output.coords)
                    for a in output.axes:
                        np.testing.assert_array_equal(reused.axis_values(a), output.axis_values(a))
                    np.testing.assert_array_equal(reused.data, output.data)
                    np.testing.assert_array_equal(reused.haadf, output.haadf)

                    # The previous export schema already contained the axis order,
                    # but its JSON did not contain the coordinates themselves.
                    metadata = json.loads(item.eels_json.read_text(encoding='utf-8'))
                    del metadata['description']['signal']
                    item.eels_json.write_text(json.dumps(metadata), encoding='utf-8')
                    legacy = _compute_ingest(None, {}, {'paired_item': item})
                    self.assertEqual(legacy.axes, ['y', 'x', 'q', 'E'])
                    self.assertEqual(legacy.coords['E'].unit, 'ch')
                    self.assertTrue(any('旧版导出 JSON' in warning for warning in legacy.warnings))
                    terminal = request('/api/endpoints', {})['added_node_id']
                    request(f'/api/nodes/{nid}/check-figure',{'slot_id':'linked_eels','checked':True,'target':'data'})
                    with patch.object(engine, '_evaluate', wraps=engine._evaluate) as evaluate:
                        payload = request('/api/play',{},binary=True)
                        self.assertEqual([c.args[0].node_id for c in evaluate.call_args_list], [source.node_id,nid,terminal])
                    self.assertTrue(all(not n['pending'] for n in request('/api/workflow/state')['state']['nodes']))
                    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                        field = next(name for name in archive.namelist() if name.endswith('_linked_eels.npy'))
                        np.testing.assert_array_equal(np.load(io.BytesIO(archive.read(field))),output.data)
                    before = engine.export_recipe_dict()
                    self.assertNotIn(nid, engine.cached_packets)  # terminal consumed the frame stack
                    request(f"/api/nodes/{nid}/params", {"params": {"reference_frame": 99}}, "PATCH")
                    self.assertNotIn(nid, engine.cached_packets)
                    failed = request(f'/api/nodes/{nid}/execute', {})
                    self.assertIn(nid, failed['update']['skipped'])
                    self.assertNotIn(nid, engine.cached_packets)
                    with self.assertRaises(HTTPError) as error:
                        request(f'/api/nodes/{nid}/execute', {})
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
                    request("/api/recipes/load", {"recipe": before})
                    self.assertNotIn(nid, engine.cached_packets)
                    request(f'/api/nodes/{nid}/execute', {})
                    np.testing.assert_array_equal(engine.cached_packets[nid].data, output.data)
                    request(f"/api/nodes/{nid}/params", {"params": {"stack_mode": "mean"}}, "PATCH")
                    request(f'/api/nodes/{nid}/execute', {})
                    np.testing.assert_allclose(engine.cached_packets[nid].data, output.data / 3, equal_nan=True)
                    constrained = request(f'/api/nodes/{nid}/params', {'params': {'spatial_align_axes': 'x'}}, 'PATCH')
                    ui = next(n for n in constrained['state']['nodes'] if n['node_id'] == nid)
                    self.assertEqual(next(p for p in ui['params_schema'] if p['name'] == 'y_drift_direction')['kind'], 'hidden')
                    request(f'/api/nodes/{nid}/params', {'params': {'spatial_align_axes': 'both',
                            'x_drift_direction': 'right', 'y_drift_direction': 'up'}}, 'PATCH')
                    recipe = engine.export_recipe_dict()
                    request("/api/recipes/load", {"recipe": recipe})
                    request(f"/api/nodes/{nid}/execute", {})
                    info = engine.cached_packets[nid].meta["frame_stack"]
                    self.assertEqual(info['x_drift_direction'], 'right')
                    self.assertEqual(info['y_drift_direction'], 'up')
                    np.testing.assert_array_equal(info['sample_shifts_px'], [[0, 0], [-1, 1], [-2, 3]])
                    np.testing.assert_allclose(engine.cached_packets[nid].data, output.data / 3, equal_nan=True)
                    after = request(f"/api/catalog/{nid}")
                    self.assertFalse(next(b for b in after["blocks"] if b["block_id"] == "frame_stack")["compatible"])
                    self.assertFalse(list(engine.recipes_dir.iterdir()))
                finally:
                    server.should_exit = True
                    thread.join(timeout=10)
                    sock.close()


if __name__ == "__main__":
    unittest.main()
