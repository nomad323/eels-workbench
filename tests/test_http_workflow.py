"""Actual local HTTP roundtrips against isolated synthetic demo data; no httpx/TestClient dependency."""
from __future__ import annotations

from base64 import b64decode
import importlib
import io
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import zipfile

import numpy as np
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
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
        cls.data_dir = data
        cls.engine = WorkbenchEngine(root)
        cls.engine.register_datasets(scan_synchronized_directory(data))
        cls.engine.set_dataset(scan_synchronized_directory(data)[0])
        cls.overrides = patch.multiple(cls.module, engine=cls.engine, ROOT_DIR=root)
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

    def test_replace_selected_roundtrip_preserves_graph_and_rejects_unsafe_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            graph = WorkbenchEngine(directory, manual_execution=True)
            source = next(iter(self.engine.datasets.values()))
            root = graph.add_root_block(item=source, apply_import=True).node_id
            current = graph.add_child_block(root, 'haadf_row_align').node_id
            child = graph.add_child_block(current, 'eels_spatial_integrate', {'register_members': False}).node_id
            graph.execute_subtree(child)
            with patch.object(self.module, 'engine', graph):
                with patch.object(graph, '_evaluate', side_effect=AssertionError('HTTP replacement must not compute')):
                    result = self.request(f'/api/nodes/{current}/replace', {'block_id':'spatial_pooling'})
                state = {node['node_id']: node for node in result['state']['nodes']}
                self.assertEqual(result['replaced_node_id'], current)
                self.assertEqual(set(state), {root, current, child})
                self.assertEqual(state[current]['block_id'], 'spatial_pooling')
                self.assertEqual(state[current]['parent_id'], root)
                self.assertEqual(state[child]['parent_id'], current)
                self.assertTrue(state[current]['pending'])
                self.assertEqual(state[current]['figures'], [])
                before = graph.export_recipe_dict()
                for nid, block in ((root, 'spatial_pooling'), (current, 'partition_area'), ('missing', 'spatial_pooling')):
                    with self.assertRaises(HTTPError) as error:
                        self.request(f'/api/nodes/{nid}/replace', {'block_id':block})
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
                    self.assertEqual(graph.export_recipe_dict(), before)
                update = self.request(f'/api/nodes/{child}/execute', {})['update']
                self.assertEqual(update['recomputed_nodes'], [current, child])  # reuse the unsealed import

    def test_initial_fit_preview_reads_trace_and_auto_candidates_without_executing(self):
        from workbench.fit_windows import resolve_windows

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            stem = folder / 'Sequence Synchronized EELS 853'
            e = np.arange(-70., 71.)
            data = np.arange(8., 14.).reshape(2, 3, 1) * np.exp(-e**2 / 400.)
            np.save(stem.with_suffix('.npy'), data)
            stem.with_suffix('.json').write_text(json.dumps({'spatial_calibrations': [
                {'offset': 0., 'scale': 1., 'units': 'px'}] * 2 + [{'offset': -70., 'scale': 1., 'units': 'meV'}]}))
            graph = WorkbenchEngine(directory, manual_execution=True)
            root = graph.add_root_block(item=scan_synchronized_directory(folder)[0], apply_import=True).node_id
            pkt = graph.cached_packets[root]
            with patch.object(self.module, 'engine', graph):
                added = self.request('/api/nodes', {'parent_id':root, 'block_id':'zlp_exppoly2', 'params':{'window_mode':'auto'}})
                fit = added['added_node_id']
                node = next(n for n in added['state']['nodes'] if n['node_id'] == fit)
                self.assertTrue(node['spectrum_preview'] and node['fit_waiting'] and node['fit_input_only'])
                self.assertFalse(node['can_export'])
                path = f'/api/nodes/{fit}'
                before = graph.export_recipe_dict()
                with patch.object(graph, '_evaluate', side_effect=AssertionError('preview cannot execute a node')):
                    raw = self.request(path + '/spectrum', {'x':1, 'y':0})
                    self.assertTrue(raw['fit_input_only'])
                    self.assertEqual(set(raw['curves']), {'原始谱'})
                    np.testing.assert_allclose(raw['curves']['原始谱'], data[0,1])
                    auto = self.request(path + '/fit-windows')['primary']
                    self.assertTrue(auto)
                    self.assertEqual(auto, resolve_windows(pkt, graph.nodes[fit].params)[0])
                    prefit = self.request(path + '/spectrum', {'indices':{'x':1, 'y':0}, 'primary_windows':auto})
                    self.assertTrue(prefit['preview_only'])
                    self.assertEqual(set(prefit['curves']), {'原始谱','拟合谱','残差'})
                self.assertNotIn(fit, graph.cached_packets)
                self.assertEqual(graph.export_recipe_dict(), before)
                response = self.request(path + '/execute', {})
                node = next(n for n in response['state']['nodes'] if n['node_id'] == fit)
                self.assertFalse(node['fit_waiting'] or node['fit_input_only'] or node['pending'])
                self.assertEqual(node['window_editor']['primary'], auto)

    def test_live_fit_pause_cancel_and_atomic_publication(self):
        from concurrent.futures import ThreadPoolExecutor
        from workbench.block_spec import BLOCK_REGISTRY
        from workbench.fit_jobs import fit_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            graph = WorkbenchEngine(directory, manual_execution=True)
            root = graph.add_root_block(item=next(iter(self.engine.datasets.values())), apply_import=True).node_id
            fit = graph.add_child_block(root, 'powerlaw_background', {'primary_windows': [[410000,425000]]}).node_id
            graph.execute_subtree(fit)
            path = f'/api/nodes/{fit}'
            definition = BLOCK_REGISTRY['powerlaw_background']
            original = definition.compute_fn
            with patch.object(self.module, 'engine', graph), ThreadPoolExecutor(1) as pool:
                for outcome, start in [('cancel', 411000), ('conflict', 412000), ('resume', 413000)]:
                    windows = [[start,425000]]
                    self.request(path + '/params', {'params': {'primary_windows': windows}}, 'PATCH')
                    published = graph.cached_results[fit]
                    entered, proceed = threading.Event(), threading.Event()
                    def gated(*args):
                        entered.set()
                        if not proceed.wait(5):
                            raise TimeoutError('test gate')
                        fit_checkpoint()
                        return original(*args)
                    token = self.request(path + '/fit-jobs', {})['token']
                    def control(action, seq):
                        self.request(f'{path}/fit-jobs/{token}', dict(action=action, sequence=seq))
                    with patch.object(definition, 'compute_fn', side_effect=gated) as compute:
                        task = pool.submit(self.request, path + '/execute', {'job': token})
                        try:
                            self.assertTrue(entered.wait(5))
                            control('pause', 2); proceed.set(); control('resume', 1)
                            preview = self.request(path + '/spectrum', {})
                            self.assertIn('indices', preview)
                            self.assertFalse(task.done())
                            self.assertIs(graph.cached_results[fit], published)
                            if outcome != 'resume':
                                self.request(path + '/params', {'params': {'primary_windows': [[414000,425000]]}}, 'PATCH')
                            control('cancel' if outcome == 'cancel' else 'resume', 3)
                            response = task.result(10)
                            self.assertEqual(compute.call_count, 1)
                            if outcome == 'resume':
                                self.assertEqual(response['update']['recomputed_nodes'], [fit])
                                self.assertEqual(graph.nodes[fit].published_params['primary_windows'], windows)
                            else:
                                self.assertEqual(response, {'cancelled' if outcome == 'cancel' else 'superseded': True})
                                self.assertIs(graph.cached_results[fit], published)
                                self.assertIn(fit, graph.dirty_nodes)
                        finally:
                            proceed.set(); control('cancel', 4)

    def test_open_ended_play_then_manual_replay_and_release_over_http(self):
        with tempfile.TemporaryDirectory() as directory:
            g = WorkbenchEngine(directory, manual_execution=True)
            root = g.add_root_block(item=next(iter(self.engine.datasets.values())), apply_import=True).node_id
            leaf = g.add_child_block(root, 'eels_spatial_integrate', {'register_members': False}).node_id
            g.toggle_figure_check(leaf,'integrated_eels_1d',True,target='data')
            with patch.object(self.module, 'engine', g):
                with zipfile.ZipFile(io.BytesIO(self.request('/api/play', {}, binary=True))) as z:
                    self.assertTrue(any(k.endswith('integrated_eels_1d.npy') for k in z.namelist()))
                self.assertTrue(g.nodes[leaf].released)
                self.assertEqual(self.request(f'/api/nodes/{leaf}/execute',{})['update']['recomputed_nodes'],[leaf])
                with self.assertRaises(HTTPError) as error:
                    self.request(f'/api/nodes/{root}/release', {})
                self.assertEqual(error.exception.code,400)
                error.exception.close()
                result = self.request(f'/api/nodes/{leaf}/release',{})['state']
                state = {n['node_id']:n for n in result['nodes']}
                self.assertFalse(state[root]['released'])
                self.assertTrue(state[leaf]['released'])
                self.assertFalse(state[leaf]['can_export'] or state[leaf]['can_release'])
                self.assertTrue(state[leaf]['figures'][0]['historical'])

    def test_zlp_window_editor_uses_unshifted_source_before_and_after_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for acq, n, peak, offset, scale in [(1, 100, 27, 4.8, -.01), (2, 121, 60, -1.2, .02)]:
                stem = folder / f'Sequence Synchronized EELS {acq}'
                np.save(stem.with_suffix('.npy'), 10 + 5000 * np.exp(-.5 * ((np.arange(n) - peak) / 3) ** 2))
                stem.with_suffix('.json').write_text(json.dumps({'spatial_calibrations': [
                    {'offset': offset, 'scale': scale, 'units': 'eV'}]}))
            main, ref = scan_synchronized_directory(folder)
            graph = WorkbenchEngine(folder, manual_execution=True)
            root = graph.add_root_block(item=main, apply_import=True).node_id
            source = graph.add_child_block(root, 'eels_image_clip', {}).node_id
            graph.execute_subtree(source)
            align = graph.add_child_block(source, 'zlp_energy_align', {}).node_id
            bound = graph.add_root_block('ingest_zlp_reference', ref, apply_import=True).node_id
            with patch.object(self.module, 'engine', graph):
                path = f'/api/nodes/{align}'
                def visibility(state):
                    node = next(n for n in state['nodes'] if n['node_id'] == align)
                    return node['geometry_editor'], {p['name'] for p in node['params_schema']
                        if p['kind'] != 'hidden' and 'search_' in p['name']}

                self.assertEqual(visibility(graph.serialize_state()), (True, {'search_lo_pct', 'search_hi_pct'}))
                before = graph.export_recipe_dict()
                guide = self.request(path + '/geometry-editor')
                self.assertTrue(guide['search_window'])
                self.assertFalse(guide['search_reference'])
                self.assertEqual(guide['grid'], [dict(axis='E', size=100, offset=4.8, scale=-.01, unit='eV')])
                self.assertEqual(np.argmax(guide['profile']), 27)
                self.assertEqual(graph.export_recipe_dict(), before)
                self.assertNotIn(align, graph.cached_packets)
                done = self.request(path + '/execute', {})
                self.assertEqual(done['update']['recomputed_nodes'], [align])
                self.assertNotIn(source, graph.cached_packets)
                self.assertEqual(self.request(path + '/geometry-editor'), guide)
                self.assertNotEqual(graph.cached_packets[align].coords['E'].offset, 4.8)
                staged = self.request(path + '/params', {'params': {'ref_node_id': bound}}, method='PATCH')
                self.assertEqual(staged['update']['recomputed_nodes'], [])
                self.assertEqual(visibility(staged['state']), (True, {'reference_search_lo_pct', 'reference_search_hi_pct'}))
                reference = self.request(path + '/geometry-editor')
                self.assertTrue(reference['search_reference'])
                self.assertEqual(reference['grid'][0]['offset'], -1.2)
                self.assertEqual(np.argmax(reference['profile']), 60)
                waiting = self.request(path + '/params', {'params': {'ref_node_id': '', 'alignment_mode': 'binding'}}, method='PATCH')
                self.assertEqual(visibility(waiting['state']), (False, set()))

    def test_active_editors_and_recipe_file_management_over_http(self):
        original = self.engine.export_recipe_dict()
        try:
            root = next(n['node_id'] for n in original['nodes'] if not n['parent_id'])
            self.request('/api/recipes/load', {'recipe': {'nodes': [
                {'node_id':root,'parent_id':None,'block_id':'ingest_synchronized'},
                {'node_id':'edges','parent_id':root,'block_id':'haadf_row_align'},
                {'node_id':'regions','parent_id':root,'block_id':'auto_partition','params':{
                    'method':'manual','one_direction':True,'cuts':[.5],'n_regions':2,'connected':False}}]}})
            with self.assertRaises(HTTPError) as error:
                self.request('/api/nodes/edges/geometry-editor')
            self.assertEqual(error.exception.code,400); error.exception.close()
            for slot in ('linked_haadf','linked_eels'):
                payload = self.request(f'/api/nodes/edges/figures/{slot}/export?format=npy',binary=True)
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    meta = json.loads(archive.read(next(n for n in archive.namelist() if n.endswith('.json'))))
                    actual = np.load(io.BytesIO(archive.read(meta['arrays']['data']['npy_file'])))
                    pkt = self.engine.cached_packets['edges']
                    np.testing.assert_array_equal(actual,pkt.data if slot=='linked_eels' else pkt.haadf)
            self.assertEqual(self.request('/api/nodes/regions/geometry-editor')['cuts'],[.5])
            fn=self.request('/api/recipes/save',{'name':'临时自动线'})['saved']
            self.request('/api/recipes/save',{'name':'临时自动线','overwrite':fn})
            with self.assertRaises(HTTPError) as error: self.request('/api/recipes/save',{'name':'临时自动线'})
            self.assertEqual(error.exception.code,400); error.exception.close()
            fn=self.request('/api/recipes/rename',{'filename':fn,'name':'临时改名'})['recipe_filename']
            self.assertEqual(self.request('/api/recipes/load',{'filename':fn})['state']['recipe_filename'],fn)
            self.assertIsNone(self.request('/api/recipes/delete',{'filename':fn})['recipe_filename'])
            self.assertFalse(list(self.engine.recipes_dir.glob('临时*.workflow.json')))
        finally:
            self.request('/api/recipes/load', {'recipe':original})

    def test_saved_recipe_preview_projects_the_graph_without_loading_or_computing(self):
        def node(nid, block, parent=None, **params):
            return {'node_id': nid, 'block_id': block, 'parent_id': parent, 'params': params}
        nodes = [
            node('source', 'ingest_synchronized', dataset_key='missing-source'),
            node('reference', 'ingest_zlp_reference', dataset_key='missing-reference'),
            node('partition', 'auto_partition', 'source'),
            node('area', 'partition_area', 'partition', area_index=2),
            node('alignment', 'haadf_row_align', 'source'),
            node('comparison', 'cross_branch_compare', 'area', ref_node_id='reference'),
            node('out', 'export_sink', 'source'),
        ]
        before = self.engine.export_recipe_dict(), self.engine.recipe_filename, self.engine._graph_revision
        filename = '待预览流程.workflow.json'
        url = '/api/recipes/preview?' + urlencode({'filename': filename})
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(self.engine, 'recipes_dir', Path(directory)),
              patch.object(self.engine, 'load_recipe_dict', side_effect=AssertionError('must not load')),
              patch.object(self.engine, 'execute_dirty', side_effect=AssertionError('must not execute'))):
            file = Path(directory, filename)
            saved = json.dumps({'name': '待预览流程', 'nodes': nodes}, ensure_ascii=False)
            file.write_text(saved, encoding='utf-8')
            preview = self.request(url)['nodes']
            self.assertEqual(file.read_text(encoding='utf-8'), saved)
            self.assertEqual(len(preview), len(nodes))
            by_id = {item['node_id']: item for item in preview}
            self.assertEqual(by_id['area']['title'], 'area 2')
            self.assertEqual(by_id['comparison']['input_ids'], ['area', 'reference'])
            self.assertEqual(set(by_id['out']['input_ids']), {'alignment', 'comparison'})
            self.assertEqual(set(by_id['source']), {'node_id', 'block_id', 'parent_id', 'title', 'color', 'input_ids'})

            nodes[-2]['params']['ref_node_id'] = 'comparison'
            file.write_text(json.dumps({'nodes': nodes}), encoding='utf-8')
            with self.assertRaises(HTTPError) as error:
                self.request(url)
            self.assertEqual(error.exception.code, 400)
            with error.exception as response:
                self.assertIn('循环引用', json.load(response)['detail'])
        self.assertEqual((self.engine.export_recipe_dict(), self.engine.recipe_filename, self.engine._graph_revision), before)

    def test_curve_view_serves_display_series_without_changing_exports(self):
        original = self.engine.export_recipe_dict()
        try:
            result = self.request('/api/recipes/load', {'recipe': {'nodes': [
                {'node_id':'source','parent_id':None,'block_id':'ingest_synchronized'},
                {'node_id':'nav','parent_id':'source','block_id':'haadf_row_align'}]}})
            figures = next(n for n in result['state']['nodes'] if n['node_id']=='nav')['figures']
            slot = next(f['slot_id'] for f in figures if f.get('has_curve_view'))
            fig = next(f for f in self.engine.cached_results['nav'].figures if f.slot_id == slot)
            url = f'/api/nodes/nav/figures/{slot}'
            recipe = self.engine.export_recipe_dict()
            curve = self.request(url + '/curve')
            np.testing.assert_array_equal(curve['x'], fig.data_arrays['display_x'])
            for series, desc in zip(curve['series'], fig.data_description['curves'], strict=True):
                self.assertEqual(series['label'], desc['label'])
                np.testing.assert_array_equal(np.array(series['y'], dtype=float), fig.data_arrays[desc['display']])
            self.assertEqual(curve['xlim'], fig.curve_view['xlim'])
            card = next(f for f in figures if f['slot_id'] == slot)
            self.assertEqual(card['curve_xlim'], curve['xlim'])
            self.assertEqual(card['curve_xlabel'], curve['x_label'])
            layout = card['curve_layout']
            self.assertEqual(layout, curve['layout'])
            w,h = layout['size']
            l,t,pw,ph = layout['frame']
            self.assertTrue(0 < l < l+pw <= w and 0 < t < t+ph <= h)
            image_slot = next(f['slot_id'] for f in figures if not f.get('has_curve_view'))
            with self.assertRaises(HTTPError) as error:
                self.request(f'/api/nodes/nav/figures/{image_slot}/curve')
            self.assertEqual(error.exception.code, 404); error.exception.close()
            self.assertEqual(self.request(url + '/export?format=png', binary=True), fig.png_bytes)
            self.assertEqual(recipe, self.engine.export_recipe_dict())
        finally:
            self.request('/api/recipes/load', {'recipe':original})

    def test_global_export_settings_independent_checks_and_single_images_over_http(self):
        recipe = self.engine.export_recipe_dict()
        try:
            self.request("/api/recipes/load", {"recipe": {"nodes": [
                {"node_id": "controls", "block_id": "ingest_synchronized", "parent_id": None}]}})
            figure = self.engine.cached_results["controls"].figures[0]
            slot = figure.slot_id
            before = self.engine.export_recipe_dict()
            for fmt, expected, content_type in (("png", figure.png_bytes, "image/png"),
                                                ("svg", figure.svg_bytes, "image/svg+xml")):
                with urlopen(self.origin + f"/api/nodes/controls/figures/{slot}/export?format={fmt}", timeout=60) as response:
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                    self.assertIn(content_type, response.headers["Content-Type"])
                    self.assertIn(f"EELS_Figure.{fmt}", response.headers["Content-Disposition"])
                    self.assertEqual(response.read(), expected)
            self.assertEqual(self.engine.export_recipe_dict(), before)
            for target in ("image", "data"):
                result = self.request("/api/nodes/controls/check-figure", {"slot_id": slot, "checked": True, "target": target})
            ui = next(n for n in result["state"]["nodes"] if n["node_id"] == "controls")["figures"][0]
            self.assertTrue(ui["image_checked"] and ui["data_checked"])
            self.assertFalse(ui["checked"])
            endpoint = self.request("/api/endpoints", {})["added_node_id"]
            with zipfile.ZipFile(io.BytesIO(self.request("/api/play", {}, binary=True))) as archive:
                self.assertTrue(any(f.endswith(".png") for f in archive.namelist()))
                self.assertTrue(any(f.endswith(".npy") for f in archive.namelist()))
                self.assertFalse(any(f.endswith(".pptx") for f in archive.namelist()))
            packet = self.engine.cached_packets["controls"]
            changed = self.request("/api/export/settings", {"image_format": "svg", "data_format": "mat"}, "PATCH")
            self.assertEqual(changed["state"]["export_settings"], {"image_format": "svg", "data_format": "mat"})
            self.assertIs(self.engine.cached_packets["controls"], packet)
            with zipfile.ZipFile(io.BytesIO(self.request("/api/play", {}, binary=True))) as archive:
                self.assertTrue(any(f.endswith(".svg") for f in archive.namelist()))
                self.assertTrue(any(f.endswith(".mat") for f in archive.namelist()))
                self.assertFalse(any(f.endswith((".png", ".npy", ".pptx")) for f in archive.namelist()))
            saved = self.engine.export_recipe_dict()
            for path, body in (("/api/export/settings", {"image_format": "invalid"}),
                               ("/api/nodes/controls/check-figure", {"slot_id": slot, "checked": True, "target": "invalid"})):
                with self.assertRaises(HTTPError) as error:
                    self.request(path, body, "PATCH" if path.endswith("settings") else "POST")
                self.assertEqual(error.exception.code, 400); error.exception.close()
            self.assertEqual(self.engine.export_recipe_dict(), saved)
            self.request("/api/recipes/load", {"recipe": saved})
            self.assertEqual(self.engine.export_recipe_dict(), saved)
            self.assertEqual(self.engine.nodes[endpoint].params["selection_mode"], "per_figure")
        finally:
            self.engine.load_recipe_dict(recipe)

    def test_single_figure_numeric_downloads_and_failures_are_atomic_over_http(self):
        from scipy.io import loadmat

        recipe = self.engine.export_recipe_dict()
        try:
            result = self.request("/api/recipes/load", {"recipe": {"nodes": [
                {"node_id": "data_export", "block_id": "ingest_synchronized", "parent_id": None}]}})
            node = next(n for n in result["state"]["nodes"] if n["node_id"] == "data_export")
            self.assertTrue(all(f["data_export_available"] for f in node["figures"]))
            figure = self.engine.cached_results["data_export"].figures[0]
            self.engine.nodes["data_export"].checked_figures.clear()
            before = self.engine.export_recipe_dict()
            url = f"/api/nodes/data_export/figures/{figure.slot_id}/export"
            directory = self.module.session_directory()
            for fmt in ("mat", "txt", "npy"):
                with urlopen(self.origin + url + "?format=" + fmt, timeout=60) as response:
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                    self.assertIn("application/zip", response.headers["Content-Type"])
                    self.assertEqual(response.headers["Content-Disposition"],
                                     "attachment; filename*=utf-8\x27\x27" + quote("同步采集配对导入-HAADF.zip"))
                    payload = response.read()
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    sidecars = [name for name in archive.namelist() if name.endswith(".json")]
                    self.assertEqual(len(sidecars), 1)
                    metadata = json.loads(archive.read(sidecars[0]))
                    self.assertEqual(metadata["context"]["workflow"], before)
                    self.assertEqual(metadata["slot_id"], figure.slot_id)
                    self.assertEqual(metadata["context"]["node_id"], "data_export")
                    self.assertEqual(set(metadata["arrays"]), set(figure.data_arrays))
                    self.assertIsNone(archive.testzip())
                    if fmt == "mat":
                        values = loadmat(io.BytesIO(archive.read(sidecars[0][:-5] + ".mat")))
                        for key, expected in figure.data_arrays.items():
                            np.testing.assert_array_equal(values[key].reshape(expected.shape), expected)
                    elif fmt == "npy":
                        for key, expected in figure.data_arrays.items():
                            values = np.load(io.BytesIO(archive.read(metadata["arrays"][key]["npy_file"])), allow_pickle=False)
                            np.testing.assert_array_equal(values, expected)
            for path, code in ((url + "?format=npz", 400),
                               ("/api/nodes/missing/figures/missing/export?format=npy", 404),
                               ("/api/nodes/data_export/figures/missing/export?format=mat", 404)):
                with self.assertRaises(HTTPError) as error:
                    self.request(path, binary=True)
                self.assertEqual(error.exception.code, code)
                error.exception.close()
            with patch.object(self.module, "build_figure_data_export", side_effect=OSError("synthetic disk failure")):
                with self.assertRaises(HTTPError) as error:
                    self.request(url, binary=True)
                self.assertEqual(error.exception.code, 400)
                error.exception.close()
            deadline = time.monotonic() + 2
            while list(directory.glob(".figure-*")) and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertFalse(list(directory.glob(".figure-*")))
            self.assertEqual(self.engine.export_recipe_dict(), before)
            self.assertFalse(list(self.engine.workspace_dir.glob("*.zip")))
        finally:
            self.engine.load_recipe_dict(recipe)

    def test_zlp_zip_npy_and_json_reimport_as_paired_signals_over_http(self):
        from workbench.kernels.npy_io import PairedAcquisitionItem

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            session = root / 'session'
            session.mkdir()
            graph = WorkbenchEngine(root)
            eels, haadf = root / 'input.npy', root / 'haadf.npy'
            eels_json, haadf_json = eels.with_suffix('.json'), haadf.with_suffix('.json')
            energy = np.arange(48) * .1 - 1.5
            shift = np.linspace(.1, .28, 12).reshape(2, 3, 2, 1)
            data = 1 + 2000 * np.exp(-((energy + shift) / .28) ** 2)
            np.save(eels, data)
            np.save(haadf, np.arange(6, dtype=np.uint16).reshape(2, 3))
            spatial = [{'scale': -.5, 'offset': 2, 'units': 'nm'}, {'scale': .25, 'offset': -1, 'units': 'nm'}]
            haadf_json.write_text(json.dumps({'dimensional_calibrations': spatial}), encoding='utf-8')
            eels_json.write_text(json.dumps({'dimensional_calibrations': spatial + [
                {'scale': .2, 'offset': -.2, 'units': '1/nm'}, {'scale': .1, 'offset': 8.5, 'units': 'eV'}]}),
                encoding='utf-8')
            item = PairedAcquisitionItem('test_zlp_exports', 'Acquire', '0', 'EELS Image', eels, eels_json, haadf, haadf_json)
            graph.register_datasets([item])
            graph.set_dataset(item)
            graph.load_recipe_dict({'nodes': [
                {'node_id': 'source', 'block_id': 'ingest_synchronized', 'parent_id': None},
                {'node_id': 'aligned', 'block_id': 'zlp_energy_align', 'parent_id': 'source'}]})
            aligned = graph.cached_packets['aligned']
            self.assertFalse(aligned.meta.get('unavailable'))
            self.assertTrue(np.all(graph.cached_packets['source'].axis_values('E') > 0))
            self.assertTrue(np.any(aligned.axis_values('E') < 0))
            files = {}
            with patch.multiple(self.module, engine=graph, DATA_DIR=session, IMPORT_QUEUE=None):
                for kind in ('EELS', 'HAADF'):
                    stem = 'ZLP_Align-' + kind
                    url = self.origin + f'/api/nodes/aligned/figures/linked_{kind.lower()}/export?format=npy'
                    with urlopen(url, timeout=30) as response:
                        self.assertEqual(response.headers['Content-Disposition'], f'attachment; filename="{stem}.zip"')
                        payload = response.read()
                    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                        # Only upload the two same-stem members, not auxiliary coordinate arrays.
                        for ext in ('npy', 'json'):
                            name = f'{stem}.{ext}'
                            upload_name = name if kind == 'EELS' else f'Detector reference.{ext}'
                            files[upload_name] = archive.read(name)
                files['Manually renamed calibration.json'] = files['Detector reference.json']

                boundary = 'workbench-paired-export-boundary'
                parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n'
                         f'Content-Type: application/octet-stream\r\n\r\n'.encode() + payload + b'\r\n'
                         for name, payload in files.items()]
                req = Request(self.origin + '/api/upload-files', data=b''.join(parts) + f'--{boundary}--\r\n'.encode(),
                              headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
                with urlopen(req, timeout=30) as response:
                    self.assertEqual(set(json.load(response)['saved']), set(files))

                selection = {'combination': 'paired', 'files': {'eels': 'ZLP_Align-EELS.npy', 'haadf': 'Detector reference.npy'},
                             'allow_uncalibrated': False}
                resolved = self.request('/api/imports/resolve', selection)
                self.assertTrue(resolved['complete'])
                self.assertEqual(resolved['files']['eels_json'], 'ZLP_Align-EELS.json')
                self.assertEqual(resolved['files']['haadf_json'], 'Detector reference.json')
                # Explicit roles also allow a deliberately renamed calibration file.
                selection['files']['haadf_json'] = 'Manually renamed calibration.json'
                applied = self.request('/api/imports/apply', selection)
                reused = graph.cached_packets[applied['node_id']]
                self.assertEqual(reused.axes, aligned.axes)
                self.assertEqual(reused.modality, 'EELS Image')
                self.assertEqual(reused.coords, aligned.coords)
                np.testing.assert_array_equal(reused.data, aligned.data)
                np.testing.assert_array_equal(reused.haadf, aligned.haadf)
                self.assertTrue(np.isnan(reused.data).any())  # non-wrapping alignment edges
                self.assertEqual(reused.meta['haadf_coordinates'], aligned.meta['haadf_coordinates'])
                linked = self.request(f"/api/nodes/{applied['node_id']}/spectrum", {'y': 1, 'x': 1})
                self.assertIsNotNone(linked['haadf'])
                self.assertIsNotNone(linked['eq_map'])
                self.assertFalse(reused.warnings)

    def test_local_spectrum_endpoint_and_absolute_background_windows(self):
        recipe = self.engine.export_recipe_dict()
        try:
            self.request("/api/recipes/load", {"recipe": {"nodes": [
                {"node_id": "local", "block_id": "ingest_synchronized", "parent_id": None}]}})
            pkt = self.engine.cached_packets["local"]
            point = {axis: 0 for axis in pkt.axes if axis not in ("E", "q")}
            result = self.request("/api/nodes/local/spectrum", point)
            self.assertEqual(result["indices"], point)
            self.assertTrue(result["haadf"]["data_url"].startswith("data:image/png;base64,"))
            np.testing.assert_allclose(result["curves"]["原始谱"], pkt.data[0, 0])
            factor = 1000. if pkt.coords["E"].unit == "eV" else 1.
            e = pkt.axis_values("E") * factor
            windows = [[float(e[20]), float(e[50])], [float(e[70]), float(e[100])]]
            added = self.request("/api/nodes", {"parent_id": "local", "block_id": "powerlaw_background",
                                                "params": {"primary_windows": windows}})
            nid = added["added_node_id"]
            node = next(n for n in added["state"]["nodes"] if n["node_id"] == nid)
            self.assertTrue(node["spectrum_preview"])
            self.assertEqual(node["window_editor"]["primary"], windows)
            self.assertNotIn("powerlaw_net_element_map", [f["slot_id"] for f in node["figures"]])
            preview = self.request(f"/api/nodes/{nid}/spectrum", point)
            self.assertEqual(set(preview["curves"]), {"原始谱", "拟合谱", "残差"})
            a, b, residual = (np.array(preview["curves"][key], dtype=float) for key in ("原始谱", "拟合谱", "残差"))
            np.testing.assert_allclose(a - b, residual, equal_nan=True)
            out = self.engine.cached_packets[nid]
            for slot, arrays in [('linked_fit', {'data': pkt.data, 'background': out.background}),
                                 ('linked_residual', {'data': out.data})]:
                payload = self.request(f'/api/nodes/{nid}/figures/{slot}/export?format=npy', binary=True)
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    sidecars = [name for name in archive.namelist() if name.endswith('.json')]
                    self.assertEqual(len(sidecars), 1)
                    meta = json.loads(archive.read(sidecars[0]))
                    self.assertEqual(meta['slot_id'], slot)
                    self.assertEqual(meta['context']['node_id'], nid)
                    for key, expected in arrays.items():
                        actual = np.load(io.BytesIO(archive.read(meta['arrays'][key]['npy_file'])))
                        np.testing.assert_array_equal(actual, expected)
            before = self.engine.export_recipe_dict()
            self.request(f"/api/nodes/{nid}/spectrum", {**point, "x": 1})
            self.assertEqual(self.engine.export_recipe_dict(), before)
            with self.assertRaises(HTTPError) as invalid:
                self.request(f"/api/nodes/{nid}/spectrum", {"x": -1})
            self.assertEqual(invalid.exception.code, 400)
            invalid.exception.close()
        finally:
            self.engine.load_recipe_dict(recipe)

    def test_4d_fit_overview_follows_haadf_but_numeric_exports_keep_the_field(self):
        from scipy.io import loadmat

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            e = 100. + np.arange(20)
            amplitudes = np.arange(1., 19.).reshape(2, 3, 3, 1)
            data = amplitudes * (e / 100.) ** -2
            data[...,17] += amplitudes[...,0]
            data[...,18] -= amplitudes[...,0]/2
            data[0, 2, 1, 0] = np.nan
            haadf = np.arange(6.).reshape(2, 3)
            stem = path / 'Acquire Synchronized EELS Image 42'
            np.save(stem.with_suffix('.npy'), data)
            stem.with_suffix('.json').write_text(json.dumps({'dimensional_calibrations': [
                {'units':'nm'}, {'units':'nm'}, {'units':'1/Å','scale':.2}, {'units':'eV','offset':100.}]}))
            np.save(path / 'Acquire Synchronized HAADF 42.npy', haadf)
            graph = WorkbenchEngine(path, manual_execution=True)
            item, = scan_synchronized_directory(path)
            root = graph.add_root_block(item=item, apply_import=True).node_id
            point = quote(json.dumps({'y':1,'x':0,'q':2}))
            eels_axes = ['y','x','q','E']

            def check_export(node, slot, axes, arrays):
                for fmt in ('npy','mat','txt'):
                    with self.subTest(format=fmt):
                        payload = self.request(f'/api/nodes/{node}/figures/{slot}/export?format={fmt}&indices={point}',binary=True)
                        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                            meta = json.loads(archive.read(next(n for n in archive.namelist() if n.endswith('.json'))))
                            self.assertEqual(meta['description']['signal']['axes'],axes)
                            if fmt != 'npy':
                                member = next(n for n in archive.namelist() if n.endswith('.'+fmt))
                                body = archive.read(member)
                            for name, expected in arrays.items():
                                info = meta['arrays'][name]
                                self.assertEqual(info['shape'],list(expected.shape))
                                if fmt == 'npy':
                                    actual = np.load(io.BytesIO(archive.read(info['npy_file'])))
                                elif fmt == 'mat':
                                    actual = loadmat(io.BytesIO(body))[name]
                                else:
                                    start = info['txt_data_start_line']
                                    lines = body.decode().splitlines()[start:start+info['txt_rows']]
                                    actual = np.loadtxt(lines,delimiter='\t').reshape(info['shape'])
                                np.testing.assert_array_equal(actual,expected)

            with patch.object(self.module,'engine',graph):
                # The import becomes ineligible for direct export after executing a successor.
                check_export(root,'linked_eels',eels_axes,{'data':data})
                fit = graph.add_child_block(root, 'powerlaw_background', {'primary_windows':[[102000,115000]],
                    'background_scope':'q_segments','background_q_ranges':[[0,2]]}).node_id
                waiting = self.request(f'/api/nodes/{fit}/spectrum', {'indices':{'y':0,'x':2,'q':0},'overview_key':None})
                self.assertIn('暂无正式拟合残差',waiting['eq_overview']['status'])
                self.assertNotIn('contrast',waiting['eq_overview'])
            self.assertFalse(graph.execute_subtree(fit)['skipped'])
            output = graph.cached_packets[fit]
            before = graph.export_recipe_dict()
            with patch.object(self.module,'engine',graph):
                endpoint = f'/api/nodes/{fit}/spectrum'
                first = self.request(endpoint, {'indices':{'y':0,'x':2,'q':0},'overview_key':None})
                key = first['overview_key']
                second = self.request(endpoint, {'indices':{'y':1,'x':0,'q':1},'overview_key':key})
                for response, (y,x) in [(first,(0,2)), (second,(1,0))]:
                    self.assertIsNotNone(response['haadf'])
                    guide = response['eq_overview']
                    self.assertEqual(guide['fixed'],{'y':y,'x':x})
                    self.assertEqual([axis['axis'] for axis in guide['grid']],['q','E'])
                    contrast = guide['contrast']
                    values = np.frombuffer(b64decode(contrast['values_f64le']),dtype='<f8').reshape(3,20)
                    np.testing.assert_array_equal(values[:2],output.data[y,x,:2])
                    self.assertTrue(np.isnan(values[2]).all(),'Raw q passthrough must not be painted as residual')
                    self.assertGreater(values[0,17],0)
                    self.assertLess(values[0,18],0)
                    self.assertEqual(len(b64decode(contrast['palette_rgba8'])),256*4)
                self.assertNotEqual(key, second['overview_key'])
                q_only = self.request(endpoint, {'indices':{'y':1,'x':0,'q':2},'overview_key':second['overview_key']})
                self.assertNotIn('eq_overview',q_only)
                self.assertEqual(q_only['overview_key'],second['overview_key'])
                for slot, axes, arrays in [
                    ('linked_fit',eels_axes,{'data':data,'background':output.background}),
                    ('linked_residual',eels_axes,{'data':output.data}),
                    ('linked_haadf',['y','x'],{'data':haadf}),
                ]:
                    with self.subTest(slot=slot):
                        check_export(fit,slot,axes,arrays)
                self.assertEqual(graph.export_recipe_dict(),before)
                self.assertIs(graph.cached_packets[fit],output)

    @unittest.skipUnless(os.getenv('EELS_TEST_LARGE_HTTP') == '1', 'opt-in multi-GiB Linux disk test')
    def test_reported_shape_over_real_multipart_and_pooling(self):
        """Run explicitly on Linux with >= 9 GiB free disk; never upload experimental data."""
        import resource
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            shape = (40, 100, 130, 1028)
            source = folder / 'Acquire Synchronized EELS Image 777.npy'
            companion = folder / 'Acquire Synchronized HAADF 777.npy'
            data = np.lib.format.open_memmap(source, mode='w+', shape=shape, dtype=np.float32)
            data[:2, :2, 0, 0] = [[1., 2.], [3., 4.]]
            data[1, 1, -1, -1] = np.inf
            del data
            np.save(companion, np.ones(shape[:2], dtype=np.uint16))
            boundary = 'workbench-full-size-synthetic'
            def header(path):
                return f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="case/{path.name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
            ending = f'--{boundary}--\r\n'.encode()
            files = (source, companion)
            def body():
                for path in files:
                    yield header(path)
                    with path.open('rb') as fp:
                        while chunk := fp.read(1 << 20):
                            yield chunk
                    yield b'\r\n'
                yield ending
            size = sum(len(header(p)) + p.stat().st_size + 2 for p in files) + len(ending)
            request = Request(self.origin + '/api/imports/upload-directory', data=body(), headers={
                'Content-Type': f'multipart/form-data; boundary={boundary}', 'Content-Length': str(size)})
            engine = WorkbenchEngine(folder)
            session = folder / 'session'; session.mkdir()
            with patch.multiple(self.module, DATA_DIR=session, IMPORT_QUEUE=None, engine=engine):
                # Limit private-data growth, not file mappings. A regression must
                # fail this test rather than ask the host OOM killer to intervene.
                soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
                line = next(s for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmData:'))
                cap = int(line.split()[1]) * 1024 + (512 << 20)
                resource.setrlimit(resource.RLIMIT_DATA, (min(soft, cap) if soft >= 0 else cap, hard))
                try:
                    with urlopen(request, timeout=180) as response:
                        queue = json.load(response)['queue']
                    root = self.request('/api/imports/apply', {'group_id': queue['groups'][0]['group_id']})['node_id']
                    added = self.request('/api/nodes', {'block_id': 'spatial_pooling', 'parent_id': root})
                    nid = added['added_node_id']
                    self.assertEqual(added['state']['nodes'][-1]['shape'], list(shape))
                    self.assertTrue(np.isnan(engine.cached_packets[nid].data[1, 1, -1, -1]))
                    updated = self.request('/api/nodes/' + nid + '/params', {'params': {'y_factor': 2, 'x_factor': 2}}, 'PATCH')
                    node = updated['state']['nodes'][-1]
                    self.assertEqual(node['shape'], [20, 50, 130, 1028])
                    self.assertEqual(node['figures'][0]['slot_id'], 'spatial_image')
                    self.assertEqual(engine.cached_packets[nid].data[0, 0, 0, 0], 10.)
                    self.assertEqual(engine.cached_packets[nid].haadf[0, 0], 4.)
                    self.assertTrue(np.isnan(engine.cached_packets[nid].data[0, 0, -1, -1]))
                    self.assertEqual(self.request('/api/bootstrap')['state']['nodes'][-1]['shape'], node['shape'])
                finally:
                    resource.setrlimit(resource.RLIMIT_DATA, (soft, hard))
                    engine.clear_session()

    def test_paired_pooling_disk_errors_rollback_and_download_cleanup_over_http(self):
        from workbench.kernels import large_arrays as storage
        from workbench.packet import DataPacket
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            engine = WorkbenchEngine(folder)
            eels = 'Acquire Synchronized EELS Image 777.npy'
            data = np.arange(4*6*3*10, dtype='f4').reshape(4, 6, 3, 10)
            data[0, 0, 1, 3] = np.inf
            np.save(folder / eels, data)
            np.save(folder / 'Acquire Synchronized HAADF 777.npy', np.ones((4, 6), dtype='u2'))
            with patch.multiple(self.module, DATA_DIR=folder, engine=engine, IMPORT_QUEUE=None), \
                    patch.object(storage, 'MAP_BYTES', 32), patch.object(storage, 'TILE_VALUES', 60):
                root = self.request('/api/imports/apply', {'anchor': eels})['node_id']
                add = {'parent_id': root, 'block_id': 'spatial_pooling'}
                with patch.object(DataPacket, 'claim_check_summary', side_effect=AssertionError('catalog rescanned source')):
                    self.assertEqual(self.request('/api/catalog/' + root)['upstream_claim_check']['shape'], list(data.shape))
                with patch.object(storage.shutil, 'disk_usage', side_effect=OSError('test-full')):
                    with self.assertRaises(HTTPError) as error:
                        self.request('/api/nodes', add)
                    self.assertEqual(error.exception.code, 400)
                    self.assertIn('临时空间', json.loads(error.exception.read())['detail']); error.exception.close()
                self.assertEqual(list(engine.nodes), [root])
                nid = self.request('/api/nodes', add)['added_node_id']
                updated = self.request('/api/nodes/' + nid + '/params', {'params': {'x_factor': 2, 'y_factor': 2}}, 'PATCH')
                node = next(n for n in updated['state']['nodes'] if n['node_id'] == nid)
                self.assertEqual(node['shape'], [2, 3, 3, 10])
                self.assertEqual(node['axes'], ['y', 'x', 'q', 'E'])
                self.assertTrue(node['figures'][0]['data_url'].startswith('data:image/png;base64,'))
                np.testing.assert_array_equal(engine.cached_packets[nid].haadf, np.full((2, 3), 4.))
                self.assertTrue(np.isnan(engine.cached_packets[nid].data[0, 0, 1, 3]))
                self.assertEqual(node['claim_check'], engine.cached_packets[nid].claim_check_summary())
                self.request('/api/endpoints', {'params': {'formats': ['png'], 'figure_keys': [nid + '::spatial_image']}})
                with patch.object(self.module, 'build_workflow_exports', side_effect=ValueError('synthetic failed export')):
                    with self.assertRaises(HTTPError) as error:
                        self.request('/api/play', {}, binary=True)
                    error.exception.close()
                self.assertFalse(list(folder.glob('.play-*')))
                with zipfile.ZipFile(io.BytesIO(self.request('/api/play', {}, binary=True))) as archive:
                    self.assertTrue(any(name.endswith('spatial_image.png') for name in archive.namelist()))
                    self.assertIsNone(archive.testzip())
                deadline = time.monotonic() + 2
                while list(folder.glob('.play-*')) and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertFalse(list(folder.glob('.play-*')))
                engine.clear_session()

    def test_momentum_import_endpoint_returns_local_eq_map_without_mutating_workflow(self):
        with tempfile.TemporaryDirectory() as folder:
            isolated = WorkbenchEngine(folder)
            item = next(item for item in scan_synchronized_directory(self.data_dir) if item.modality == 'EELS Image')
            # Import only: this synthetic demo's HAADF intentionally has a different grid.
            isolated._create_node('ingest_synchronized', None, explicit_id='momentum')
            isolated.set_dataset(item)
            with patch.object(self.module, 'engine', isolated):
                self.request('/api/recipes/load', {'recipe': {'nodes': [
                    {'node_id': 'momentum', 'block_id': 'ingest_synchronized', 'parent_id': None}]}})
                packet = isolated.cached_packets['momentum']
                before = isolated.export_recipe_dict()
                first = self.request('/api/nodes/momentum/spectrum', {'z': 0})
                second = self.request('/api/nodes/momentum/spectrum', {'indices': {'z': 1}})
                for index, result in enumerate((first, second)):
                    self.assertEqual(result['indices'], {'z': index})
                    self.assertEqual([a['name'] for a in result['axes']], ['z'])
                    self.assertNotIn('curves', result)
                    self.assertEqual(result['eq_map']['width'], packet.data.shape[packet.axes.index('E')])
                    self.assertEqual(result['eq_map']['height'], packet.data.shape[packet.axes.index('q')])
                    self.assertTrue(result['eq_map']['data_url'].startswith('data:image/png;base64,'))
                    self.assertIsNone(result['haadf'])
                    self.assertIn('不匹配', result['note'])
                self.assertNotEqual(first['eq_map']['data_url'], second['eq_map']['data_url'])
                self.assertEqual(isolated.export_recipe_dict(), before)
                self.assertIs(isolated.cached_packets['momentum'], packet)

    def test_directory_upload_caches_all_numbers_and_applies_only_explicit_group_over_http(self):
        from tests.test_import_data import synthetic_dm4
        def multipart(endpoint, files, fields):
            boundary = 'workbench-directory-queue-boundary'
            parts = []
            for name, value in fields.items():
                parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
            for name, payload in files.items():
                parts.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(), payload, b'\r\n'])
            parts.append(f'--{boundary}--\r\n'.encode())
            req = Request(self.origin + endpoint, data=b''.join(parts), method='POST',
                          headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
            with urlopen(req, timeout=30) as response:
                return json.loads(response.read())
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'session'; folder.mkdir()
            isolated = WorkbenchEngine(temporary)
            buffer = io.BytesIO(); np.save(buffer, np.ones((2, 3, 8)))
            haadf = Path(temporary) / 'synthetic.dm4'
            synthetic_dm4(haadf, np.arange(6.).reshape(2, 3), units=['nm', 'nm'])
            files = {
                'run/Sequence Synchronized EELS 129.npy': buffer.getvalue(),
                'run/Sequence Synchronized HAADF 129.dm4': haadf.read_bytes(),
                'run/sample-EELS.NPY': buffer.getvalue(),
                'run/sample_EELS.json': b'{"dispersion": 0.01, "energy_unit": "eV"}',
                'run/sample HAADF.dm4': haadf.read_bytes(),
            }
            with patch.multiple(self.module, engine=isolated, DATA_DIR=folder, IMPORT_QUEUE=None):
                with patch('numpy.load', side_effect=AssertionError('directory staging must not decode')):
                    result = multipart('/api/imports/upload-directory', files, {'combination': 'paired'})
                groups = result['queue']['groups']
                self.assertEqual(result['queue']['total'], 2)
                self.assertEqual(result['queue']['ready_count'], 2)
                self.assertFalse(result['queue']['execution_supported'])
                self.assertFalse(isolated.nodes); self.assertFalse(isolated.datasets)
                self.assertEqual(self.request('/api/imports/queue')['groups'], groups)
                self.assertEqual(self.request('/api/bootstrap')['import_queue']['total'], 2)
                first = groups[0]
                selected = {'combination': 'paired', 'group_id': first['group_id']}
                self.assertTrue(self.request('/api/imports/resolve', selected)['complete'])
                applied = self.request('/api/imports/apply', selected)
                root = applied['node_id']
                packet = isolated.cached_packets[root]
                self.assertEqual(packet.coords['E'].unit, 'ch')
                self.assertTrue(packet.warnings)
                self.assertEqual(len(isolated.datasets), 1)
                self.assertEqual(len(applied['state']['nodes']), 1)
                # Single-role supplements are isolated to the selected cache group.
                extra = 'manual calibration.json'
                multipart('/api/upload-files', {extra: b'{"dispersion": 0.01, "energy_unit": "eV"}'}, {'group_id': first['group_id']})
                selected['files'] = {'eels_json': extra}
                selection = self.request('/api/imports/resolve', selected)
                self.assertEqual(selection['files']['eels_json'], extra)
                self.assertEqual(self.request('/api/imports/queue')['groups'][0]['selection']['files']['eels_json'], extra)
                # A suffix-named sample can be applied without any manual role selection.
                self.assertEqual(groups[1]['selection']['files'], {
                    'eels': 'sample-EELS.NPY', 'eels_json': 'sample_EELS.json', 'haadf': 'sample HAADF.dm4'})
                second = self.request('/api/imports/apply', {'group_id': groups[1]['group_id'], 'node_id': root})
                self.assertEqual(second['node_id'], root)
                self.assertEqual(len(second['state']['nodes']), 1)
                self.assertEqual(isolated.cached_packets[root].coords['E'].unit, 'eV')
                self.assertEqual(self.request('/api/imports/queue')['ready_count'], 2)
                with self.assertRaises(HTTPError) as error:
                    multipart('/api/imports/upload-directory', {'../escape.npy': b'bad'}, {'combination': 'paired'})
                self.assertEqual(error.exception.code, 400); error.exception.close()
                with self.assertRaises(HTTPError) as error:
                    self.request('/api/imports/apply', {'group_id': 'forged'})
                self.assertEqual(error.exception.code, 400); error.exception.close()
                self.assertFalse((folder / '.workbench-imports.json').exists())

    def test_batch_play_replays_applied_directory_imports_and_warns_when_only_current(self):
        recipe = Path(__file__).resolve().parents[1] / 'recipes' / '默认双分支对比线__对齐_全谱_自动分区.workflow.json'
        names = sorted(p.name for p in self.data_dir.iterdir() if p.stem.endswith((' 131', ' 132')))
        boundary = 'workbench-batch-directory-boundary'
        body = []
        for relative in ('run', 'copy'):  # 'copy' stays queued and is never applied
            for name in names:
                body += [f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{relative}/{name}"\r\n'
                         'Content-Type: application/octet-stream\r\n\r\n'.encode(), (self.data_dir / name).read_bytes(), b'\r\n']
        body = b''.join(body) + f'--{boundary}--\r\n'.encode()
        def play_batch(numbers):
            with tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary) / 'session'; folder.mkdir()
                isolated = WorkbenchEngine(temporary, manual_execution=True)
                (isolated.recipes_dir / recipe.name).write_bytes(recipe.read_bytes())
                with patch.multiple(self.module, engine=isolated, DATA_DIR=folder, IMPORT_QUEUE=None):
                    upload = Request(self.origin + '/api/imports/upload-directory', data=body, method='POST',
                                     headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
                    with urlopen(upload, timeout=60) as response:
                        groups = {g['acq_id']: g['group_id'] for g in json.loads(response.read())['queue']['groups']
                                  if g['relative_directory'] == 'run'}
                    keys, root = [], None
                    for number in numbers:  # first a new root, then the same root
                        applied = self.request('/api/imports/apply', {'combination': 'paired', 'group_id': groups[number],
                                               **({'node_id': root} if root else {'new_root': True})})
                        root = applied['node_id']
                        keys.append(applied['state']['active_dataset']['group_key'])
                    self.request('/api/recipes/load', {'filename': recipe.name})
                    self.request('/api/endpoints', {'params': {'scope': 'batch'}})
                    with zipfile.ZipFile(io.BytesIO(self.request('/api/play', {}, binary=True))) as zf:
                        record = json.loads(zf.read('outputs.json'))[0]
                        slides = len(Presentation(io.BytesIO(zf.read(next(n for n in zf.namelist() if n.endswith('.pptx'))))).slides)
                    isolated.clear_session()
                    sources = sorted(s['group_key'] for sample in record['samples'] for s in sample['root_datasets'].values())
                    return sorted(keys), sources, record, slides
        keys, sources, record, slides = play_batch(['132', '131'])
        self.assertEqual(sources, keys)
        self.assertEqual(sorted(s['sample_id'] for s in record['samples']), ['Sequence_131', 'Sequence_132'])
        self.assertEqual(slides, 4)  # two checked pages per sample
        self.assertFalse(record['warnings'])
        # Only one applied source: the export says so instead of looking like a covered batch.
        keys, sources, record, slides = play_batch(['131'])
        self.assertEqual(sources, keys)
        self.assertEqual([s['sample_id'] for s in record['samples']], ['Sequence_131'])
        self.assertEqual(slides, 2)
        self.assertIn('只找到当前样品', ' '.join(record['warnings']))

    def test_batch_play_replays_a_top_level_upload_once_despite_two_registry_keys(self):
        boundary = 'workbench-batch-single-files-boundary'
        body = [part for p in sorted(self.data_dir.iterdir()) if p.stem.endswith((' 131', ' 132')) for part in (
            f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{p.name}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n'.encode(), p.read_bytes(), b'\r\n')]
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'session'; folder.mkdir()
            isolated = WorkbenchEngine(temporary, manual_execution=True)
            with patch.multiple(self.module, engine=isolated, DATA_DIR=folder, IMPORT_QUEUE=None):
                upload = Request(self.origin + '/api/upload-files', data=b''.join(body) + f'--{boundary}--\r\n'.encode(),
                                 method='POST', headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
                urlopen(upload, timeout=60).close()  # registers the scanned keys
                applied = self.request('/api/imports/apply', {'combination': 'paired', 'anchor': 'Sequence Synchronized EELS 131.npy'})
                root = applied['node_id']
                self.assertEqual(len(isolated.datasets), 3)  # 131 under its scan key and its applied import key
                self.request(f'/api/nodes/{root}/check-figure', {'slot_id': 'linked_eels', 'checked': True, 'target': 'data'})
                self.request('/api/endpoints', {'params': {'scope': 'batch'}})
                with zipfile.ZipFile(io.BytesIO(self.request('/api/play', {}, binary=True))) as zf:
                    record = json.loads(zf.read('outputs.json'))[0]
                    self.assertEqual(len(zf.namelist()), len(set(zf.namelist())))
                isolated.clear_session()
        self.assertEqual([s['sample_id'] for s in record['samples']], ['Sequence_131', 'Sequence_132'])
        self.assertEqual(record['samples'][0]['root_datasets'][root]['group_key'], applied['state']['active_dataset']['group_key'])

    def test_import_assembly_dm4_clear_and_read_only_fit_preview_over_real_http(self):
        from tests.test_import_data import synthetic_dm4
        from workbench.import_data import read_imports
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "data"; folder.mkdir()
            isolated = WorkbenchEngine(temporary)
            with patch.multiple(self.module, engine=isolated, DATA_DIR=folder):
                def upload(files):
                    boundary = "workbench-import-synthetic-boundary"
                    chunks = [f'--{boundary}\r\nContent-Disposition: form-data; name="stage"\r\n\r\ntrue\r\n'.encode()]
                    for name, payload in files.items():
                        chunks.extend([f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(), payload, b'\r\n'])
                    chunks.append(f'--{boundary}--\r\n'.encode())
                    req = Request(self.origin + "/api/upload-files", data=b"".join(chunks), method="POST",
                                  headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
                    with urlopen(req, timeout=30) as response:
                        return json.loads(response.read())
                def npy(array):
                    buffer = io.BytesIO(); np.save(buffer, array); return buffer.getvalue()
                eels = "Sequence Synchronized EELS 992.npy"
                haadf = "Sequence Synchronized HAADF 992.npy"
                ejson, hjson = str(Path(eels).with_suffix('.json')), str(Path(haadf).with_suffix('.json'))
                meta = json.dumps({'dimensional_calibrations': [
                    {'scale': .5, 'offset': 0, 'units': 'nm'}, {'scale': .5, 'offset': 0, 'units': 'nm'},
                    {'scale': 1, 'offset': -100, 'units': 'meV'}]}).encode()
                upload({ejson: meta})
                selection = {'combination': 'paired', 'anchor': ejson}
                missing = self.request('/api/imports/resolve', selection)
                self.assertFalse(missing['complete'])
                self.assertEqual(set(missing['missing']), {'eels', 'haadf'})  # JSON is optional by default.
                energy = np.arange(-100., 101.)
                cube = np.broadcast_to(np.exp(7 - .0001 * energy ** 2), (2, 3, len(energy))).copy()
                upload({eels: npy(cube), haadf: npy(np.arange(6.).reshape(2, 3)), hjson: b'{}'})
                matched = self.request('/api/imports/resolve', selection)
                self.assertTrue(matched['complete'])
                applied = self.request('/api/imports/apply', selection)
                root = applied['node_id']
                self.assertEqual(len(applied['state']['nodes']), 1)
                self.assertEqual(applied['state']['nodes'][0]['energy_axis'],
                                 {'native': 'meV', 'display': 'meV', 'channel_step': 1.})
                child = self.request('/api/nodes', {'parent_id': root, 'block_id': 'eels_spatial_integrate',
                                                    'params': {'register_members': False}})['added_node_id']
                fit_response = self.request('/api/nodes', {'parent_id': root, 'block_id': 'zlp_exppoly2',
                    'params': {'primary_windows': [[-60., -20.], [20., 60.]]}})
                fit = fit_response['added_node_id']
                fit_axis = next(n['energy_axis'] for n in fit_response['state']['nodes'] if n['node_id'] == fit)
                self.assertEqual(fit_axis['channel_step'], 1.)
                before = isolated.export_recipe_dict()
                packets = dict(isolated.cached_packets)
                preview = self.request(f'/api/nodes/{fit}/spectrum', {'indices': {'y': 0, 'x': 1},
                    'primary_windows': [[-55., -15.], [15., 55.]]})
                self.assertTrue(preview['preview_only'])
                self.assertEqual(isolated.export_recipe_dict(), before)
                for nid, packet in packets.items():
                    self.assertIs(isolated.cached_packets[nid], packet)
                terminal = self.request('/api/endpoints', {})['added_node_id']
                self.assertEqual(set(isolated._dependencies(isolated.nodes[terminal])), {child, fit})
                only_haadf = self.request('/api/imports/apply', {'combination': 'haadf', 'file_format': 'npy',
                    'anchor': hjson, 'node_id': root})['state']
                self.assertNotIn('E', next(n for n in only_haadf['nodes'] if n['node_id'] == root)['axes'])
                self.assertTrue(next(n for n in only_haadf['nodes'] if n['node_id'] == child)['unavailable'])
                self.assertIn(child, isolated.nodes)  # incompatible old branch retained, not deleted
                with self.assertRaises(HTTPError) as error:
                    self.request('/api/workflow/clear', {'confirm': False})
                self.assertEqual(error.exception.code, 400); error.exception.close()
                self.assertTrue(isolated.nodes)
                self.assertEqual(self.request('/api/workflow/clear', {'confirm': True})['state']['nodes'], [])
                self.assertTrue((folder / eels).is_file())
                source = Path(temporary) / 'synthetic.dm4'
                synthetic_dm4(source, np.arange(24.).reshape(3, 8))
                upload({'arbitrary-name.dm4': source.read_bytes()})
                dm4 = self.request('/api/imports/apply', {'combination': 'eels', 'anchor': 'arbitrary-name.dm4'})
                packet = isolated.cached_packets[dm4['node_id']]
                self.assertEqual(packet.coords['E'].unit, 'eV')
                self.assertAlmostEqual(packet.coords['E'].offset, -12.5e-6)
                self.assertEqual(read_imports(folder), [])
                self.assertFalse((folder / '.workbench-imports.json').exists())
                self.assertEqual(isolated.datasets[dm4['state']['active_dataset']['group_key']].eels_path.name, 'arbitrary-name.dm4')
                boot = self.request('/api/bootstrap')
                self.assertIn(dm4['state']['active_dataset']['group_key'], [d['group_key'] for d in boot['datasets']])

    def test_mixed_format_imports_without_global_format_over_real_http(self):
        from tests.test_import_data import synthetic_dm4
        from workbench.import_data import read_imports
        for dm4_role in ('eels', 'haadf'):
            with self.subTest(dm4_role=dm4_role), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                isolated = WorkbenchEngine(folder)
                names = {role: f'Acquire Synchronized {role.upper()} 994.' + ('dm4' if role == dm4_role else 'npy')
                         for role in ('eels', 'haadf')}
                for role, name in names.items():
                    array = np.ones((2, 3, 32)) if role == 'eels' else np.arange(6.).reshape(2, 3)
                    if role == dm4_role:
                        synthetic_dm4(folder / name, array, units=['nm', 'nm'] if role == 'haadf' else None)
                    else:
                        np.save(folder / name, array)
                        (folder / Path(name).with_suffix('.json')).write_text(json.dumps({'dispersion': .01, 'energy_unit': 'eV'}))
                with patch.multiple(self.module, engine=isolated, DATA_DIR=folder):
                    selection = {'combination': 'paired', 'anchor': names['haadf']}
                    resolved = self.request('/api/imports/resolve', selection)
                    self.assertTrue(resolved['complete'])
                    self.assertNotIn(dm4_role + '_json', resolved['files'])
                    applied = self.request('/api/imports/apply', selection)
                    node = next(n for n in applied['state']['nodes'] if n['node_id'] == applied['node_id'])
                    formats = {role: 'dm4' if role == dm4_role else 'npy' for role in names}
                    self.assertEqual(node['dataset']['file_formats'], formats)
                    self.assertEqual(applied['selection']['file_formats'], formats)
                    packet = isolated.cached_packets[node['node_id']]
                    self.assertEqual(packet.data.shape, (2, 3, 32))
                    np.testing.assert_array_equal(packet.haadf, np.arange(6.).reshape(2, 3))
                    self.assertEqual(packet.coords['E'].scale, 1e-6 if dm4_role == 'eels' else .01)
                    self.assertEqual(read_imports(folder), [])
                    self.assertFalse((folder / '.workbench-imports.json').exists())
                    self.assertEqual(isolated.datasets[node['dataset']['group_key']].to_summary()['file_formats'], formats)
                    self.assertTrue((folder / names[dm4_role]).is_file())

    def test_toolbox_pearson_haadf_pauses_resumes_without_restarting_and_refit_cancels(self):
        from concurrent.futures import ThreadPoolExecutor
        from workbench.fit_jobs import _current
        from workbench.kernels.toolbox_background import PreparedProfile
        from tests.test_toolbox_zlp import packet_for

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary); stem = folder / 'Sequence Synchronized EELS 985'
            trace, _ = packet_for('toolbox-pearson')
            data = np.arange(1, 13)[:, None] * trace.data
            np.save(str(stem) + '.npy', data.reshape(3, 4, -1))
            Path(str(stem) + '.json').write_text(json.dumps({'spatial_calibrations': [
                {'offset': 0, 'scale': 1, 'units': 'px'}] * 2 + [
                {'offset': -100, 'scale': 1, 'units': 'meV'}]}))
            isolated = WorkbenchEngine(folder)
            root = isolated.add_root_block(item=scan_synchronized_directory(folder)[0])
            fit = isolated.add_child_block(root.node_id, 'zlp_toolbox_pearson', {'window_mode':'manual'}).node_id
            child = isolated.add_child_block(fit, 'eels_spatial_integrate', {'register_members': False}).node_id
            path = f'/api/nodes/{fit}'
            original_fit = PreparedProfile.fit
            with patch.object(self.module, 'engine', isolated), ThreadPoolExecutor(1) as pool:
                for outcome, edge in [('resume', -79.), ('cancel', -78.), ('conflict', -77.)]:
                    before = isolated.cached_packets[fit], isolated.cached_packets[child], isolated.nodes[fit].params.copy()
                    windows = [[edge,-30.],[60.,145.]]
                    token = self.request(path + '/fit-jobs', {})['token']
                    def control(action, sequence):
                        self.request(path + '/fit-jobs/' + token, dict(action=action, sequence=sequence))
                    solved, hold, reached = [], threading.Event(), threading.Event()
                    def counted(self_, row):
                        result = original_fit(self_, row)
                        if _current.get() is not None:
                            solved.append(float(row.max()))
                            if len(solved) == 3:
                                reached.set()
                                if not hold.wait(5): raise TimeoutError('test gate')
                        return result
                    with patch.object(PreparedProfile, 'fit', counted):
                        future = pool.submit(self.request, path + '/params', {'fit_job':token, 'params':{
                            'primary_windows':windows,'window_mode':'manual'}}, 'PATCH')
                        try:
                            self.assertTrue(reached.wait(5))
                            control('pause', 2); hold.set()
                            control('resume', 1)  # network-reordered, must not unpause
                            for position in (0, 1, 2):
                                indices = {a: min(position,s-1) for a,s in zip(before[0].axes,before[0].data.shape) if a != 'E'}
                                preview = self.request(path + '/spectrum', dict(indices=indices, primary_windows=windows))
                                self.assertTrue(preview['preview_only']); self.assertIn('拟合谱', preview['curves'])
                                self.assertEqual(preview['indices'], indices)
                            self.assertEqual(len(solved), 3)
                            self.assertFalse(future.done()); self.assertIs(isolated.cached_packets[child], before[1])
                            self.assertEqual(isolated.nodes[fit].params, before[2])
                            if outcome == 'conflict': isolated.toggle_figure_check(child, 'test', True)
                            control('cancel' if outcome == 'cancel' else 'resume', 3)
                            if outcome == 'conflict':
                                with self.assertRaises(HTTPError) as error: future.result(5)
                                error.exception.close()
                                self.assertIn('test', isolated.nodes[child].checked_figures)
                            elif outcome == 'resume':
                                self.assertIn(child, future.result(5)['update']['recomputed_nodes'])
                                np.testing.assert_array_equal(solved[:len(data)], data.max(axis=1))
                                self.assertEqual(len(solved), len(data) + len(isolated.cached_packets[root.node_id].series))
                                self.assertEqual(preview['curves'], self.request(path + '/spectrum', indices)['curves'])
                            else:
                                self.assertEqual(future.result(5), {'cancelled':True})
                                self.assertEqual(len(solved), 3)
                            if outcome != 'resume':
                                self.assertIs(isolated.cached_packets[fit], before[0]); self.assertIs(isolated.cached_packets[child], before[1])
                                self.assertEqual(isolated.nodes[fit].params, before[2])
                        finally:
                            hold.set(); control('cancel', 4)

    def test_pearson_drag_preview_and_committed_curve_agree_over_real_http(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'sample_data'; folder.mkdir()
            e = np.arange(-70., 71.)
            data = np.stack([12 + (700 + 100 * i) * (1 + ((e - i) / (4 + i)) ** 2) ** -2
                             for i in range(6)]).reshape(2, 3, len(e))
            stem = folder / 'Sequence Synchronized EELS 984'
            np.save(str(stem) + '.npy', data)
            Path(str(stem) + '.json').write_text(json.dumps({'spatial_calibrations': [
                {'offset': 0., 'scale': 1., 'units': 'px'},
                {'offset': 0., 'scale': 1., 'units': 'px'},
                {'offset': -70., 'scale': 1., 'units': 'meV'}]}))
            isolated = WorkbenchEngine(temporary)
            root = isolated.add_root_block(item=scan_synchronized_directory(folder)[0])
            with patch.multiple(self.module, engine=isolated, DATA_DIR=folder, ROOT_DIR=Path(temporary)):
                fit = self.request('/api/nodes', {'parent_id': root.node_id, 'block_id': 'pearson_background'})['added_node_id']
                child = self.request('/api/nodes', {'parent_id': fit, 'block_id': 'eels_spatial_integrate',
                                                    'params': {'register_members': False}})['added_node_id']
                packet = isolated.cached_packets[fit]
                point = {a: 0 for a in packet.axes if a != 'E'}
                for windows in ([[-35., -8.], [12., 40.]], [[-25., -5.], [15., 35.]]):
                    before, descendant = isolated.export_recipe_dict(), isolated.cached_packets[child]
                    preview = self.request(f'/api/nodes/{fit}/spectrum', {'indices': point, 'primary_windows': windows})
                    self.assertEqual(isolated.export_recipe_dict(), before)
                    self.assertIs(isolated.cached_packets[child], descendant)
                    response = self.request(f'/api/nodes/{fit}/params', {'params': {
                        'primary_windows': windows, 'window_mode': 'manual'}}, method='PATCH')
                    node = next(n for n in response['state']['nodes'] if n['node_id'] == fit)
                    self.assertEqual(node['params_values']['primary_windows'], windows)
                    self.assertEqual(node['window_editor']['primary'], windows)
                    self.assertIn(child, response['update']['recomputed_nodes'])
                    committed = self.request(f'/api/nodes/{fit}/spectrum', point)
                    self.assertEqual(preview['fit_scope'], committed['fit_scope'])
                    self.assertEqual(committed['fit_scope'], 'pooled_shape_local_scale')
                    self.assertEqual(preview['curves'], committed['curves'])
                    self.assertEqual(preview['display'], committed['display'])
                self.assertFalse(list(Path(temporary).rglob('*.workflow.json')))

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
            self.engine.register_datasets(items.values())  # Explicit session sources, never a historical disk catalog.
            self.request("/api/recipes/load", {"recipe": {"nodes": [
                {"node_id": "main", "block_id": "ingest_synchronized", "parent_id": None}]}})
            self.request("/api/select-dataset", {"node_id": "main", "group_key": items["810"].group_key})
            catalog = self.request("/api/root-catalog")["blocks"]
            self.assertIn("ingest_zlp_reference", [b["block_id"] for b in catalog])
            ref = self.request("/api/roots", {"block_id": "ingest_zlp_reference", "group_key": items["811"].group_key})["added_node_id"]
            pending = self.request("/api/nodes", {"parent_id": "main", "block_id": "zlp_energy_align",
                                                  "params": {"alignment_mode": "binding"}})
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
            self.assertEqual(node["window_editor"]["primary"], [[-30., 0.], [0., 30.]])
            self.assertEqual(node["params_values"]["window_mode"], "split")
            self.assertEqual(node["figures"], [])
            self.assertIn("linked_fit", [f["slot_id"] for f in node["linked_figures"]])
            modified = self.request(f"/api/nodes/{vid}/params", {"params": {
                "primary_windows": "-30..-10, 10..30", "window_mode": "manual", "show_fit": True}}, method="PATCH")["state"]
            node = next(n for n in modified["nodes"] if n["node_id"] == vid)
            self.assertEqual(node["window_editor"]["primary"], [[-30., -10.], [10., 30.]])
            self.assertNotIn("show_fit", node["params_values"])
            self.assertIn("linked_residual", [f["slot_id"] for f in node["linked_figures"]])
            automatic = self.request(f"/api/nodes/{vid}/params", {"params": {
                "window_mode": "auto", "primary_windows": "", "alternate_windows": "",
                "vacuum_mode": "voigt", "ref_node_id": vac_root}}, method="PATCH")["state"]
            node = next(n for n in automatic["nodes"] if n["node_id"] == vid)
            self.assertFalse(node["unavailable"])
            self.assertEqual(len(node["window_editor"]["first_derivative"]), len(e))
            self.assertEqual(len(node["window_editor"]["second_derivative"]), len(e))
            self.assertIn("periodic", self.engine.cached_packets[vid].meta["toolbox_zlp"]["template"]["fft"]["boundary_policy"])
            self.request("/api/nodes", {"parent_id": vid, "block_id": "export_sink",
                                      "params": {"formats": ["png", "svg", "html", "pptx", "npy"],
                                      "figure_keys": [f"{vid}::linked_fit", f"{vid}::linked_residual"]}})
            archive = self.request("/api/play", {}, binary=True)
            with zipfile.ZipFile(io.BytesIO(archive)) as zf:
                for suffix in (".png", ".svg", ".html", ".pptx"):
                    self.assertTrue(any(name.endswith(suffix) for name in zf.namelist()))
                exported = json.loads(zf.read("pipeline.workflow.json"))
                for suffix, expected in [('linked_fit.npy', science), ('linked_fit__background.npy', self.engine.cached_packets[vid].background),
                                         ('linked_residual.npy', self.engine.cached_packets[vid].data)]:
                    name = next(name for name in zf.namelist() if name.endswith(suffix))
                    np.testing.assert_allclose(np.load(io.BytesIO(zf.read(name))), expected, equal_nan=True)
                vacuum_node = next(n for n in exported["nodes"] if n["node_id"] == vid)
                self.assertEqual(vacuum_node["params"]["vacuum_mode"], "voigt")
                self.assertEqual(vacuum_node["params"]["ref_node_id"], vac_root)
                self.assertIn("padding", zf.read("outputs.json").decode())
            self.assertFalse(list(Path(self.tmp.name).rglob("*.workflow.json")))
        finally:
            # Restore the shared HTTP fixture, not any project/live user session.
            self.engine.set_dataset(original)
            self.engine.load_recipe_dict(recipe)

    def test_bootstrap_has_no_history_catalog_and_api_data_is_not_browser_cached(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            source = folder / 'Sequence Synchronized EELS 999.npy'
            np.save(source, np.ones(32))
            manifest = folder / '.workbench-imports.json'; manifest.write_text('[]')
            isolated = WorkbenchEngine(folder)
            with patch.object(self.module, 'engine', isolated):
                # A legacy directory query must not re-enable disk discovery or history.
                with urlopen(self.origin + '/api/bootstrap?directory=' + str(folder), timeout=30) as response:
                    self.assertEqual(response.headers['Cache-Control'], 'no-store')
                    boot = json.loads(response.read())
                self.assertEqual(boot['data_storage'], 'temporary_session')
                self.assertEqual(boot['datasets'], [])
                self.assertEqual(boot['state']['nodes'], [])
                self.assertTrue(source.is_file())
                self.assertEqual(manifest.read_text(), '[]')
                self.assertFalse(isolated.datasets)

    def test_bootstrap_and_direct_export_endpoints_with_demo_session(self):
        with tempfile.TemporaryDirectory() as temporary:
            isolated = WorkbenchEngine(temporary)
            items = scan_synchronized_directory(self.data_dir)
            isolated.register_datasets(items)
            isolated.set_dataset(items[0])
            with patch.multiple(self.module, engine=isolated, DATA_DIR=self.data_dir, IMPORT_QUEUE=None):
                boot = self.request("/api/bootstrap")
                self.assertGreaterEqual(len(boot["datasets"]), 3)
                self.assertGreaterEqual(len(boot["state"]["nodes"]), 5)
                # Both EELS demo acquisitions are replayed; each contributes two checked pages.
                deck = self.request("/api/export/pptx?batch=true&name=UnitTestLine", binary=True)
                self.assertEqual(len(Presentation(io.BytesIO(deck)).slides), 4)
                report = self.request("/api/export/html?batch=false&name=UnitTestLine", binary=True)
                self.assertIn("TRACES", report.decode())

    def test_upload_is_idempotent_and_never_overwrites_different_existing_input(self):
        source = self.data_dir / "Sequence Synchronized EELS 131.json"
        path = self.module.DATA_DIR / source.name
        before = source.read_bytes()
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
        self.assertEqual(source.read_bytes(), before)
        self.assertNotEqual(path.parent, source.parent)
        self.assertFalse((path.parent / '.workbench-imports.json').exists())

    def test_checkpoint_reclaims_only_private_upload_and_requires_new_receipt(self):
        boundary = "checkpoint-synthetic-only"
        filename = "manual-checkpoint.npy"
        data = io.BytesIO()
        np.save(data, np.arange(48,dtype=np.float32).reshape(2,3,8))
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{filename}"\r\n'
                'Content-Type: application/octet-stream\r\n\r\n').encode() + data.getvalue() + f'\r\n--{boundary}--\r\n'.encode()
        def upload():
            request = Request(self.origin + '/api/upload-files', data=body, headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
            with urlopen(request,timeout=30) as response:
                self.assertIn(filename,json.load(response)['saved'])
        with tempfile.TemporaryDirectory() as temp:
            graph = WorkbenchEngine(temp,manual_execution=True)
            directory = Path(temp)/'session'
            directory.mkdir()
            with patch.multiple(self.module,engine=graph, DATA_DIR=directory):
                upload()
                selection = dict(combination='eels',files={'eels':filename},allow_uncalibrated=True)
                root = self.request('/api/imports/apply',selection)['node_id']
                selection['node_id'] = root
                added = self.request('/api/nodes', dict(parent_id=root, block_id='eels_spatial_integrate'))
                cp = added['added_node_id']
                created = next(n for n in added['state']['nodes'] if n['node_id'] == cp)
                self.assertIs(created['params_values']['register_members'], True)
                self.assertEqual(next(p for p in created['params_schema'] if p['name'] == 'zlp_method')['kind'], 'select')
                self.request(f'/api/nodes/{cp}/params', {'params': {'register_members': False}}, method='PATCH')
                self.request(f'/api/nodes/{cp}/execute',{})
                size_url = f'/api/nodes/{cp}/figures/integrated_eels_1d'
                self.assertEqual(self.request(size_url+'/image-size')['bytes'],len(self.request(size_url+'/export?format=png',binary=True)))
                pinned = self.request(f'/api/nodes/{cp}/checkpoint?enabled=true', method='PUT')['state']
                checkpoint = next(n for n in pinned['nodes'] if n['node_id'] == cp)
                self.assertTrue(checkpoint['pinned'] and checkpoint['checkpoint'] and checkpoint['can_export'])
                self.assertFalse(checkpoint['released'] or checkpoint['can_release'])
                with self.assertRaises(HTTPError) as refused:
                    self.request(f'/api/nodes/{cp}/release', {})
                self.assertEqual(refused.exception.code, 400); refused.exception.close()
                self.assertFalse((directory/filename).exists())
                self.assertIn(cp,graph.cached_results)
                self.request(f'/api/nodes/{cp}/checkpoint?enabled=false', method='PUT')
                with self.assertRaises(HTTPError) as error:
                    self.request(f'/api/nodes/{root}/execute',{})
                self.assertIn('上传',json.load(error.exception)['detail'])
                error.exception.close()
                upload()
                self.request('/api/imports/apply',selection)
                np.testing.assert_array_equal(graph.cached_packets[root].data,np.load(io.BytesIO(data.getvalue())))

    def test_directory_upload_name_clash_is_a_client_error(self):
        boundary = "workbench-directory-clash-boundary"
        buffer = io.BytesIO(); np.save(buffer, np.ones((2, 3, 8), np.float32))
        def upload(name):
            body = (f'--{boundary}\r\nContent-Disposition: form-data; name="combination"\r\n\r\neels\r\n'
                    f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n'
                    'Content-Type: application/octet-stream\r\n\r\n').encode() + buffer.getvalue() + f'\r\n--{boundary}--\r\n'.encode()
            request = Request(self.origin + "/api/imports/upload-directory", data=body, method="POST",
                              headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            with urlopen(request, timeout=30) as response:
                return json.loads(response.read())
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "session"; folder.mkdir()
            with patch.multiple(self.module, engine=WorkbenchEngine(temporary), DATA_DIR=folder, IMPORT_QUEUE=None):
                upload("clash.npy")
                # A later relative path that needs "clash.npy" to be a directory, or a name the
                # filesystem refuses, is a bad request rather than an unhandled server error.
                for name in ("clash.npy/inner.npy", "d" * 300 + "/x.npy"):
                    with self.subTest(name=name[:20]), self.assertRaises(HTTPError) as error:
                        upload(name)
                    self.assertEqual(error.exception.code, 400)
                    self.assertIn("无法创建上传目录", error.exception.read().decode())
                    error.exception.close()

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
            integral = self.request("/api/nodes", {"parent_id": extra_id, "block_id": "eels_spatial_integrate",
                                                    "params": {"register_members": False}})["added_node_id"]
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

    def test_compose_failure_is_a_client_error_and_keeps_the_current_workflow(self):
        with tempfile.TemporaryDirectory() as temporary:
            isolated = WorkbenchEngine(temporary)
            item = scan_synchronized_directory(self.data_dir)[0]
            isolated.register_datasets([item])
            isolated.set_dataset(item)
            before = sorted(isolated.nodes)
            with patch.multiple(self.module, engine=isolated):
                # The synthetic core-loss demo has no zero-loss peak, so the phonon chain cannot run.
                with self.assertRaises(HTTPError) as error:
                    self.request("/api/agent/compose-workflow", {"goal": "声子"})
                self.assertEqual(error.exception.code, 400)
                self.assertIn("零损失峰", json.loads(error.exception.read())["detail"])
                error.exception.close()
                self.assertEqual(sorted(isolated.nodes), before)
                composed = self.request("/api/agent/compose-workflow", {"goal": "exppoly2"})
                self.assertEqual([n["block_id"] for n in composed["state"]["nodes"]], ["ingest_synchronized", "zlp_exppoly2"])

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
        added = self.request("/api/nodes", {"parent_id": areas[0]["node_id"], "block_id": "eels_spatial_integrate",
                                            "params": {"register_members": False}})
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
        producers = [n for n in sink["state"]["nodes"] if not n["is_endpoint"]]
        upstream = {dep for n in producers for dep in n["input_ids"]}
        self.assertEqual(set(terminal["input_ids"]), {n["node_id"] for n in producers if n["node_id"] not in upstream})
        self.assertFalse(self.request(f"/api/catalog/{sink['added_node_id']}")["blocks"])
        archive = self.request("/api/play", {}, binary=True)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            decks = [name for name in zf.namelist() if name.endswith(".pptx")]
            self.assertEqual(len(decks), 1)
            slides = Presentation(io.BytesIO(zf.read(decks[0]))).slides
            self.assertEqual(len(slides), 1)
            self.assertEqual([shape.shape_type for shape in slides[0].shapes],
                             [MSO_SHAPE_TYPE.TEXT_BOX, MSO_SHAPE_TYPE.TEXT_BOX, MSO_SHAPE_TYPE.PICTURE])
            self.assertEqual(slides[0].shapes[-1].name, comp["figures"][0]["title"])
            self.assertEqual(len([name for name in zf.namelist() if name.endswith(".png")]), 1)
        self.assertFalse(list(Path(self.tmp.name).rglob("*.workflow.json")))
        before = self.request("/api/bootstrap")["state"]
        with self.assertRaises(HTTPError) as raised:
            self.request(f"/api/nodes/{comp_id}/params", {"params": {"ref_node_ids": [comp_id]}}, method="PATCH")
        self.assertEqual(raised.exception.code, 400)
        raised.exception.close()
        self.assertEqual(self.request("/api/bootstrap")["state"], before)
        inserted = self.request("/api/edges/insert", {"parent_id": areas[1]["node_id"], "child_id": comp_id,
                                                    "edge_kind": "reference", "block_id": "eels_spatial_integrate",
                                                    "params": {"register_members": False}})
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
        pooled = self.request("/api/nodes", {"parent_id": root["node_id"], "block_id": "eels_spatial_integrate",
                                            "params": {"register_members": False}})["added_node_id"]
        draft = self.request("/api/nodes", {"parent_id": pooled, "block_id": "zlp_exppoly2"})
        zlp = draft["added_node_id"]
        view = next(n for n in draft["state"]["nodes"] if n["node_id"] == zlp)
        self.assertTrue(view["unavailable"])
        self.assertEqual(view["figures"], [])
        self.assertTrue(any(p["advanced"] for p in view["params_schema"]))
        names = {p["name"] for p in view["params_schema"]}
        self.assertNotIn("alternate_windows", names)
        self.assertNotIn("show_sensitivity", names)
        configured = self.request(f"/api/nodes/{zlp}/params", {"params": {
            "primary_windows": "[[408000,430000],[540000,550000]]",
            "alternate_windows": "[[600000,610000]]"}}, method="PATCH")["state"]
        view = next(n for n in configured["nodes"] if n["node_id"] == zlp)
        self.assertFalse(view["unavailable"])
        self.assertNotIn("替代", view["status_reason"])  # retired recipe fields cannot trigger a second fit
        self.assertNotIn("替代拟合", view["metrics"])
        self.assertEqual(view["figures"], [])
        self.assertEqual({f["slot_id"] for f in view["linked_figures"]}, {"linked_fit", "linked_residual"})
        with self.assertRaises(HTTPError) as removed:
            self.request(f"/api/nodes/{zlp}/figures/zlp_toolbox_residual/export?format=npy", binary=True)
        self.assertEqual(removed.exception.code, 404)
        removed.exception.close()
        self.request("/api/nodes", {"parent_id": zlp, "block_id": "export_sink",
                                   "params": {"formats": ["pptx", "png", "svg", "html"],
                                              "figure_keys": [f"{zlp}::linked_residual"]}})
        archive = self.request("/api/play", {}, binary=True)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            for extension in (".pptx", ".png", ".svg", ".html"):
                self.assertTrue(any(name.endswith(extension) for name in zf.namelist()))
            self.assertNotIn("替代拟合", zf.read("outputs.json").decode())
            recipe = json.loads(zf.read("pipeline.workflow.json"))
            node = next(n for n in recipe["nodes"] if n["node_id"] == zlp)
            self.assertEqual(node["block_id"], "zlp_exppoly2")
            self.assertEqual(node["params"]["alternate_windows"], "[[600000,610000]]")
        self.assertFalse(list(Path(self.tmp.name).rglob("*.workflow.json")))



if __name__ == "__main__":
    unittest.main(verbosity=2)
