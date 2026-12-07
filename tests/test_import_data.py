"""Synthetic import combinations, reciprocal matching, and real DM4 decoder tests."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.blocks.ingest_blocks import _compute_ingest
from workbench.engine import WorkbenchEngine
from workbench.import_data import item_from_selection, load_signal, read_imports, remember_import, resolve_import


def synthetic_dm4(path, data, units=None, scales=None, origins=None):
    """Minimal synthetic little-endian DM4 tag tree; no external measurement fixture."""
    data = np.asarray(data, dtype='<f4')
    units = units or ['eV'] + ['nm'] * (data.ndim - 1)  # file order: fast axis first
    scales = scales or [1e-6] + [.5] * (data.ndim - 1)
    origins = origins or [12.5] + [0.] * (data.ndim - 1)
    def entry(name, kind, payload):
        label = name.encode('ascii')
        return struct.pack('>BH', kind, len(label)) + label + struct.pack('>Q', len(payload)) + payload
    def group(name, children):
        return entry(name, 20, b'\x01\x01' + struct.pack('>Q', len(children)) + b''.join(children))
    def scalar(name, code, value):
        raw = struct.pack('<d' if code == 7 else '<i', value)
        return entry(name, 21, b'%%%%' + struct.pack('>QQ', 1, code) + raw)
    def array(name, code, count, raw):
        return entry(name, 21, b'%%%%' + struct.pack('>QQQQ', 3, 20, code, count) + raw)
    calibrations = []
    for i in range(data.ndim):
        raw = units[i].encode('utf-16-le')
        calibrations.append(group(str(i + 1), [scalar('Scale', 7, scales[i]), scalar('Origin', 7, origins[i]),
                                               array('Units', 4, len(raw) // 2, raw)]))
    image = group('ImageData', [group('Calibrations', [group('Dimension', calibrations)]),
        group('Dimensions', [scalar(str(i + 1), 3, size) for i, size in enumerate(data.shape[::-1])]),
        scalar('DataType', 3, 2), array('Data', 6, data.size, data.tobytes())])
    root = b'\x01\x01' + struct.pack('>Q', 1) + group('ImageList', [group('1', [image])])
    Path(path).write_bytes(struct.pack('>IQI', 4, len(root) + 16, 1) + root)


class ImportDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.eels = 'Sequence Synchronized EELS 901.npy'
        self.haadf = 'Sequence Synchronized HAADF 901.npy'
        np.save(self.folder / self.eels, np.ones((3, 4, 32)))
        np.save(self.folder / self.haadf, np.arange(12.).reshape(3, 4))
        for name in (self.eels, self.haadf):
            (self.folder / Path(name).with_suffix('.json')).write_text(json.dumps({'dispersion': .01, 'energy_offset': -.1, 'energy_unit': 'eV'}))

    def resolve(self, **kwargs):
        return resolve_import(self.folder, combination='paired', file_format='npy', **kwargs)

    def test_each_of_four_anchor_files_matches_all_other_roles_once(self):
        expected = {'eels': self.eels, 'eels_json': str(Path(self.eels).with_suffix('.json')),
                    'haadf': self.haadf, 'haadf_json': str(Path(self.haadf).with_suffix('.json'))}
        for anchor in expected.values():
            result = self.resolve(anchor=anchor)
            self.assertTrue(result['complete'])
            self.assertTrue(result['match_attempted'])
            self.assertEqual(result['files'], expected)

    def test_suffix_anchors_match_only_their_own_sample(self):
        expected = dict(eels='run5EELS.npy', eels_json='run5_EELS.JSON',
                        haadf='run5-HAADF.npy', haadf_json='run5-HAADF.json')
        for name in [*expected.values(), 'run6HAADF.npy', 'EELS.npy']:
            (self.folder / name).touch()
        for anchor in expected.values():
            with self.subTest(anchor=anchor):
                result = self.resolve(anchor=anchor)
                self.assertTrue(result['complete'])
                self.assertEqual(result['files'], expected)

    def test_reported_129_npy_json_and_haadf_dm4_pair_and_decode_without_haadf_json(self):
        eels = 'Sequence Synchronized EELS 129.npy'
        sidecar = 'Sequence Synchronized EELS 129.json'
        haadf = 'Sequence Synchronized HAADF 129.dm4'
        np.save(self.folder / eels, np.ones((3, 4, 32)))
        (self.folder / sidecar).write_text(json.dumps({'dispersion': .01, 'energy_offset': -.1, 'energy_unit': 'eV'}))
        synthetic_dm4(self.folder / haadf, np.arange(12.).reshape(3, 4), units=['nm', 'nm'], scales=[.25, 2.])
        for anchor in (eels, sidecar, haadf):
            result = self.resolve(anchor=anchor)
            self.assertTrue(result['complete'], result)
            self.assertEqual(result['files'], {'eels': eels, 'eels_json': sidecar, 'haadf': haadf})
            pkt = _compute_ingest(None, {}, {'paired_item': item_from_selection(self.folder, result)})
            np.testing.assert_array_equal(pkt.haadf, np.arange(12.).reshape(3, 4))
            self.assertEqual(pkt.coords['E'].unit, 'eV')

    def test_mixed_formats_are_detected_per_modality_from_every_anchor(self):
        for dm4_role in ('eels', 'haadf'):
            with self.subTest(dm4_role=dm4_role), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                npy_role = 'haadf' if dm4_role == 'eels' else 'eels'
                names = {role: f'Sequence Synchronized {role.upper()} 902.' + ('dm4' if role == dm4_role else 'npy')
                         for role in ('eels', 'haadf')}
                arrays = {'eels': np.arange(3 * 4 * 32.).reshape(3, 4, 32), 'haadf': np.arange(12.).reshape(3, 4)}
                for role, name in names.items():
                    if role == dm4_role:
                        synthetic_dm4(folder / name, arrays[role],
                                      units=['nm', 'nm'] if role == 'haadf' else None,
                                      scales=[.25, 2.] if role == 'haadf' else None)
                    else:
                        np.save(folder / name, arrays[role])
                    # Even a contradictory sidecar must not override DM4 embedded coordinates.
                    (folder / Path(name).with_suffix('.json')).write_text(json.dumps({'dispersion': .03, 'energy_unit': 'meV'}))
                expected = {**names, npy_role + '_json': str(Path(names[npy_role]).with_suffix('.json'))}
                for anchor in [*names.values(), *(str(Path(n).with_suffix('.json')) for n in names.values())]:
                    result = resolve_import(folder, combination='paired', anchor=anchor)
                    self.assertTrue(result['complete'], result)
                    self.assertEqual(result['files'], expected)
                    self.assertEqual(result['file_formats'], {role: 'dm4' if role == dm4_role else 'npy' for role in names})
                    item = item_from_selection(folder, result)
                    packet = _compute_ingest(None, {}, {'paired_item': item})
                    np.testing.assert_array_equal(packet.data, arrays['eels'])
                    np.testing.assert_array_equal(packet.haadf, arrays['haadf'])
                    self.assertEqual(packet.coords['E'].unit, 'eV' if dm4_role == 'eels' else 'meV')
                    self.assertEqual(packet.coords['E'].scale, 1e-6 if dm4_role == 'eels' else .03)
                    if dm4_role == 'haadf':
                        self.assertEqual(packet.meta['haadf_coordinates']['x']['scale'], .25)
                    remember_import(folder, item)
                restored, = read_imports(folder)
                self.assertEqual(restored.to_summary()['file_formats'], result['file_formats'])
                engine = WorkbenchEngine(folder)
                root = engine.add_root_block(item=restored)
                schema = {p['name']: p['kind'] for p in engine.serialize_state()['nodes'][0]['params_schema']}
                self.assertEqual(schema['dm4_dataset'] == 'hidden', dm4_role != 'eels')
                self.assertEqual(schema['haadf_dm4_dataset'] == 'hidden', dm4_role != 'haadf')
                np.testing.assert_array_equal(engine.cached_packets[root.node_id].data, arrays['eels'])
                # Old global hints remain accepted but cannot constrain the other signal's format.
                for legacy in ('npy', 'dm4'):
                    result = resolve_import(folder, combination='paired', anchor=names['eels'], file_format=legacy)
                    self.assertTrue(result['complete'])
                    self.assertEqual(item_from_selection(folder, result).group_key, restored.group_key)

    def test_mixed_import_requires_json_only_for_npy_and_can_find_a_json_only_companion(self):
        self.folder.joinpath(self.eels).unlink()
        self.folder.joinpath(Path(self.eels).with_suffix('.json')).unlink()
        dm4 = str(Path(self.eels).with_suffix('.dm4'))
        synthetic_dm4(self.folder / dm4, np.ones((3, 4, 32)))
        self.folder.joinpath(Path(self.haadf).with_suffix('.json')).unlink()
        result = self.resolve(anchor=dm4)
        self.assertEqual(result['missing'], ['haadf_json'])
        self.assertEqual(result['file_formats'], {'eels': 'dm4', 'haadf': 'npy'})
        result = self.resolve(anchor=dm4, allow_uncalibrated=True)
        self.assertTrue(result['complete'])
        self.assertEqual(len(result['warnings']), 1)
        self.folder.joinpath(self.haadf).unlink()
        hjson = self.folder / Path(self.haadf).with_suffix('.json'); hjson.write_text('{}')
        result = self.resolve(anchor=dm4)
        self.assertEqual(result['files']['haadf_json'], hjson.name)
        self.assertEqual(result['missing'], ['haadf'])
        self.assertFalse(self.resolve(anchor=dm4, allow_uncalibrated=True)['complete'])

    def test_multiple_formats_require_manual_selection_instead_of_silent_preference(self):
        alternate = str(Path(self.haadf).with_suffix('.dm4'))
        synthetic_dm4(self.folder / alternate, np.ones((3, 4)), units=['nm', 'nm'])
        result = self.resolve(anchor=self.eels)
        self.assertFalse(result['complete'])
        self.assertEqual(result['files']['haadf'], '')
        for selected in (self.haadf, alternate):
            result = self.resolve(anchor=self.eels, files={'haadf': selected})
            self.assertTrue(result['complete'])
            self.assertEqual(result['files']['haadf'], selected)
        hjson = str(Path(self.haadf).with_suffix('.json'))
        result = resolve_import(self.folder, combination='haadf', anchor=hjson)
        self.assertEqual(result['missing'], ['haadf'])
        self.assertFalse(result['complete'])

    def test_dm4_pair_needs_no_json_and_single_haadf_uses_only_the_primary_index(self):
        names = {}
        for role, name in (('eels', self.eels), ('haadf', self.haadf)):
            self.folder.joinpath(name).unlink()
            self.folder.joinpath(Path(name).with_suffix('.json')).unlink()
            names[role] = str(Path(name).with_suffix('.dm4'))
            synthetic_dm4(self.folder / names[role], np.ones((3, 4, 32)) if role == 'eels' else np.ones((3, 4)),
                          units=['nm', 'nm'] if role == 'haadf' else None)
        result = resolve_import(self.folder, combination='paired', anchor=names['haadf'], allow_uncalibrated=True)
        self.assertTrue(result['complete'])
        self.assertEqual(result['files'], names)
        self.assertEqual(result['warnings'], [])
        single = resolve_import(self.folder, combination='haadf', anchor=names['haadf'])
        self.assertEqual(single['files'], {'haadf': names['haadf']})
        engine = WorkbenchEngine(self.folder)
        root = engine.add_root_block(item=item_from_selection(self.folder, single))
        packet = engine.cached_packets[root.node_id]
        np.testing.assert_array_equal(packet.data, packet.haadf)
        self.assertNotIn('E', packet.axes)
        state = engine.serialize_state()['nodes'][0]
        self.assertEqual(state['dataset']['file_formats'], {'haadf': 'dm4'})
        schema = {p['name']: p['kind'] for p in state['params_schema']}
        self.assertNotEqual(schema['dm4_dataset'], 'hidden')
        self.assertEqual(schema['haadf_dm4_dataset'], 'hidden')

    def test_arbitrary_names_and_json_to_dm4_follow_manual_roles(self):
        eels = self.folder / 'measurement.dm4'; synthetic_dm4(eels, np.ones((3, 4, 32)))
        hjson = self.folder / 'image ruler.json'; hjson.write_text('{}')
        ejson = self.folder / 'measurement.json'; ejson.write_text('{}')
        result = resolve_import(self.folder, combination='paired', anchor=ejson.name,
                                files={'haadf': self.haadf, 'haadf_json': hjson.name})
        self.assertTrue(result['complete'])
        self.assertEqual(result['files'], {'eels': eels.name, 'haadf': self.haadf, 'haadf_json': hjson.name})
        item = item_from_selection(self.folder, result)
        self.assertIsNone(item.eels_json)
        self.assertEqual(item.haadf_json.name, hjson.name)
        for mode, role in (('eels', 'eels'), ('haadf', 'haadf')):
            selection = resolve_import(self.folder, combination=mode, anchor=ejson.name, anchor_role=role)
            self.assertTrue(selection['complete'])
            self.assertEqual(selection['files'], {role: eels.name})

    def test_missing_json_requests_manual_upload_and_uncalibrated_is_explicit(self):
        path = self.folder / Path(self.eels).with_suffix('.json'); path.unlink()
        result = self.resolve(anchor=self.eels)
        self.assertEqual(result['missing'], ['eels_json'])
        result = self.resolve(anchor=self.eels, allow_uncalibrated=True)
        self.assertTrue(result['complete'])
        self.assertTrue(result['warnings'])
        manual = self.folder / 'custom calibration.json'; manual.write_text('{}')
        result = self.resolve(anchor=self.eels, files={'eels_json': manual.name})
        self.assertTrue(result['complete'])
        self.assertEqual(result['files']['eels_json'], manual.name)
        for bad in ('../private.npy', '/etc/passwd', 'C:\\private.npy'):
            with self.assertRaises(ValueError):
                self.resolve(anchor=bad)

    def test_single_modes_do_not_silently_load_unselected_companions_and_manifest_replays(self):
        for mode, anchor in (('eels', self.eels), ('haadf', self.haadf)):
            result = resolve_import(self.folder, combination=mode, file_format='npy', anchor=anchor)
            item = item_from_selection(self.folder, result)
            pkt = _compute_ingest(None, {}, {'paired_item': item})
            self.assertEqual('E' in pkt.axes, mode == 'eels')
            if mode == 'haadf':
                self.assertEqual(pkt.kind, 'image_2d')
                np.testing.assert_array_equal(pkt.data, pkt.haadf)
            else:
                self.assertIsNone(pkt.haadf)
            remember_import(self.folder, item)
        restored = read_imports(self.folder)
        self.assertEqual(len(restored), 2)
        self.assertTrue(all(i.eels_path.parent == self.folder for i in restored))

    def test_haadf_json_axes_are_used_independently_and_follow_subsequent_grid_crop(self):
        from workbench.spectrum_preview import spectrum_preview
        from workbench.kernels.npy_io import AxisCoord
        (self.folder / Path(self.haadf).with_suffix('.json')).write_text(json.dumps({'dimensional_calibrations': [
            {'scale': 2., 'offset': 4., 'units': 'nm'}, {'scale': .5, 'offset': 8., 'units': 'nm'}]}))
        packet = _compute_ingest(None, {}, {'paired_item': item_from_selection(self.folder, self.resolve(anchor=self.eels))})
        image = spectrum_preview(packet, packet, {}, background=False)['haadf']
        self.assertEqual(image['x_coord'], {'scale': .5, 'offset': 8., 'unit': 'nm'})
        self.assertEqual(image['y_coord'], {'scale': 2., 'offset': 4., 'unit': 'nm'})
        # Scientific EELS coordinates are not silently replaced by the HAADF calibration.
        self.assertEqual(packet.coords['x'].unit, 'px')
        cropped = packet.copy_with(data=packet.data[:, 1:, :], haadf=packet.haadf[:, 1:],
                                   coords={**packet.coords, 'x': AxisCoord(1., 1., 'px')})
        shifted = spectrum_preview(cropped, cropped, {}, background=False)['haadf']
        self.assertEqual(shifted['x_coord']['offset'], 8.5)

    def test_single_haadf_line_can_render_without_pretending_to_have_eels(self):
        from unittest.mock import patch
        from workbench.blocks.ingest_blocks import _render_ingest
        line = self.folder / 'haadf-line.npy'; np.save(line, np.arange(16., dtype=np.float32))
        selection = resolve_import(self.folder, combination='haadf', file_format='npy', anchor=line.name, allow_uncalibrated=True)
        packet = _compute_ingest(None, {}, {'paired_item': item_from_selection(self.folder, selection)})
        self.assertFalse(packet.claim_check_summary()['has_paired_haadf'])
        with patch('workbench.blocks.ingest_blocks.make_image_figure') as image:
            _render_ingest(packet, {}, {})
        self.assertEqual(image.call_args.args[0].shape, (1, 16))

    def test_actual_synthetic_dm4_decode_preserves_precise_calibration_and_reorders_energy(self):
        path = self.folder / 'synthetic.dm4'
        data = np.arange(24., dtype=float).reshape(3, 8)
        synthetic_dm4(path, data)
        loaded, meta = load_signal(path, 'EELS')
        np.testing.assert_array_equal(loaded, data)
        self.assertEqual(meta['dimensional_calibrations'][-1]['scale'], 1e-6)
        self.assertAlmostEqual(meta['dimensional_calibrations'][-1]['offset'], -12.5e-6)
        self.assertEqual(meta['dimensional_calibrations'][-1]['units'], 'eV')
        # A named energy calibration on the other array axis is explicitly moved,
        # not relabelled as the last axis without transforming the data.
        synthetic_dm4(path, data, units=['nm', 'eV'], scales=[.5, .002], origins=[0., 2.])
        loaded, meta = load_signal(path, 'EELS')
        np.testing.assert_array_equal(loaded, data.T)
        self.assertEqual(meta['dm4_axis_permutation'], [1, 0])
        result = resolve_import(self.folder, combination='eels', file_format='dm4', anchor=path.name)
        self.assertTrue(result['complete'])
        packet = _compute_ingest(None, {}, {'paired_item': item_from_selection(self.folder, result)})
        self.assertEqual(packet.axes, ['x', 'E'])
        self.assertEqual(packet.coords['E'].unit, 'eV')
        self.assertEqual(packet.coords['E'].offset, -.004)

    def test_npy_import_is_read_only_native_mapping_and_summary_scans_bounded_chunks(self):
        from unittest.mock import patch
        from workbench.packet import DataPacket
        data = np.arange(32 * 64 * 512, dtype=np.float32).reshape(32, 64, 512)
        path = self.folder / 'mapped.npy'; np.save(path, data)
        loaded, _ = load_signal(path, 'EELS')
        self.assertIsInstance(loaded, np.memmap)
        self.assertEqual(loaded.dtype, np.float32)
        self.assertFalse(loaded.flags.writeable)
        packet = DataPacket('mapped', axes=['y', 'x', 'E'], data=loaded)
        sizes, finite = [], np.isfinite
        def inspect_chunk(values):
            sizes.append(values.size)
            return finite(values)
        with patch('workbench.packet.np.isfinite', side_effect=inspect_chunk):
            summary = packet.claim_check_summary()
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), 262144)
        self.assertEqual(summary['finite_support_fraction'], 1.)
        self.assertEqual(summary['value_range'], [0., float(data.size - 1)])
        np.testing.assert_array_equal(loaded[3, 4], data[3, 4])
        with self.assertRaises(ValueError):
            loaded[0, 0, 0] = -1

    def test_invalid_dm4_is_not_interpreted_as_npy(self):
        path = self.folder / 'bad.dm4'; path.write_bytes(b'not a DM4')
        with self.assertRaisesRegex(ValueError, 'DM4 解码失败'):
            load_signal(path, 'EELS')

    def test_upload_streams_bounded_chunks_and_never_autoloads_or_overwrites_sources(self):
        import asyncio
        import importlib
        from unittest.mock import patch
        from fastapi import HTTPException
        with patch('workbench.engine.WorkbenchEngine.set_dataset', side_effect=AssertionError('startup must not read acquisitions')):
            module = importlib.import_module('workbench.server')
        engine = WorkbenchEngine(self.folder)
        name = 'Sequence Synchronized EELS 998.npy'
        payload = b'synthetic I/O fixture, not scientific NPY\n' * 60000
        class Upload:
            filename = name
            def __init__(self, content):
                self.content, self.offset, self.sizes = content, 0, []
            async def read(self, size):
                if not 0 < size <= 1024 * 1024:
                    raise AssertionError('upload attempted an unbounded read')
                self.sizes.append(size)
                chunk = self.content[self.offset:self.offset + size]
                self.offset += len(chunk)
                return chunk
        with patch.multiple(module, engine=engine, DATA_DIR=self.folder):
            first = Upload(payload)
            result = asyncio.run(module.api_upload_files([first], stage=False))
            self.assertTrue(result['staged'])
            self.assertFalse(engine.nodes)  # even old callers do not trigger an implicit first-file load
            self.assertGreater(len(first.sizes), 2)
            self.assertEqual((self.folder / name).read_bytes(), payload)
            asyncio.run(module.api_upload_files([Upload(payload)], stage=True))
            with self.assertRaises(HTTPException) as error:
                asyncio.run(module.api_upload_files([Upload(payload + b'different')], stage=True))
            self.assertEqual(error.exception.status_code, 409)
            self.assertEqual((self.folder / name).read_bytes(), payload)
            self.assertFalse(list(self.folder.glob('.upload-*')))

    def test_server_session_uploads_leave_no_history_and_cleanup_on_shutdown(self):
        import asyncio
        import importlib
        from unittest.mock import patch
        from fastapi import HTTPException
        module = importlib.import_module('workbench.server')
        engine = WorkbenchEngine(self.folder)
        old_item = item_from_selection(self.folder, self.resolve(anchor=self.eels))
        remember_import(self.folder, old_item)  # Historical files are human-owned, never read/deleted by the website.
        manifest = self.folder / '.workbench-imports.json'
        original_manifest = manifest.read_bytes()
        original_array = (self.folder / self.eels).read_bytes()
        class Upload:
            filename = self.eels
            def __init__(self):
                self.offset = 0
            async def read(self, size):
                chunk = original_array[self.offset:self.offset + size]
                self.offset += len(chunk)
                return chunk
        async def exercise():
            keys, directories = [], []
            for _ in range(2):
                async with module.lifespan(module.app):
                    directory = module.DATA_DIR
                    directories.append(directory)
                    self.assertNotEqual(directory, self.folder)
                    boot = module.api_bootstrap()
                    self.assertEqual(boot['data_storage'], 'temporary_session')
                    self.assertEqual(boot['datasets'], [])
                    self.assertEqual(boot['state']['nodes'], [])
                    missing = module.api_resolve_import(module.ImportSelectionReq(combination='eels'))
                    self.assertEqual(missing['available'], [])
                    uploaded = await module.api_upload_files([Upload()], stage=True)
                    self.assertTrue(uploaded['temporary'])
                    self.assertEqual((directory / self.eels).read_bytes(), original_array)
                    applied = module.api_apply_import(module.ImportSelectionReq(
                        combination='eels', anchor=self.eels, allow_uncalibrated=True))
                    keys.append(applied['state']['active_dataset']['group_key'])
                    self.assertFalse((directory / '.workbench-imports.json').exists())
                    self.assertTrue(engine.cached_packets)
                    with self.assertRaises(ValueError):
                        module.dataset_catalog(self.folder)
                self.assertFalse(directory.exists())
                self.assertIsNone(module.DATA_DIR)
                self.assertIsNone(engine.active_dataset)
                self.assertFalse(engine.datasets)
                self.assertFalse(engine.nodes)
                self.assertFalse(engine.cached_packets)
            self.assertNotEqual(directories[0], directories[1])
            self.assertEqual(keys[0], keys[1])  # Recipes can bind the same explicit re-upload without saved data.
            with self.assertRaises(HTTPException) as error:
                module.session_directory()
            self.assertEqual(error.exception.status_code, 503)
        with patch.multiple(module, engine=engine, ROOT_DIR=self.folder, DATA_DIR=None):
            asyncio.run(exercise())
        self.assertEqual(manifest.read_bytes(), original_manifest)
        self.assertEqual((self.folder / self.eels).read_bytes(), original_array)

    def test_terminal_frontier_clear_and_primary_root_deletion(self):
        engine = WorkbenchEngine(self.folder)
        result = self.resolve(anchor=self.eels)
        item = item_from_selection(self.folder, result)
        root = engine.add_root_block(item=item)
        child = engine.add_child_block(root.node_id, 'eels_spatial_integrate', {'register_members': False})
        terminal = engine.add_endpoint()
        self.assertEqual(engine._dependencies(terminal), [child.node_id])
        engine.delete_subtree(root.node_id)
        self.assertFalse(engine.nodes)
        self.assertTrue((self.folder / self.eels).is_file())
        engine.add_root_block(item=item)
        engine.clear_workflow()
        self.assertFalse(engine.nodes)
        self.assertFalse(engine.cached_packets)
        self.assertTrue((self.folder / self.eels).is_file())


if __name__ == '__main__':
    unittest.main()
