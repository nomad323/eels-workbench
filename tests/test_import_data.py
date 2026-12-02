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

    def test_terminal_frontier_clear_and_primary_root_deletion(self):
        engine = WorkbenchEngine(self.folder)
        result = self.resolve(anchor=self.eels)
        item = item_from_selection(self.folder, result)
        root = engine.add_root_block(item=item)
        child = engine.add_child_block(root.node_id, 'eels_spatial_integrate')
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
