"""Linked image vs whole-field data, including strided arrays and area masking."""
import io
import json
import unittest
import zipfile

import numpy as np
from scipy.io import loadmat

from workbench.figure_data_export import write_figure_data
from workbench.kernels.npy_io import AxisCoord, parse_signal_calibrations
from workbench.linked_output import EELS, FIT, FIT_BLOCKS, HAADF, RESIDUAL, make_export, slots
from workbench.packet import DataPacket


class LinkedOutputTests(unittest.TestCase):
    def setUp(self):
        # Nonlast E, descending spatial axis, two frames; emulate an area mask.
        a = np.arange(2*3*4*5*6,dtype=float).reshape(2,3,4,5,6)
        a[:,0,0] = np.nan
        self.pkt = DataPacket('synthetic',axes=['E','t','y','x','q'],data=a.transpose(4,0,1,2,3),
            haadf=a[:,:,:,0,0],coords={'x':AxisCoord(-2.,13.,'nm', (0, 1, 3, 4)),'E':AxisCoord(.1,1.,'eV')})

    def test_whole_field_roundtrips_all_formats_without_using_cursor_or_copy(self):
        pkt = self.pkt
        for block in ('frame_stack','partition_area','spatial_crop','spatial_pooling','zlp_energy_align','haadf_row_align'):
            self.assertEqual(set(slots(block,pkt)),{HAADF,EELS})
        fig = make_export('partition_area',pkt,{},EELS,{'npy','mat','txt'},{'t':1,'y':2,'x':3})
        self.assertIs(fig.data_arrays['data'],pkt.data)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z: write_figure_data(z,'area',fig,{'npy','mat','txt'},{})
        with zipfile.ZipFile(buf) as z:
            meta = json.loads(z.read('area.json'))
            self.assertEqual(meta['description']['axes'],pkt.axes)
            actual = np.load(io.BytesIO(z.read('area.npy')))
            np.testing.assert_array_equal(actual,pkt.data)
            np.testing.assert_array_equal(loadmat(io.BytesIO(z.read('area.mat')))['data'],pkt.data)
            info=meta['arrays']['data']; start=info['txt_data_start_line']; n=info['txt_rows']
            lines=z.read('area.txt').decode().splitlines()
            np.testing.assert_array_equal(np.loadtxt(lines[start:start+n]).reshape(info['shape']),pkt.data)
            np.testing.assert_array_equal(np.load(io.BytesIO(z.read('area__axis_x.npy'))),[13,11,7,5])
            axes, coords, extra = parse_signal_calibrations(meta, actual.shape, 'EELS')
            self.assertEqual(axes, pkt.axes)
            self.assertTrue(extra['calibrated'])
            for a in pkt.axes:
                np.testing.assert_array_equal(coords[a].values(actual.shape[axes.index(a)]), pkt.axis_values(a))
            with self.assertRaisesRegex(ValueError, '文件角色'):
                parse_signal_calibrations(meta, actual.shape, 'HAADF')
            with self.assertRaisesRegex(ValueError, '主数组形状'):
                parse_signal_calibrations(meta, (1,) + actual.shape[1:], 'EELS')

            # Previously downloaded archives had named axes but no inline physical coordinates.
            del meta['description']['signal']
            axes, coords, extra = parse_signal_calibrations(meta, actual.shape, 'EELS')
            self.assertEqual(axes, pkt.axes)
            self.assertEqual(coords['E'].unit, 'ch')
            self.assertTrue(extra['legacy_figure_sidecar'])

    def test_fit_exports_keep_selected_q_for_images_but_all_named_axes_for_data(self):
        raw = self.pkt
        bg = np.full_like(raw.data, 700.)
        bg[0] = np.nan  # measured channel outside scientific model support
        pkt = raw.copy_with(data=raw.data - bg, background=bg)
        for block in FIT_BLOCKS:
            self.assertEqual(set(slots(block, pkt)), {HAADF, FIT, RESIDUAL})
            self.assertFalse(slots(block, pkt.copy_with(meta={'unavailable': True})))
        selected = {'t': 1, 'y': 2, 'x': 3, 'q': 4}
        index = (slice(None), 1, 2, 3, 4)
        for slot in (FIT, RESIDUAL):
            fig = make_export('zlp_vacuum', pkt, {}, slot, {'html','npy'}, selected, raw=raw)
            self.assertEqual(fig.data_description['axes'], raw.axes)
            np.testing.assert_array_equal(fig.data_arrays['axis_q'], raw.axis_values('q'))
            if slot == FIT:
                np.testing.assert_array_equal(fig.data_arrays['data'], raw.data)
                self.assertIs(fig.data_arrays['background'], bg)
                traces = {'原始谱': raw.data[index], '拟合谱': bg[index]}
            else:
                self.assertIs(fig.data_arrays['data'], pkt.data)
                traces = {'有符号残差': pkt.data[index]}
            self.assertEqual(set(fig.interactive_trace['curves']), set(traces))
            for name, expected in traces.items():
                np.testing.assert_allclose(np.array(fig.interactive_trace['curves'][name], float), expected, equal_nan=True)

    def test_haadf_image_uses_selected_frame_and_eels_image_uses_selected_position(self):
        pkt = self.pkt
        a = make_export('zlp_energy_align',pkt,{},HAADF,{'npy','svg'},{'t':1})
        np.testing.assert_array_equal(a.data_arrays['data'],pkt.haadf[1])
        self.assertIsNone(a.data_description['display']['highlight_row'])
        self.assertNotIn(b'haadf-marker',a.svg_bytes)
        b = make_export('zlp_energy_align',pkt,{},EELS,{'svg'},{'t':1,'y':1,'x':3})
        self.assertIn("'x': 3",b.title)
        self.assertFalse(b.data_arrays)
        self.assertEqual(slots('partition_area',pkt.copy_with(meta={'unavailable':True})),{})
