"""Linked image vs whole-field data, including strided arrays and area masking."""
import io
import json
import unittest
import zipfile

import numpy as np
from scipy.io import loadmat

from workbench.figure_data_export import write_figure_data
from workbench.kernels.npy_io import AxisCoord
from workbench.linked_output import EELS, HAADF, make_export, slots
from workbench.packet import DataPacket


class LinkedOutputTests(unittest.TestCase):
    def setUp(self):
        # Nonlast E, descending spatial axis, two frames; emulate an area mask.
        a = np.arange(2*3*4*5*6,dtype=float).reshape(2,3,4,5,6)
        a[:,0,0] = np.nan
        self.pkt = DataPacket('synthetic',axes=['E','t','y','x','q'],data=a.transpose(4,0,1,2,3),
            haadf=a[:,:,:,0,0],coords={'x':AxisCoord(-2.,13.,'nm'),'E':AxisCoord(.1,1.,'eV')})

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
            np.testing.assert_array_equal(np.load(io.BytesIO(z.read('area__axis_x.npy'))),[13,11,9,7])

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
