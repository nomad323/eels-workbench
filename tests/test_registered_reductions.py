"""Numerical contracts shared by HAADF-led frame, integral, pool and area sums."""
import unittest
from unittest.mock import patch

import numpy as np

from workbench.blocks.integrate_blocks import (
    _compute_spatial_integrate as integrate, _render_spatial_integrate as render_integral,
)
from workbench.blocks.partition_blocks import _compute_auto_partition as partition
from workbench.kernels.npy_io import AxisCoord
from workbench.kernels import large_arrays
from workbench.kernels.spectral_ncc import match_windows
from workbench.packet import DataPacket
from workbench.scratch_blocks.frame_stack import _stack_packet
from workbench.scratch_blocks.spatial_pooling import compute as pool


def move(a, dq, de):
    out = np.full_like(a, np.nan)
    nq, ne = a.shape
    q, e = max(0,-dq), max(0,-de)
    hi, end = min(nq,nq-dq), min(ne,ne-de)
    out[q+dq:hi+dq,e+de:end+de] = a[q:hi,e:end]
    return out


def line():
    rng = np.random.default_rng(26)
    q = rng.uniform(.2, 2., (24,1))
    e = np.zeros(65)
    e[[25,29,31,34]] = [4.,11.,-1.,7.]
    drifts = [(0,0), (2,-3), (0,0), (-2,2)]
    data = np.stack([move(q*e*(1+x), *s) for x,s in enumerate(drifts)])
    truth = np.stack([move(a, -dq, -de) for a,(dq,de) in zip(data,drifts)])
    mask = np.stack([np.arange(len(q)) != 10+dq for dq,_ in drifts])
    pkt = DataPacket('test', axes=['x','q','E'], data=data, haadf=np.array([10.,12.,20.,21.]),
                     masks={'q_area':mask}, background=data*.2,
                     coords={'E':AxisCoord(.1,-3.,'eV'), 'x':AxisCoord(2.,1.,'nm'), 'q':AxisCoord(-.1,1.,'mrad')})
    return pkt, truth


class RegisteredReductionTests(unittest.TestCase):
    def test_integer_screen_against_direct_masked_ncc_in_wide_and_short_windows(self):
        rng = np.random.default_rng(665)
        for n, sparse in [(33,False), (33,True), (1028,False), (1028,True)]:
            with self.subTest(channels=n,sparse=sparse):
                r = rng.normal(size=(5,n)); m = rng.normal(size=r.shape)
                for i, k in enumerate([3,-7,0,2,-1]):
                    a,b = max(0,-k),min(n,n-k)
                    m[i,a+k:b+k] = .9*r[i,a:b] + .08*m[i,a+k:b+k]
                r += 1e8; m -= 1e5
                if sparse:
                    r[rng.random(r.shape)<.13] = np.nan
                    m[rng.random(m.shape)<.15] = np.inf
                lag, score = match_windows(r,m,limit=8,min_channels=5,min_overlap=.4,min_ncc=.5,subchannel=False)
                for i in range(len(r)):
                    oracle = []
                    for k in range(-9,10):
                        a,b = max(0,-k), min(n,n-k)
                        x,y = r[i,a:b],m[i,a+k:b+k]
                        ok = np.isfinite(x) & np.isfinite(y)
                        if ok.sum() >= max(5,.4*max(np.isfinite(r[i]).sum(),np.isfinite(m[i]).sum())):
                            oracle.append((np.corrcoef(x[ok],y[ok])[0,1],k))
                    best,k = max(oracle)
                    self.assertEqual(lag[i],k)
                    self.assertAlmostEqual(score[i],best,places=10)
        periodic = np.tile([0.,1.,3.,2.],257)[None,:]
        lag,_ = match_windows(periodic,periodic,limit=24,min_channels=5,min_overlap=.8,min_ncc=.9,subchannel=True)
        self.assertTrue(np.isnan(lag[0]))  # FFT screen must not hide a distant tied maximum

    def test_default_half_axis_spatial_search_and_q_cap_twenty(self):
        rng = np.random.default_rng(28)
        nx, ne, nq = 44, 128, 76
        image = rng.normal(size=nx)
        amplitude = rng.uniform(.5, 2., (nq, 1))
        e = np.zeros(ne)
        e[[21, 25, 30, 43]] = [4., 9., 2., 6.]
        original = amplitude * e
        drifted = move(original, 20, 37)
        data = np.broadcast_to(original, (2, nx, nq, ne)).copy()
        data[1].fill(np.nan)
        data[1, 13:] = drifted
        h = np.stack([image,np.r_[np.full(13,np.nan),image[:-13]]])
        pkt = DataPacket('large shifts', axes=['t','x','q','E'], data=data, haadf=h,
                         coords={'E':AxisCoord(.1,-2.5,'eV')})
        out = _stack_packet(pkt, {'refinement_radius':0}, {})
        info = out.meta['frame_stack']
        self.assertEqual(info['sample_shifts_px'][1,1], 13.)
        self.assertEqual(info['max_allowed_spatial_px_by_axis'], {'x': nx // 2})
        self.assertEqual(info['zlp_alignment']['q_limit'], 20)
        self.assertEqual(info['zlp_alignment']['max_abs_sample_shift_ch'],37.)
        self.assertEqual(info['zlp_alignment']['q_range_per_frame'][1], [20.,20.])
        np.testing.assert_allclose(out.data[8,:56,:91], 2*original[:56,:91])
        beyond = pkt.copy_with(data=data.copy())
        beyond.data[1,13:] = move(original, 21, 37)
        with self.assertRaisesRegex(ValueError, '没有共同有效'):
            _stack_packet(beyond, {'refinement_radius':0}, {})

    def test_wide_haadf_search_on_2d_grid_with_optional_monotonic_x(self):
        ny, nx = 26, 71
        base = np.random.default_rng(744).normal(size=(ny,nx))
        def frame(dy,dx):
            a = np.full_like(base,np.nan)
            a[dy:,dx:] = base[:ny-dy,:nx-dx]
            return a
        image = np.stack([base, frame(3,14), frame(1,18)])
        pkt = DataPacket('images', modality='HAADF', axes=['t','y','x'], data=image)
        for direction in ('free','right'):
            with self.subTest(direction=direction):
                out = _stack_packet(pkt, {'refinement_radius':0, 'x_drift_direction':direction}, {})
                np.testing.assert_array_equal(out.meta['frame_stack']['sample_shifts_px'],[[0,0],[3,14],[1,18]])
                np.testing.assert_allclose(out.data[:ny-3,:nx-18], 3*base[:ny-3,:nx-18])
        # The wide FFT search must keep candidates for both constrained axes.
        monotone = pkt.copy_with(data=np.stack([base, frame(1,14), frame(3,18)]))
        params = {'x_drift_direction':'right', 'y_drift_direction':'down', 'min_ncc':.98}
        out = _stack_packet(monotone, params, {})
        np.testing.assert_array_equal(out.meta['frame_stack']['sample_shifts_px'], [[0,0],[1,14],[3,18]])
        np.testing.assert_allclose(out.data[:ny-3,:nx-18], 3*base[:ny-3,:nx-18])
        with self.assertRaisesRegex(ValueError, '单向漂移约束下匹配失败'):
            _stack_packet(pkt, params, {})

    def test_shared_haadf_stays_static_when_pooling_separate_frames_without_q(self):
        pkt,_ = line()
        a = pkt.data[:,5,:]
        seq = pkt.copy_with(axes=['t','x','E'], data=np.stack([a,a]), background=None, masks={})
        out = pool(seq, {'x_factor':2,'register_members':True}, {})
        np.testing.assert_array_equal(out.haadf, [22.,41.])
        self.assertEqual(out.data.shape,(2,2,65))
        np.testing.assert_array_equal(out.data[0],out.data[1])
        with self.assertRaisesRegex(ValueError,'HAADF'):
            _stack_packet(out, {}, {})

    def test_pool_registration_is_local_to_each_cell_and_keeps_strict_support(self):
        pkt, truth = line()
        data = pkt.data.transpose(2,1,0)
        transposed = pkt.copy_with(data=data, axes=['E','q','x'], background=data*.2, masks={'q_area':pkt.masks['q_area'].T})
        out = pool(transposed, {'x_factor':2,'register_members':True}, {})
        expected = truth.reshape(2,2,24,65).sum(axis=1).transpose(2,1,0)
        np.testing.assert_allclose(out.data, expected, atol=1e-12)
        np.testing.assert_allclose(out.background, expected*.2, atol=1e-12)
        np.testing.assert_array_equal(out.haadf,[22.,41.])
        self.assertFalse(out.masks['q_area'][10].any())
        self.assertTrue(out.masks['q_area'][8:10].all())
        np.testing.assert_allclose(out.meta['registered_sum']['sample_q_range_ch'],[-2,2])
        np.testing.assert_allclose(out.axis_values('x'), [2.,6.])
        self.assertEqual(out.coords['q'], pkt.coords['q'])

    def test_integral_weights_by_valid_member_channels_and_crops_q_after_matching(self):
        pkt, truth = line()
        out = integrate(pkt, dict(register_members=True, axes=['x','q'], subrange_hi_pct=50, agg_mode='mean_valid'), {})
        np.testing.assert_allclose(out.data,np.nanmean(truth[:,:12],axis=(0,1)),atol=1e-12)
        np.testing.assert_allclose(out.background,out.data*.2,atol=1e-12)
        self.assertEqual(out.haadf, pkt.haadf.mean())  # never multiply HAADF by q or E bins
        self.assertEqual(out.axes, ['E'])
        q_only = integrate(pkt, {'register_members':True,'axes':['q']}, {})
        np.testing.assert_allclose(q_only.data, integrate(pkt,{'axes':['q']},{ }).data, equal_nan=True)
        self.assertNotIn('registered_sum', q_only.meta)
        eels_only = integrate(pkt.copy_with(haadf=None), {'register_members':True,'axes':['x','q'],'subrange_hi_pct':50,'agg_mode':'mean_valid'}, {})
        np.testing.assert_allclose(eels_only.data, out.data, atol=1e-12)
        with self.assertRaisesRegex(ValueError, 'HAADF'):
            integrate(pkt.copy_with(haadf=None), {'register_members':True,'zlp_method':'cross_correlation','axes':['x']}, {})

    def test_combined_q_and_e_selection_and_single_spatial_member(self):
        pkt, truth = line()
        settings = {'register_members': True, 'axes': ['x', 'q', 'E']}
        out = integrate(pkt, settings, {})
        self.assertEqual(out.axes, [])
        np.testing.assert_allclose(out.data, np.nanmean(truth))
        np.testing.assert_allclose(out.background, 0.2 * out.data)
        self.assertIsNone(out.meta['integration_alignment']['smile_shift_ch'])

        one = pkt.copy_with(data=pkt.data[:1], background=pkt.background[:1],
                            haadf=pkt.haadf[:1], masks={'q_area': pkt.masks['q_area'][:1]})
        settings['axes'] = ['x', 'q']
        out = integrate(one, settings, {})
        self.assertEqual(out.axes, ['E'])
        np.testing.assert_allclose(out.data, np.nanmean(one.data, axis=(0, 1)))
        self.assertIn('未应用', render_integral(out, settings, {})[1]['积分前对齐'])

    def test_partition_means_use_exact_area_membership_and_keep_area_source(self):
        pkt, truth = line()
        out = partition(pkt, dict(register_members=True, connected=False, method='spatial_position', n_regions=2), {})
        np.testing.assert_allclose(out.data, np.nanmean(truth,axis=(0,1)), atol=1e-12)
        for i in range(2):
            np.testing.assert_allclose(out.series[f'area {i+1}'], np.nanmean(truth[2*i:2*i+2],axis=(0,1)), atol=1e-12)
        np.testing.assert_allclose(out.background, out.data*.2, atol=1e-12)
        self.assertIs(out.meta['partition_source'], pkt)
        self.assertEqual(set(out.meta['partition_registered_means']), {'all','area 1','area 2'})

    def test_frame_signed_q_jitter_per_matched_position_and_q_mask(self):
        pkt,_ = line()
        n = 16
        h = np.random.default_rng(72).uniform(1, 10, n)
        offsets = [(0,0),(1,1),(-1,-1)]
        frames = np.full((3,n,24,65),np.nan)
        mask = np.zeros((3,n,24),bool)
        guides = np.full((3,n),np.nan)
        for i,(dx,time_sign) in enumerate(offsets):
            for x in range(n):
                if 0 <= x+dx < n:
                    dq = time_sign * (1 if x%2 else -2)
                    frames[i,x+dx] = move((1+x)*pkt.data[0], dq, i)
                    guides[i,x+dx] = h[x]
                    mask[i,x+dx] = np.arange(24) != 10+dq
        seq = pkt.copy_with(axes=['t','x','q','E'], data=frames, background=frames*.2, haadf=guides, masks={'q':mask})
        settings = dict(refinement_radius=0, max_shift=2)
        with patch.object(large_arrays, 'TILE_VALUES', 50):
            out = _stack_packet(seq,settings,{})
        self.assertEqual(out.meta['frame_stack']['zlp_alignment']['q_range_per_frame'],[[0.,0.],[-2.,1.],[-1.,2.]])
        np.testing.assert_allclose(out.data[2:-2,3:-3,3:-3],3*frames[0,2:-2,3:-3,3:-3])
        np.testing.assert_allclose(out.background,out.data*.2,atol=1e-12)
        self.assertFalse(out.masks['q'][2:-2,10].any())
        self.assertTrue(out.masks['q'][2:-2,9].all())
        opts = {**settings, 'register_members': True, 'axes': ['t'], 'agg_mode': 'sum_valid'}
        via_integral = integrate(seq, opts, {})
        np.testing.assert_array_equal(via_integral.data, out.data)
        np.testing.assert_array_equal(via_integral.background, out.background)
        metrics = render_integral(via_integral, opts, {})[1]
        self.assertIn('跨 t（同叠谱）：Pseudo-Voigt 泊松最大似然', metrics['积分前对齐'])

        # An upstream frame stack is not evidence of alignment by this integral.
        plain = integrate(via_integral, {'axes': ['q']}, {})
        self.assertIs(plain.meta['frame_stack'], via_integral.meta['frame_stack'])
        self.assertEqual(render_integral(plain, {}, {})[1]['积分前对齐'], '关闭（直接积分）')

        # EELS-only temporal registration can use the same guide and backup method as frame_stack.
        eels_only = seq.copy_with(haadf=None)
        backup = {**opts, 'zlp_method': 'cross_correlation'}
        via_backup = integrate(eels_only, backup, {})
        direct = _stack_packet(eels_only, {**backup, 'stack_mode': 'sum'}, {})
        np.testing.assert_array_equal(via_backup.data, direct.data)
        self.assertIn('跨 t（同叠谱）：局部 ZLP 带互相关', render_integral(via_backup, backup, {})[1]['积分前对齐'])

    def test_fractional_q_noise_does_not_require_monotone_time_or_fill_mask_gaps(self):
        pkt,_ = line()
        m = pkt.data[0]
        r = np.full_like(m, np.nan)
        r[:-1] = .65*m[:-1] + .35*m[1:]
        h = np.arange(7.)**2
        data = np.broadcast_to(np.stack([r,m])[:,None],(2,7,*m.shape))
        mask = np.ones(data.shape[:-1],bool)
        mask[1,:,11] = False
        seq = pkt.copy_with(axes=['t','x','q','E'], data=data, haadf=np.stack([h,h]), background=None, masks={'m':mask})
        out = _stack_packet(seq, {'max_shift':0}, {})
        np.testing.assert_allclose(out.meta['frame_stack']['zlp_alignment']['q_range_per_frame'][1],[.35,.35])
        np.testing.assert_allclose(out.data[1], 2*r, atol=1e-11)
        self.assertTrue(out.masks['m'][1,9]); self.assertFalse(out.masks['m'][1,10:12].any())
        with self.assertRaisesRegex(ValueError, '没有共同有效'):
            _stack_packet(seq.copy_with(data=np.repeat(data[:,:,1:2,:],24,axis=2)), {'max_shift':0}, {})
