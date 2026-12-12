"""Synthetic t-frame stacking, registration, synchronization and recipe contracts."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter

from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition, register_block
from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels import large_arrays
from workbench.kernels.npy_io import AxisCoord, scan_synchronized_directory
from workbench.kernels.spatial import _monotone_path, register_2d, sample_spatial
from workbench.kernels.spectral_ncc import match_windows
from workbench.packet import DataPacket
from workbench.scratch_blocks.frame_stack import BLOCK_SPEC as STACK, _stack_array, _stack_packet


def shifted(array, dy, dx):
    return sample_spatial(array, dy, dx, valid=np.ones(array.shape[:2], bool))[0]


def packet(offsets=((0, 0), (1, -2), (-1, 1))):
    rng = np.random.default_rng(46)
    base = rng.uniform(1, 4, (12, 16))
    haadf = np.stack([shifted(base, -dy, -dx) for dy, dx in offsets])
    data = haadf[..., None, None] * np.array([1., 2.])[None, None, None, :, None] * np.arange(-2., 3.)
    coords = {"t": AxisCoord(.4, 2, "s"), "y": AxisCoord(2, -1, "nm"),
              "x": AxisCoord(-3, 4, "nm"), "q": AxisCoord(.1, -.2, "1/nm"), "E": AxisCoord(.02, -.04, "eV")}
    return DataPacket(sample_id="synthetic", axes=["t", "y", "x", "q", "E"],
        data=data, haadf=haadf, background=data * .1, masks={"area": np.isfinite(haadf)},
        coords=coords, series={"stale": np.ones(5)},
        meta={"partition_labels": np.zeros((3, 12, 16)), "zlp_valid": np.ones((3, 12, 16)),
              "row_shifts_px": np.zeros(12), "zlp_axis_rezeroed": True, "source_role": "measurement"})


def zlp_packet(offsets=((0, 0), (1, -2), (-1, 1))):
    pkt = packet(offsets)
    e = np.arange(65.)
    x, q = np.arange(16)[:, None], np.arange(2)
    peak = 24 + x % 3 + q
    drift = 1.5 * ((x + q) % 3 - 1)  # opposite signs at neighboring spectra
    frames = []
    for i, (dy, dx) in enumerate(offsets):
        shape = np.exp(-.5 * ((e - (peak + i * drift)[..., None]) / 1.6)**2)
        frames.append(shifted(100 * pkt.haadf[0, ..., None, None] * shape, -dy, -dx))
    data = np.stack(frames)
    return pkt.copy_with(data=data, background=pkt.haadf[..., None, None] * np.broadcast_to(e, data.shape),
                         coords={**pkt.coords, 'E': AxisCoord(-.02, .48, 'eV')})


class FrameStackTests(unittest.TestCase):
    def compute(self, pkt=None, *, finalize=True, **params):
        compute = STACK.compute_fn if finalize else _stack_packet
        # Spatial-only fixtures (ramps and single-channel intensities) have no ZLP.
        return compute(pkt if pkt is not None else packet(), {"max_shift": 3, "align_zlp": False, **params}, {})

    def test_default_matches_local_zlp_after_haadf_not_frame_mean_or_absolute_zero(self):
        offsets = [(0, 0), (1, -2), (-1, 1)]
        pkt = zlp_packet(offsets)
        before = pkt.data.copy()
        # Force tiles in position/q and a non-last E axis; preserve native order on return.
        axes = ['E', 'x', 't', 'q', 'y']
        perm = [pkt.axes.index(a) for a in axes]
        permuted = pkt.copy_with(axes=axes, data=pkt.data.transpose(perm), background=pkt.background.transpose(perm),
                                 haadf=pkt.haadf.transpose(2, 0, 1), masks={})
        e = np.arange(pkt.data.shape[-1])
        with patch.object(large_arrays, 'TILE_VALUES', 512):
            for ref, mode in [(0, 'sum'), (1, 'mean')]:
                out = _stack_packet(permuted, {'reference_frame': ref, 'stack_mode': mode, 'max_shift': 3}, {})
                info = out.meta['frame_stack']['zlp_alignment']
                self.assertAlmostEqual(info['max_abs_sample_shift_ch'], (2 - ref) * 1.5)
                self.assertEqual(out.coords['E'], pkt.coords['E'])
                for x in (5, 6):
                    for q in (0, 1):
                        drift = 1.5 * ((x + q) % 3 - 1)
                        for actual, source in [(out.data, pkt.data), (out.background, pkt.background)]:
                            spectra = [np.interp(e + (i - ref) * drift, e, source[i, 6 + dy, x + dx, q],
                                                 left=np.nan, right=np.nan) for i, (dy, dx) in enumerate(offsets)]
                            expected = np.sum(spectra, axis=0) if mode == 'sum' else np.mean(spectra, axis=0)
                            dy, dx = offsets[ref]
                            np.testing.assert_allclose(actual[:, x + dx, q, 6 + dy], expected, atol=1e-10)
        np.testing.assert_array_equal(pkt.data, before)

    def test_fractional_spatial_correspondence_precedes_spectral_ncc_on_line_scan(self):
        x, e = np.arange(12)[:, None], np.arange(51.)
        # Known fractional shift of the spatial mixture, not of either neighbor.
        mov = (80 + 30 * (x % 2)) * np.exp(-.5 * ((e - 21 - 2 * (x % 2)) / 1.7)**2)
        delta = 2.35
        ref = np.stack([5 + 2 * np.interp(e + delta, e, .5 * (row + nxt), right=np.nan)
                        for row, nxt in zip(mov, np.vstack((mov[1:], mov[-1:])))])
        h = np.random.default_rng(5).uniform(1., 8., (2, 12))
        pkt = DataPacket('line', axes=['t', 'z', 'E'], data=np.stack([ref, mov]), haadf=h,
                         coords={'E': AxisCoord(.1, -2., 'eV')})
        match = dict(sample_dy=0., sample_dx=.5, highpass_ncc=.99, search_boundary=False)
        with patch('workbench.scratch_blocks.frame_stack.register_2d', return_value=match):
            out_voigt = _stack_packet(pkt, {}, {})
            out = _stack_packet(pkt, {'zlp_method': 'cross_correlation'}, {})
        moving = .5 * (mov[4] + mov[5])
        expected = ref[4] + np.interp(e + delta, e, moving, left=np.nan, right=np.nan)
        np.testing.assert_allclose(out_voigt.data[4], expected, rtol=5e-3, atol=0.2)
        np.testing.assert_allclose(out.data[4], expected, atol=1e-10)
        self.assertTrue(np.isnan(out.data[-1]).all())

    def test_disconnected_signed_spectral_islands_match_despite_brightest_feature_switch(self):
        # No two finite energy bins are neighbors. The strongest feature changes
        # identity, so neither a center difference nor a continuous fit can pass.
        sites = np.array([6, 8, 11, 14, 17, 19, 22, 24, 27, 30])
        r = np.array([-1., 10., 1., 4., 9.9, 0., 3., -2., 7., 2.])
        m = 2*r + 5
        m[4] += 1
        self.assertNotEqual(r.argmax(), m.argmax())
        data = np.full((2, 10, 2, 41), np.nan)
        for q, drift in enumerate((3, -2)):
            data[0, :, q, sites] = r[:, None]
            data[1, :, q, sites + drift] = m[:, None]
        image = np.tile(np.random.default_rng(8).normal(size=10), (2, 1))
        pkt = DataPacket('islands', axes=['t', 'x', 'q', 'E'], data=data, haadf=image,
                         coords={'E': AxisCoord(.01, -.2, 'eV')})
        out = _stack_packet(pkt, {'max_shift': 0, 'zlp_method': 'cross_correlation'}, {})
        info = out.meta['frame_stack']['zlp_alignment']
        self.assertEqual(info['method'], 'located_zlp_band_ncc')
        self.assertEqual(info['valid_per_frame'], [20, 20])
        self.assertGreater(info['min_accepted_ncc_per_frame'][1], .99)
        fb = _stack_packet(pkt, {'max_shift': 0, 'zlp_ncc_fallback': True}, {})
        np.testing.assert_array_equal(fb.data, out.data)
        for q in range(2):
            expected = np.full(41, np.nan)
            expected[sites] = r + m
            np.testing.assert_array_equal(out.data[5, q], expected)

    def test_fractional_ncc_uses_measured_pairs_and_can_be_disabled(self):
        e = np.arange(49.)
        moving = np.random.default_rng(225).normal(size=e.shape)
        moving[12:20] = np.nan
        ref = 7 + 1.4 * np.interp(e - 1.3, e, moving, left=np.nan, right=np.nan)
        ref[26:31] = np.inf
        args = dict(limit=5, min_channels=5, min_overlap=.5, min_ncc=.7)
        shift, score = match_windows(ref[None], moving[None], subchannel=True, **args)
        np.testing.assert_allclose(shift, [-1.3], atol=1e-10)
        np.testing.assert_allclose(score, [1.])
        integer, coarse = match_windows(ref[None], moving[None], subchannel=False, **args)
        np.testing.assert_array_equal(integer, [-1.])
        self.assertLess(coarse[0], score[0])

    def test_spectral_ncc_rejects_ambiguous_low_quality_and_tiny_overlaps(self):
        rng = np.random.default_rng(21)
        r = rng.normal(size=33)
        periodic = np.tile([0., 4., -1.], 11)
        sparse = np.where(np.arange(33) < 6, r, np.nan)
        refs = np.stack([r, periodic, r, r, r, r])
        movs = np.stack([np.full(33, .1), periodic, sparse, rng.normal(size=33),
                         np.where(np.arange(33) < 2, r, np.inf), r])
        shift, score = match_windows(refs, movs, limit=5, min_channels=5, min_overlap=.5,
                                     min_ncc=.95, subchannel=False)
        np.testing.assert_array_equal(shift, [np.nan] * 5 + [0.])
        np.testing.assert_allclose(score, [np.nan] * 5 + [1.])

    def test_zlp_bad_pairs_do_not_fall_back_or_contaminate_other_q(self):
        pkt = zlp_packet([(0, 0), (1, -2)])
        pkt.data[1, 7, 3, 0] = 4.  # same HAADF location as y=6,x=5 in frame 0
        pkt.data[1, 7, 3, 1, 50] = np.nan
        out = _stack_packet(pkt, {'max_shift': 3}, {})
        self.assertTrue(np.isnan(out.data[6, 5, 0]).all())
        self.assertTrue(np.isnan(out.background[6, 5, 0]).all())
        self.assertTrue(np.isfinite(out.data[6, 5, 1, 24]))
        # q=1 has delta=-1.5: exactly two output channels need missing channel 50.
        self.assertTrue(np.isnan(out.data[6, 5, 1, 51:53]).all())
        self.assertTrue(np.isfinite(out.data[6, 5, 1, [50, 53]]).all())
        self.assertTrue(any('部分 ZLP' in w for w in out.warnings))
        self.assertTrue(np.isfinite(out.haadf[6, 5]))
        self.assertTrue(out.masks['area'][6, 5])
        limited = _stack_packet(pkt, {'max_shift': 3, 'zlp_max_shift_ch': 1}, {})
        self.assertTrue(np.isnan(limited.data[6, 5, 1]).all())
        self.assertTrue(np.isfinite(limited.data[6, 4, 0]).all())  # no local drift
        with self.assertRaisesRegex(ValueError, 'ZLP 匹配后没有共同有效'):
            _stack_packet(pkt.copy_with(data=np.ones_like(pkt.data)), {}, {})

    def test_zlp_unspecified_energy_origin_requires_explicit_window_or_opt_out(self):
        pkt = zlp_packet()
        manual = pkt.copy_with(coords={**pkt.coords, 'E': AxisCoord(1, 0, 'ch')})
        with self.assertRaisesRegex(ValueError, '指定 ZLP 中心通道'):
            _stack_packet(manual, {'max_shift': 3}, {})
        out = _stack_packet(manual, {'zlp_center_ch': 24, 'max_shift': 3}, {})
        calibrated = _stack_packet(pkt, {'max_shift': 3}, {})
        np.testing.assert_array_equal(calibrated.data, out.data)
        raw = self.compute(pkt, finalize=False)
        self.assertGreater(out.data[5, 6, 0, 24], raw.data[5, 6, 0, 24])
        for bad in ({'zlp_center_ch': 999}, {'zlp_halfwidth_ch': 0}, {'zlp_max_shift_ch': -2},
                    {'zlp_min_ncc': 1.1}, {'zlp_min_channels': 2}, {'zlp_min_overlap': 0}, {'zlp_subchannel': 'false'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _stack_packet(pkt, {'max_shift': 3, **bad}, {})

    def test_integer_registration_sums_all_channels_and_companions_without_mutating_input(self):
        pkt = packet()
        before = pkt.data.copy()
        out = self.compute(pkt, finalize=False)
        self.assertEqual(out.axes, ["y", "x", "q", "E"])
        self.assertEqual(out.data.shape, (12, 16, 2, 5))
        self.assertEqual(out.haadf.shape, (12, 16))
        shifts = out.meta["frame_stack"]["sample_shifts_px"]
        np.testing.assert_array_equal(shifts, [[0, 0], [1, -2], [-1, 1]])
        expected = sum(shifted(frame, *s) for frame, s in zip(pkt.data, shifts))
        np.testing.assert_allclose(out.data, expected, equal_nan=True)
        np.testing.assert_allclose(out.background, expected * .1, equal_nan=True)
        np.testing.assert_allclose(out.haadf, sum(shifted(f, *s) for f, s in zip(pkt.haadf, shifts)), equal_nan=True)
        self.assertTrue(np.nanmin(out.data) < 0)
        self.assertTrue(np.isnan(out.data[:, :2]).all())
        self.assertTrue(out.masks["area"][3:8, 4:10].all())
        for axis in out.axes:
            self.assertEqual(out.coords[axis], pkt.coords[axis])
            self.assertIsNot(out.coords[axis], pkt.coords[axis])
        self.assertNotIn("t", out.coords)
        self.assertFalse(out.series)
        for key in ("partition_labels", "zlp_valid", "row_shifts_px"):
            self.assertNotIn(key, out.meta)
        self.assertTrue(out.meta["zlp_axis_rezeroed"])
        self.assertEqual(out.meta["source_role"], "measurement")
        np.testing.assert_array_equal(pkt.data, before)
        self.assertFalse(np.shares_memory(pkt.data, out.data))
        self.assertEqual(pkt.axes[0], "t")
        self.assertEqual(pkt.coords["t"], AxisCoord(.4, 2, "s"))
        figures, metrics, status, reason = STACK.render_fn(out, STACK.default_params(), {})
        self.assertEqual([f.slot_id for f in figures], ["stacked_image", "frame_shift_trace"])
        self.assertTrue(all(f.png_bytes and f.svg_bytes and f.data_arrays for f in figures))
        self.assertEqual(metrics["叠加帧数"], 3)
        self.assertEqual(status, "ok")
        self.assertEqual(reason, "")
        self.assertEqual(out.warnings, [])
        self.assertEqual(out.meta["frame_stack"]["support_policy"], "all_frames_per_channel")

    def test_default_trims_empty_lines_and_preserves_partial_holes_and_coordinates(self):
        pkt = packet()
        pkt.haadf[0,5,5] = np.nan
        full = self.compute(pkt, finalize=False)
        out = self.compute(pkt, trim_empty=False)  # a retired parameter cannot suppress finalization
        rows,cols = np.where((~np.isnan(full.data)).any(axis=(2, 3)))
        ys,xs = slice(rows.min(),rows.max()+1), slice(cols.min(),cols.max()+1)
        self.assertLess(out.data.size,full.data.size)
        np.testing.assert_array_equal(out.data,full.data[ys,xs])
        np.testing.assert_array_equal(out.background,full.background[ys,xs])
        np.testing.assert_array_equal(out.masks['area'],full.masks['area'][ys,xs])
        np.testing.assert_array_equal(out.haadf,full.haadf[ys,xs])
        self.assertTrue(np.isnan(out.haadf).any())
        np.testing.assert_array_equal(out.axis_values('x'),full.axis_values('x')[xs])
        np.testing.assert_array_equal(out.axis_values('y'),full.axis_values('y')[ys])

    def test_mean_reference_choice_and_light_color_changes(self):
        pkt = packet()
        out = self.compute(pkt, reference_frame=1, stack_mode="mean", finalize=False)
        shifts = out.meta["frame_stack"]["sample_shifts_px"]
        np.testing.assert_array_equal(shifts, [[-1, 2], [0, 0], [-2, 3]])
        expected = sum(shifted(f, *s) for f, s in zip(pkt.data, shifts)) / 3
        np.testing.assert_allclose(out.data, expected, equal_nan=True)
        self.assertTrue(any("搜索边界" in w for w in out.warnings))
        self.assertEqual(next(p for p in STACK.params if p.name == "cmap").tier, "light")

    def test_right_drift_is_anchored_to_any_reference_and_allows_plateaus(self):
        offsets = np.array([[0, 0], [1, 2], [-1, 2]])
        pkt = packet(offsets)
        for ref in (0, 1, 2):
            with self.subTest(reference=ref):
                out = self.compute(pkt, reference_frame=ref, x_drift_direction="right", finalize=False)
                info = out.meta["frame_stack"]
                shifts = offsets - offsets[ref]
                self.assertEqual(info["x_drift_direction"], "right")
                np.testing.assert_array_equal(info["sample_shifts_px"], shifts)
                expected = sum(shifted(f, *s) for f, s in zip(pkt.data, shifts))
                np.testing.assert_allclose(out.data, expected, equal_nan=True)
        with self.assertRaisesRegex(ValueError, "单向漂移约束下匹配失败"):
            self.compute(pkt, x_drift_direction="left", min_ncc=.95)

    def test_left_drift_uses_named_x_even_when_x_is_first_spatial_dimension(self):
        offsets = np.array([[0, 0], [1, -1], [-1, -2]])
        pkt = packet(offsets)
        h = pkt.haadf.transpose(2, 0, 1)
        data = pkt.data.transpose(4, 2, 0, 3, 1)
        permuted = pkt.copy_with(axes=["E", "x", "t", "q", "y"], data=data, haadf=h,
                                 background=data * .1, masks={})
        out = self.compute(permuted, x_drift_direction="left", reference_frame=1)
        info = out.meta["frame_stack"]
        self.assertEqual(info["spatial_axes"], ["x", "y"])
        np.testing.assert_array_equal(info["sample_shifts_px"], (offsets - offsets[1])[:, ::-1])
        free = self.compute(pkt, reference_frame=1)
        np.testing.assert_allclose(out.data, free.data.transpose(3, 1, 2, 0), equal_nan=True)

    def test_y_drift_follows_named_rows_and_leaves_x_unconstrained(self):
        for sign, direction in ((1, "down"), (-1, "up")):
            offsets = np.array([[0, 0], [2 * sign, 1], [2 * sign, -1]])
            pkt = packet(offsets)
            with self.subTest(direction=direction):
                data = pkt.data.transpose(4, 2, 0, 3, 1)
                permuted = pkt.copy_with(axes=["E", "x", "t", "q", "y"], data=data,
                                         haadf=pkt.haadf.transpose(2, 0, 1), background=data * .1, masks={})
                out = self.compute(permuted, y_drift_direction=direction, reference_frame=1)
                info = out.meta["frame_stack"]
                self.assertEqual(info["y_drift_direction"], direction)
                np.testing.assert_array_equal(info["sample_shifts_px"], (offsets - offsets[1])[:, ::-1])
                free = self.compute(pkt, reference_frame=1)
                np.testing.assert_allclose(out.data, free.data.transpose(3, 1, 2, 0), equal_nan=True)
        with self.assertRaisesRegex(ValueError, "固定 y=0"):
            self.compute(pkt, spatial_align_axes="x", y_drift_direction="up")

    def test_joint_drift_path_can_choose_a_nonlocal_ncc_winner(self):
        rows = [np.array([[1., 0., 0.]]),
                np.array([[.8, 1.5, -1.5], [.9, 2., -2.]]),
                np.array([[.9, 1.5, -1.5], [.7, 2., -2.], [1., 3., -1.]])]
        path = _monotone_path(rows, np.array([1, -1]), (0, 1))
        np.testing.assert_array_equal(path, [rows[0][0], rows[1][0], rows[2][0]])

    def test_monotonicity_is_enforced_during_subpixel_search_not_just_displacement_sign(self):
        # Both unconstrained shifts are positive and share the same integer match;
        # only the subpixel refinement would introduce a reversal.
        line = 10 + gaussian_filter(np.random.default_rng(98).normal(size=(1, 100)), .85)
        h = np.stack([shifted(line, 0, -x)[0] for x in (0, 2.35, 1.75)])
        pkt = DataPacket(sample_id="subpixel line", axes=["t", "x", "E"], data=h[..., None])
        free = self.compute(pkt)
        old_x = free.meta["frame_stack"]["sample_shifts_px"][:, 1]
        self.assertGreater(old_x[1], old_x[2])
        self.assertGreater(old_x[2], 0.)
        np.testing.assert_array_equal(np.round(old_x), [0, 2, 2])
        # Exercise the mapped projection cache in the no-HAADF path.
        with patch.object(large_arrays, "MAP_BYTES", 1):
            out = self.compute(pkt, x_drift_direction="right")
        info = out.meta["frame_stack"]
        self.assertEqual(info["guide_source"], "EELS intensity")
        np.testing.assert_array_equal(info["sample_shifts_px"][:, 0], 0.)
        x = info["sample_shifts_px"][:, 1]
        self.assertEqual(x[0], 0.)
        self.assertTrue(np.all(np.diff(x) >= 0))
        np.testing.assert_allclose(x[1:], 2., atol=.4)
        with self.assertRaisesRegex(ValueError, "需要输入有命名 x 轴"):
            self.compute(pkt.copy_with(axes=["t", "z", "E"]), x_drift_direction="right")
        with self.assertRaisesRegex(ValueError, "需要输入有命名 y 轴"):
            self.compute(pkt, y_drift_direction="down")
        y_line = pkt.copy_with(axes=["t", "y", "E"])
        y_info = self.compute(y_line, spatial_align_axes="y", y_drift_direction="down").meta["frame_stack"]
        np.testing.assert_array_equal(y_info["sample_shifts_px"], info["sample_shifts_px"])

    def test_named_nonleading_t_nonlast_energy_and_q_specific_masks(self):
        pkt = packet()
        # E,x,t,q,y: no positional assumptions, including companion dimension order.
        data = pkt.data.transpose(4, 2, 0, 3, 1)
        h = pkt.haadf.transpose(2, 0, 1)
        mask = np.isfinite(pkt.data[..., 0]).transpose(2, 0, 3, 1)
        permuted = pkt.copy_with(axes=["E", "x", "t", "q", "y"], data=data,
            background=data * .1, haadf=h, masks={"q_area": mask})
        out = self.compute(permuted)
        standard = self.compute(pkt)
        self.assertEqual(out.axes, ["E", "x", "q", "y"])
        np.testing.assert_allclose(out.data, standard.data.transpose(3, 1, 2, 0), equal_nan=True)
        np.testing.assert_allclose(out.background, out.data * .1, equal_nan=True)
        np.testing.assert_allclose(out.haadf, standard.haadf.T, equal_nan=True)
        self.assertEqual(out.masks['q_area'].shape, (13, 2, 10))
        np.testing.assert_array_equal(out.meta["frame_stack"]["sample_shifts_px"], [[0, 0], [-2, 1], [1, -1]])
        self.assertTrue(STACK.render_fn(out, STACK.default_params(), {})[0])

    def test_subpixel_registration_and_strict_channel_independent_nan_support(self):
        rng = np.random.default_rng(71)
        base = 10 + gaussian_filter(rng.normal(size=(24, 28)), .8)
        offsets = np.array([[0, 0], [.5, -1.3]])
        h = np.stack([shifted(base, -dy, -dx) for dy, dx in offsets])
        data = np.repeat(h[..., None], 4, axis=-1)
        data[1, 10, 10, 0] = np.nan
        pkt = DataPacket(sample_id="subpixel", axes=["t", "y", "x", "E"], data=data, haadf=h)
        out = self.compute(pkt, finalize=False)
        shifts = out.meta["frame_stack"]["sample_shifts_px"]
        np.testing.assert_allclose(shifts[1], offsets[1], atol=.2)
        expected = sum(shifted(f, *s) for f, s in zip(data, shifts))
        np.testing.assert_allclose(out.data, expected, equal_nan=True, atol=1e-12)
        missing = np.isnan(out.data[..., 0]) & np.isfinite(out.data[..., 1])
        self.assertTrue(missing.any(), "one missing channel must not invalidate the other channels")

    def test_tiled_sampling_matches_existing_kernel_and_broadcast_masks_on_disk(self):
        rng = np.random.default_rng(87)
        data = rng.normal(size=(3, 7, 9, 4, 5))
        data[1, 3, 4, 0, 0] = np.nan
        data[2, 4, 4, 1, 1] = np.inf
        shifts = np.array([[0, 0], [1.3, -2.4], [-.5, .2]])
        names = ["t", "y", "x", "q", "E"]
        clean = np.where(np.isfinite(data), data, np.nan)
        expected = sum(shifted(f, *s) for f, s in zip(clean, shifts))
        shared = np.ones((7, 9), bool)
        shared[2:4, 3:5] = False
        expected_mask = np.logical_and.reduce([np.isfinite(shifted(np.where(shared, 1., np.nan), *s)) for s in shifts])
        with patch.object(large_arrays, "TILE_VALUES", 37), patch.object(large_arrays, "MAP_BYTES", 1):
            out = _stack_array(data, names, ["y", "x"], shifts, "sum")
            self.assertIsInstance(out, np.memmap)
            np.testing.assert_allclose(out, expected, equal_nan=True, atol=1e-12)
            mask = _stack_array(shared, ["y", "x"], ["y", "x"], shifts, "sum", mask=True)
            np.testing.assert_array_equal(mask, expected_mask)
        np.testing.assert_array_equal(data[1, 3, 4, 1:], clean[1, 3, 4, 1:])

    def test_eels_only_fallback_line_scan_and_haadf_only(self):
        pkt = packet()
        # A cancelled/flat intensity projection must refuse, not invent shifts.
        with self.assertRaisesRegex(ValueError, "匹配失败"):
            self.compute(pkt.copy_with(haadf=None, data=np.zeros(pkt.data.shape)))
        positive = pkt.copy_with(haadf=None, data=np.abs(pkt.data), background=None)
        out = self.compute(positive)
        self.assertEqual(out.meta["frame_stack"]["guide_source"], "EELS intensity")
        np.testing.assert_array_equal(out.meta["frame_stack"]["sample_shifts_px"], [[0, 0], [1, -2], [-1, 1]])
        line = np.random.default_rng(4).uniform(1, 5, (1, 32))
        h = np.stack([line[0], shifted(line, 0, -2)[0]])
        line_pkt = DataPacket(sample_id="line", axes=["t", "z", "q", "E"],
            data=h[..., None, None] * np.ones((2, 4)), haadf=h, coords={"z": AxisCoord(.2, 1, "nm")})
        out = self.compute(line_pkt)
        self.assertEqual(out.data.shape, (30, 2, 4))
        np.testing.assert_array_equal(out.meta["frame_stack"]["sample_shifts_px"], [[0, 0], [0, 2]])
        self.assertEqual(len(STACK.render_fn(out, STACK.default_params(), {})[0]), 2)
        image_pkt = pkt.copy_with(modality="HAADF", axes=["t", "y", "x"], data=pkt.haadf,
            haadf=pkt.haadf, background=None, masks={})
        image = self.compute(image_pkt, align_zlp=True)
        self.assertEqual(image.axes, ["y", "x"])
        self.assertEqual(image.kind, "image_2d")
        np.testing.assert_array_equal(image.data, image.haadf)

    def test_flat_low_correlation_and_mismatched_companions_refuse_not_skip(self):
        pkt = packet()
        for bad in (pkt.copy_with(haadf=np.ones(pkt.haadf.shape)),
                    pkt.copy_with(haadf=np.full(pkt.haadf.shape, np.nan))):
            with self.subTest(kind="invalid guide"), self.assertRaisesRegex(ValueError, "匹配失败|有效图像"):
                self.compute(bad)
        for patch_values in ({"haadf": np.ones((12, 16))}, {"haadf": np.ones((3, 11, 16))},
                             {"background": np.ones((12, 16))}, {"masks": {"bad": np.ones((2, 4), bool)}}):
            with self.subTest(patch=patch_values.keys()), self.assertRaisesRegex(ValueError, "网格|逐 t 帧"):
                self.compute(pkt.copy_with(**patch_values))
        with self.assertRaisesRegex(ValueError, "相关性不足"):
            self.compute(pkt, max_shift=0, min_ncc=.99)
        with self.assertRaisesRegex(ValueError, "科学信号"):
            self.compute(pkt.copy_with(data=np.full(pkt.data.shape, np.nan)))

    def test_bad_parameters_missing_t_and_single_frame(self):
        pkt = packet()
        for params in ({"reference_frame": 3}, {"reference_frame": 1.5}, {"max_shift": -2},
                       {"stack_mode": "median"}, {"x_drift_direction": "up"}, {"y_drift_direction": "left"},
                       {"min_ncc": float("nan")}, {"min_ncc": True},
                       {"min_overlap": 0}, {"refinement_step": 0}, {"highpass_radius": 0}, {"align_zlp": "false"}):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.compute(pkt, **params)
        no_t = pkt.copy_with(axes=pkt.axes[1:], data=pkt.data[0])
        self.assertFalse(STACK.check_compatibility(no_t)[0])
        self.assertFalse(STACK.check_compatibility(DataPacket(sample_id="tE", axes=["t", "E"], data=np.ones((2, 8))))[0])
        with self.assertRaisesRegex(ValueError, "t 帧轴"):
            self.compute(no_t)
        one = pkt.copy_with(data=pkt.data[:1], haadf=pkt.haadf[:1], background=pkt.background[:1],
                            masks={"area": pkt.masks["area"][:1]})
        out = self.compute(one, align_zlp=True)
        np.testing.assert_array_equal(out.data, one.data[0])
        self.assertTrue(any("仅 1 帧" in w for w in out.warnings))

    def test_spatial_search_caps_each_axis_even_with_a_larger_legacy_limit(self):
        base = np.random.default_rng(81).normal(size=(15, 23))
        for dy, dx in ((7, 0), (0, -11), (8, 0), (0, -12)):
            pkt = DataPacket("axis limits", axes=["t", "y", "x"], modality="HAADF",
                             data=np.stack([base, shifted(base, -dy, -dx)]))
            for limit in (-1, 100):
                with self.subTest(shift=(dy, dx), limit=limit):
                    if abs(dy) > 7 or abs(dx) > 11:
                        with self.assertRaisesRegex(ValueError, "相关性不足"):
                            self.compute(pkt, max_shift=limit, min_ncc=.98)
                        continue
                    out = self.compute(pkt, max_shift=limit, min_ncc=.98)
                    info = out.meta["frame_stack"]
                    self.assertEqual(info["max_allowed_spatial_px_by_axis"], {"y": 7, "x": 11})
                    np.testing.assert_array_equal(info["sample_shifts_px"][1], [dy, dx])
                    self.assertTrue(info["registration"][1]["search_boundary"])

    def test_ncc_refinement_never_exceeds_search_bounds_or_moves_singleton_axis(self):
        ref = np.random.default_rng(71).normal(size=(16, 20))
        moving = shifted(ref, -2, 3)
        result = register_2d(ref, moving, ry=2, rx=3)
        self.assertLessEqual(abs(result["sample_dy"]), 2)
        self.assertLessEqual(abs(result["sample_dx"]), 3)
        self.assertTrue(result["search_boundary"])
        line = ref[:1]
        result = register_2d(line, shifted(line, 0, -1), ry=0, rx=3)
        self.assertEqual(result["sample_dy"], 0)
        self.assertEqual(result["sample_dx"], 1)

    def test_sequence_files_import_stack_and_failed_parameter_update_is_atomic(self):
        pkt = zlp_packet()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / "inputs"
            data_dir.mkdir()
            np.save(data_dir / "Sequence Synchronized EELS 79.npy", pkt.data[..., 0, :])
            np.save(data_dir / "Sequence Synchronized HAADF 79.npy", pkt.haadf)
            for role, axes in (("EELS", ["t", "y", "x", "E"]), ("HAADF", ["t", "y", "x"])):
                metadata = {"is_sequence": True, "spatial_calibrations": [pkt.coords[a].to_dict() for a in axes]}
                (data_dir / f"Sequence Synchronized {role} 79.json").write_text(json.dumps(metadata), encoding="utf-8")
            engine = WorkbenchEngine(root)
            source = engine.add_root_block(item=scan_synchronized_directory(data_dir)[0])
            self.assertEqual(engine.cached_packets[source.node_id].axes, ["t", "y", "x", "E"])
            node = engine.add_child_block(source.node_id, "frame_stack", {"max_shift": 3})
            output = engine.cached_packets[node.node_id]
            expected = self.compute(pkt, align_zlp=True)
            np.testing.assert_array_equal(output.data, expected.data[..., 0, :])
            np.testing.assert_array_equal(output.haadf, expected.haadf)
            self.assertNotIn("t", output.meta["haadf_coordinates"])
            self.assertEqual(output.coords["E"], pkt.coords["E"])
            before = engine.export_recipe_dict()
            with self.assertRaisesRegex(ValueError, "参考帧"):
                engine.update_node_params(node.node_id, {"reference_frame": 99})
            self.assertEqual(engine.export_recipe_dict(), before)
            self.assertIs(engine.cached_packets[node.node_id], output)
            self.assertFalse(list(engine.recipes_dir.iterdir()))
            engine.clear_session()
            del source, node, output, engine

    def test_engine_catalog_schema_native_input_replay_and_downstream_recompute(self):
        load_builtin_blocks()
        pkt = zlp_packet()
        source_id = "test_frame_source"
        register_block(BlockDefinition(source_id, "Test", "ingest", "Synthetic", [], is_root=True,
            compute_fn=lambda p, params, ctx: pkt.copy_with(), render_fn=lambda p, params, ctx: ([], {}, "ok", "")))
        self.addCleanup(lambda: BLOCK_REGISTRY.pop(source_id, None))
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            engine.active_dataset = SimpleNamespace(group_key="synthetic", modality="EELS", to_summary=lambda: {"group_key": "synthetic"})
            root = engine._create_node(source_id, None)
            engine.execute_dirty()
            item = STACK.to_catalog_item(pkt)
            self.assertEqual(item["category_group"], "image")
            self.assertTrue(item["compatible"])
            stack = engine.add_child_block(root.node_id, "frame_stack", {"max_shift": 3})
            integrate = engine.add_child_block(stack.node_id, "eels_spatial_integrate", {"axes": ["y", "x"]})
            state = {n["node_id"]: n for n in engine.serialize_state()["nodes"]}
            schema = {p["name"]: p for p in state[stack.node_id]["params_schema"]}
            self.assertEqual(schema["reference_frame"]["max_val"], 2)
            self.assertEqual(state[stack.node_id]["title"], "叠谱")
            original = engine.cached_packets[stack.node_id]
            engine.update_node_params(stack.node_id, {"cmap": "gray"})
            self.assertIs(engine.cached_packets[stack.node_id], original)
            recipe = engine.export_recipe_dict()
            engine.load_recipe_dict(recipe)
            np.testing.assert_array_equal(engine.cached_packets[stack.node_id].data, original.data)
            before = engine.cached_packets[integrate.node_id].data.copy()
            engine.update_node_params(stack.node_id, {"stack_mode": "mean"})
            np.testing.assert_allclose(engine.cached_packets[integrate.node_id].data, before / 3, equal_nan=True)
            self.assertEqual(engine.cached_packets[integrate.node_id].axes, ["q", "E"])
            self.assertFalse(list(engine.recipes_dir.iterdir()))
        # A read-only original integer mapping must stay native until tile accumulation.
        h = np.random.default_rng(84).integers(1, 100, size=(2, 8, 9), dtype=np.int16)
        h[1] = h[0]
        h.setflags(write=False)
        raw = DataPacket(sample_id="native", axes=["t", "y", "x", "E"], data=h[..., None], haadf=h)
        out = self.compute(raw)
        self.assertEqual(out.data.dtype, np.float64)
        np.testing.assert_array_equal(out.data[..., 0], h[0].astype(float) * 2)
        self.assertEqual(raw.data.dtype, np.int16)
        self.assertFalse(raw.data.flags.writeable)


if __name__ == "__main__":
    unittest.main()
