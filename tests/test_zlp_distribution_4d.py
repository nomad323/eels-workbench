"""Tests for Pseudo-Voigt Poisson-MLE ZLP alignment, 4D decoupled q-sharing, saturation masking, and q-smile."""
from __future__ import annotations

import unittest
import numpy as np

from workbench.blocks.geometry_blocks import _compute_zlp_align
from workbench.blocks.integrate_blocks import _compute_spatial_integrate as integrate
from workbench.kernels import zlp_distribution as zdist
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket
from workbench.scratch_blocks.frame_stack import BLOCK_SPEC as STACK, _stack_packet


class ZlpDistribution4DTests(unittest.TestCase):
    def test_saturated_flat_top_zlp_subchannel_recovery(self):
        e = np.arange(96, dtype=np.float64)
        true_shifts = [0.0, 1.75, -2.35]
        clip_ceiling = 10000.0
        traces = []
        for sh in true_shifts:
            mu = 42.3 + sh
            voigt = 65000.0 * zdist.pseudo_voigt_profile(e - mu, sigma=2.8, eta=0.3) + 12.0
            clipped = np.minimum(voigt, clip_ceiling)
            traces.append(clipped)

        fits = [zdist.fit_zlp_voigt_1d(tr, 0, len(e), seed_ch=42.0) for tr in traces]
        self.assertTrue(all(f is not None and f.saturated_bins >= 5 for f in fits))
        est_shifts = [f.center - fits[0].center for f in fits]
        np.testing.assert_allclose(est_shifts, true_shifts, atol=0.05)

    def test_low_count_poisson_shot_noise_zlp_localization_and_dark_spike_rejection(self):
        rng = np.random.default_rng(2026)
        e = np.arange(80, dtype=np.float64)
        errors = []
        for trial in range(20):
            true_mu = 35.0 + 0.37 * (trial - 10)
            rate = 11.0 * zdist.pseudo_voigt_profile(e - true_mu, sigma=2.2, eta=0.2) + 0.05
            counts = rng.poisson(rate).astype(np.float64)
            fit = zdist.fit_zlp_voigt_1d(counts, 0, len(e))
            self.assertIsNotNone(fit)
            errors.append(fit.center - true_mu)
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        self.assertLess(rmse, 0.35)

        # Single-electron dark noise spike in an otherwise zero Poisson record must be rejected
        dark = np.zeros(80, dtype=np.float64)
        dark[40] = 1.0
        self.assertIsNone(zdist.fit_zlp_voigt_1d(dark, 0, len(e), detection_snr=4.0))

    def test_small_convergence_angle_4d_eels_frame_stack_preserves_phonon_dispersion(self):
        rng = np.random.default_rng(323)
        nt, ny, nx, nq, ne = 3, 4, 5, 40, 96
        e = np.arange(ne, dtype=np.float64)
        q = np.arange(nq, dtype=np.float64)

        # Small convergence semi-angle: elastic ZLP exists ONLY inside bright-field disk q in [18..22]
        bf_profile = np.exp(-0.5 * ((q - 20.0) / 1.3) ** 2)[:, None]
        bf_profile[np.abs(q - 20.0) > 4.0] = 0.0

        # Dispersing phonon branch across ALL q (including off-Bragg high-q where ZLP is absent!)
        phonon_omega = 16.0 + 14.0 * np.sin(np.pi * q / (nq - 1))

        haadf_base = rng.uniform(5.0, 20.0, size=(ny, nx))
        e_drifts = [0.0, 2.4, -1.6]
        frames = np.zeros((nt, ny, nx, nq, ne), dtype=np.float64)
        haadf_seq = np.stack([haadf_base] * nt)

        for t_idx, de in enumerate(e_drifts):
            zlp_center = 28.0 + de
            elastic = 4000.0 * bf_profile * zdist.pseudo_voigt_profile(e[None, :] - zlp_center, 2.1, 0.25)
            phonon = 22.0 * np.exp(-0.5 * ((e[None, :] - (zlp_center + phonon_omega[:, None])) / 1.8) ** 2)
            expected_qe = elastic + phonon + 0.15
            for y in range(ny):
                for x in range(nx):
                    frames[t_idx, y, x] = rng.poisson(expected_qe).astype(np.float64)

        pkt = DataPacket(
            sample_id="small_alpha_4d",
            axes=["t", "y", "x", "q", "E"],
            data=frames,
            haadf=haadf_seq,
            coords={"t": AxisCoord(1.0, 0.0, "s"), "y": AxisCoord(1.0, 0.0, "nm"),
                    "x": AxisCoord(1.0, 0.0, "nm"), "q": AxisCoord(0.05, -1.0, "1/A"),
                    "E": AxisCoord(0.005, -0.14, "eV")},
        )
        out = STACK.compute_fn(pkt, {"max_shift": 0, "q_max_shift_ch": 0}, {})
        zlp_info = out.meta["frame_stack"]["zlp_alignment"]
        self.assertEqual(zlp_info["method"], "voigt_poisson_mle_4d")
        # Every single (y, x, q) spectrum across all 40 q channels stays valid (zero NaN loss at high q!)
        self.assertEqual(zlp_info["valid_per_frame"], [ny * nx * nq] * nt)
        self.assertGreater(sum(zlp_info["shared_position_shift_per_frame"]), 0)

        # Verify off-Bragg phonon dispersion peak positions are preserved, NOT shifted to E=0!
        summed_qe = np.nanmean(out.data[..., 36:80], axis=(0, 1))
        for q_test in (5, 10, 32, 36):
            row = summed_qe[q_test]
            self.assertTrue(np.all(np.isfinite(row)))
            peak_bin = 36 + int(np.argmax(row))
            expected_bin = 28.0 + phonon_omega[q_test]
            self.assertLess(abs(peak_bin - expected_bin), 2.0)

    def test_spatial_integrate_eels_only_and_q_smile_straightening(self):
        ny, nx, nq, ne = 3, 3, 32, 96
        e = np.arange(ne, dtype=np.float64)
        q = np.arange(nq, dtype=np.float64)

        # Parabolic spectrometer non-isochromaticity ("smile") across Gamma (q=16) and Bragg G (q=4, 28)
        smile = 3.2 * ((q - 16.0) / 12.0) ** 2
        q_weights = (
            1.0 * np.exp(-0.5 * ((q - 16.0) / 1.5) ** 2)
            + 0.45 * np.exp(-0.5 * ((q - 4.0) / 1.2) ** 2)
            + 0.45 * np.exp(-0.5 * ((q - 28.0) / 1.2) ** 2)
            + 0.002
        )

        data = np.zeros((ny, nx, nq, ne), dtype=np.float64)
        for y in range(ny):
            for x in range(nx):
                pos_drift = 1.2 * (y - 1) - 0.9 * (x - 1)
                mu_q = 36.0 + pos_drift + smile
                data[y, x] = q_weights[:, None] * 1500.0 * zdist.pseudo_voigt_profile(
                    e[None, :] - mu_q[:, None], sigma=1.8, eta=0.2,
                )

        # Notice haadf=None (EELS-only 4D cube)
        pkt = DataPacket(
            sample_id="smile_4d",
            axes=["y", "x", "q", "E"],
            data=data,
            haadf=None,
            coords={"E": AxisCoord(0.01, -0.36, "eV"), "q": AxisCoord(0.1, -1.6, "1/nm")},
        )
        raw_int = integrate(pkt, {"axes": ["y", "x", "q"], "register_members": False}, {})
        reg_int = integrate(pkt, {"axes": ["y", "x", "q"], "register_members": True, "q_max_shift_ch": 0}, {})

        self.assertEqual(reg_int.meta["registered_sum"]["method"], "voigt_poisson_mle_4d")
        self.assertTrue(reg_int.meta["registered_sum"]["q_smile_correction"]["applied"])
        # Straightening both (y, x) drift and q-smile yields a substantially higher, sharper ZLP apex!
        self.assertGreater(float(np.nanmax(reg_int.data)), 1.25 * float(np.nanmax(raw_int.data)))

        # Backup cross_correlation method remains selectable when HAADF is provided
        pkt_with_h = pkt.copy_with(haadf=np.ones((ny, nx)) * np.arange(1, nx + 1))
        ncc_int = integrate(
            pkt_with_h,
            {"axes": ["y", "x"], "register_members": True, "zlp_method": "cross_correlation", "q_max_shift_ch": 0},
            {},
        )
        self.assertEqual(ncc_int.meta["registered_sum"]["method"], "located_zlp_band_ncc")

    def test_zlp_align_block_voigt_4d_handles_dark_field_q_rows(self):
        ny, nx, nq, ne = 2, 2, 16, 80
        e = np.arange(ne, dtype=np.float64)
        q = np.arange(nq, dtype=np.float64)
        bf = np.where(np.abs(q - 8) <= 1, 1000.0, 0.0)[:, None]
        data = np.ones((ny, nx, nq, ne), dtype=np.float64) * 0.5
        for y in range(ny):
            for x in range(nx):
                mu = 24.0 + 2.0 * y + 1.5 * x
                data[y, x] += bf * np.exp(-0.5 * ((e[None, :] - mu) / 2.0) ** 2)

        pkt = DataPacket(
            sample_id="zlp_4d",
            axes=["y", "x", "q", "E"],
            data=data,
            coords={"E": AxisCoord(0.05, -1.2, "eV"), "q": AxisCoord(0.1, -0.8, "1/nm")},
        )
        # Log-quadratic fails on the 13 off-Bragg flat q rows
        out_lq = _compute_zlp_align(pkt, {"peak_method": "log_quadratic", "search_lo_pct": 5.0, "search_hi_pct": 60.0}, {})
        self.assertLess(out_lq.meta["zlp_good_fraction"], 0.25)

        # Voigt 4D decoupled mode aligns 100% of (y, x, q) spectra cleanly via bright-field anchor
        out_v4d = _compute_zlp_align(pkt, {"peak_method": "voigt_4d", "search_lo_pct": 5.0, "search_hi_pct": 60.0}, {})
        self.assertEqual(out_v4d.meta["zlp_good_fraction"], 1.0)
        self.assertTrue(np.all(out_v4d.meta["zlp_valid"]))

    def test_vertical_superlattice_1d_x_only_y_only_and_none_spatial_frame_stack(self):
        rng = np.random.default_rng(191)
        nt, ny, nx, ne = 4, 8, 36, 48
        x = np.arange(nx, dtype=np.float64)
        e = np.arange(ne, dtype=np.float64)
        # Vertical superlattice: periodic contrast along x, featureless noise along y
        base_x = 1.0 + 0.15 * np.sin(2.0 * np.pi * x / 11.0) + 0.08 * np.cos(2.0 * np.pi * x / 17.0)
        true_dx = [0.0, -1.2, -2.5, -3.8]
        haadf = np.stack([
            np.broadcast_to(np.interp(x - dx, x, base_x, left=np.nan, right=np.nan), (ny, nx))
            + rng.normal(0.0, 0.025, size=(ny, nx))
            for dx in true_dx
        ])
        # Pad valid edge with smooth extension so all frames remain finite on input
        for t_idx, dx in enumerate(true_dx):
            haadf[t_idx] = np.interp(x[None, :] - dx, x, base_x) + rng.normal(0.0, 0.025, size=(ny, nx))

        eels = np.zeros((nt, ny, nx, ne), dtype=np.float64)
        for t_idx in range(nt):
            eels[t_idx] = haadf[t_idx, ..., None] * 500.0 * np.exp(-0.5 * ((e - (20.0 - 1.5 * t_idx)) / 2.0) ** 2)

        pkt = DataPacket(
            sample_id="superlattice",
            axes=["t", "y", "x", "E"],
            data=eels,
            haadf=haadf,
            coords={"t": AxisCoord(1.0, 0.0, "s"), "y": AxisCoord(3.0, 0.0, "nm"),
                    "x": AxisCoord(3.0, 0.0, "nm"), "E": AxisCoord(0.01, -0.20, "eV")},
        )
        out_x = STACK.compute_fn(pkt, {"spatial_align_axes": "x"}, {})
        shifts = out_x.meta["frame_stack"]["sample_shifts_px"]
        # dy is strictly locked at 0 -> all 8 y rows survive without vertical cropping!
        np.testing.assert_array_equal(shifts[:, 0], 0.0)
        self.assertEqual(out_x.data.shape[0], ny)
        np.testing.assert_allclose(shifts[:, 1], true_dx, atol=0.35)

        # Horizontal superlattice: y has periodic contrast, x is featureless -> y-only locks dx == 0
        pkt_y = pkt.copy_with(
            axes=["t", "y", "x", "E"],
            data=np.swapaxes(eels, 1, 2),
            haadf=np.swapaxes(haadf, 1, 2),
        )
        out_y = STACK.compute_fn(pkt_y, {"spatial_align_axes": "y"}, {})
        shifts_y = out_y.meta["frame_stack"]["sample_shifts_px"]
        np.testing.assert_array_equal(shifts_y[:, 1], 0.0)
        self.assertEqual(out_y.data.shape[1], ny)
        np.testing.assert_allclose(shifts_y[:, 0], true_dx, atol=0.35)

        # Completely uniform zero-contrast HAADF succeeds cleanly when spatial_align_axes='none'
        flat_pkt = pkt.copy_with(haadf=np.ones_like(haadf))
        out_none = STACK.compute_fn(flat_pkt, {"spatial_align_axes": "none"}, {})
        np.testing.assert_array_equal(out_none.meta["frame_stack"]["sample_shifts_px"], 0.0)
        self.assertEqual(out_none.data.shape[:2], (ny, nx))

        with self.assertRaisesRegex(ValueError, "固定 x=0"):
            STACK.compute_fn(pkt, {"spatial_align_axes": "y", "x_drift_direction": "left"}, {})

    def test_uncalibrated_zero_origin_offset_does_not_drop_pixels_via_dark_noise_q_trap(self):
        nt, ny, nx, nq, ne = 2, 2, 4, 24, 128
        e = np.arange(ne, dtype=np.float64)
        q = np.arange(nq, dtype=np.float64)
        # Calibrated E=0 claims channel 15, while true ZLP sits far away at channel 92!
        bf = np.where((q >= 10) & (q <= 13), 120.0, 0.0)[:, None]
        frames = np.zeros((nt, ny, nx, nq, ne), dtype=np.float64)
        for t_idx, de in enumerate((0.0, -12.0)):
            frames[t_idx] = bf * zdist.pseudo_voigt_profile(e[None, :] - (92.0 + de), sigma=2.2, eta=0.2)
        # Inject a 1-count off-axis dark-noise electron right at the nominal E=0 channel 15 on q=22!
        frames[0, 0, 1, 22, 15] = 1.0
        frames[0, 1, 2, 2, 16] = 2.0

        haadf = np.broadcast_to(np.arange(1.0, ny * nx + 1.0).reshape(ny, nx), (nt, ny, nx)).copy()
        pkt = DataPacket(
            sample_id="offset_zlp",
            axes=["t", "y", "x", "q", "E"],
            data=frames,
            haadf=haadf,
            coords={"t": AxisCoord(1.0, 0.0, "s"), "y": AxisCoord(1.0, 0.0, "nm"),
                    "x": AxisCoord(1.0, 0.0, "nm"), "q": AxisCoord(1.0, 0.0, "ch"),
                    "E": AxisCoord(0.001, -0.015, "eV")},
        )
        out = STACK.compute_fn(pkt, {"spatial_align_axes": "none", "q_max_shift_ch": 0}, {})
        zlp = out.meta["frame_stack"]["zlp_alignment"]
        # Zero dropped pixels: all ny * nx * nq spectra succeed!
        self.assertEqual(zlp["valid_per_frame"], [ny * nx * nq, ny * nx * nq])
        self.assertEqual(out.warnings, [])
        self.assertTrue(np.isfinite(out.data[:, :, :, 75:110]).all())

        # Also verify non-cyclic q detector edge shift (dq != 0) does not emit false-positive ZLP failure warning
        frames_q = frames.copy()
        q_env_0 = 10.0 + 110.0 * np.exp(-0.5 * ((q - 11.5) / 2.2) ** 2)[:, None]
        q_env_1 = 10.0 + 110.0 * np.exp(-0.5 * ((q - (11.5 - 2.35)) / 2.2) ** 2)[:, None]
        frames_q[0] = q_env_0 * zdist.pseudo_voigt_profile(e[None, :] - 92.0, sigma=2.2, eta=0.2)
        frames_q[1] = q_env_1 * zdist.pseudo_voigt_profile(e[None, :] - 80.0, sigma=2.2, eta=0.2)
        frames_q[0, 0, 1, 22, 15] = 1.0
        out_q = STACK.compute_fn(pkt.copy_with(data=frames_q), {"spatial_align_axes": "none"}, {})
        self.assertEqual(out_q.warnings, [])
        self.assertEqual(out_q.meta["frame_stack"]["zlp_alignment"]["valid_per_frame"],
                         out_q.meta["frame_stack"]["zlp_alignment"]["in_q_bounds_per_frame"])


if __name__ == "__main__":
    unittest.main()
