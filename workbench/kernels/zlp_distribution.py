"""Robust Pseudo-Voigt Poisson-MLE ZLP localization and 4D (q, E) decoupled calibration.

Designed for STEM-EELS and small-convergence-angle momentum-resolved 4D-EELS:
1. Elastic bright-field / Bragg q-channel pooling prevents SNR dilution by dark-field q rows.
2. Analytical Pseudo-Voigt matched-filter coarse scan handles sparse Poisson counts without locking
   onto single-electron shot-noise spikes, while still rejecting ambiguous duplicate peaks.
3. Masked damped Fisher-scoring (Poisson Cash-statistic MLE) recovers sub-channel ZLP centers even
   under ultra-low counts (0/1/2 e-/bin) or flat-top detector saturation clipping.
4. Exposure-shared energy coupling transfers bright-field drift cleanly to off-Bragg q channels,
   and regularized anchor polynomial fitting straightens static spectrometer q-smile aberrations.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .spectral import align_energy


_BINOM5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
_BINOM3 = np.array([0.25, 0.5, 0.25], dtype=np.float64)


@dataclass(frozen=True)
class VoigtPeakFit:
    center: float
    sigma: float
    eta: float
    amplitude: float
    baseline: float
    r2: float
    lo: int
    hi: int
    saturated_bins: int = 0


def _smooth_1d_nan(trace: np.ndarray, kernel: np.ndarray = _BINOM5) -> tuple[np.ndarray, np.ndarray]:
    """Normalized convolution ignoring NaNs; returns (smoothed, valid_weight)."""
    finite = np.isfinite(trace)
    vals = np.where(finite, trace, 0.0)
    w = np.convolve(finite.astype(np.float64), kernel, mode="same")
    s = np.convolve(vals, kernel, mode="same")
    out = np.divide(s, w, out=np.full(trace.shape, np.nan, dtype=np.float64), where=w > 0.2)
    return out, w


def pseudo_voigt_profile(u: np.ndarray, sigma: float | np.ndarray, eta: float | np.ndarray) -> np.ndarray:
    """Unit-height Pseudo-Voigt profile: (1 - eta) * exp(-u^2 / (2*sigma^2)) + eta / (1 + (u/sigma)^2)."""
    s = np.maximum(sigma, 1e-6)
    z2 = (u / s) ** 2
    gauss = np.exp(-0.5 * np.minimum(z2, 700.0))
    lorentz = 1.0 / (1.0 + z2)
    return (1.0 - eta) * gauss + eta * lorentz


def pool_elastic_q(
    qe: np.ndarray,
    lo_search: int,
    hi_search: int,
    *,
    bf_fraction: float = 0.15,
    min_channels: int = 5,
    eligible_q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool bright-field / Bragg elastic q rows without diluting SNR across dark-field q rows.

    Returns `(pooled_trace, anchor_q_mask, q_prominences)`.
    """
    nq, ne = qe.shape
    lo = max(0, int(lo_search))
    hi = min(ne, int(hi_search))
    prom = np.zeros(nq, dtype=np.float64)
    if hi - lo < max(3, min_channels):
        return np.full(ne, np.nan), np.zeros(nq, dtype=bool), prom

    allow = np.ones(nq, dtype=bool) if eligible_q is None else np.asarray(eligible_q, dtype=bool)
    sub = np.asarray(qe[:, lo:hi], dtype=np.float64)
    finite = np.isfinite(sub)
    row_counts = finite.sum(axis=1)
    rows = np.flatnonzero(allow & (row_counts >= min_channels))
    if not rows.size:
        return np.full(ne, np.nan), np.zeros(nq, dtype=bool), prom

    r_sub = sub[rows]
    r_fin = finite[rows]
    if r_fin.all():
        vp = np.pad(r_sub, ((0, 0), (1, 1)), mode="edge")
        sm = 0.25 * vp[:, :-2] + 0.5 * vp[:, 1:-1] + 0.25 * vp[:, 2:]
        med = np.median(r_sub, axis=1)
        p = np.max(sm, axis=1) - med
    else:
        vals = np.where(r_fin, r_sub, 0.0)
        ff = r_fin.astype(np.float64)
        vp = np.pad(vals, ((0, 0), (1, 1)))
        wp = np.pad(ff, ((0, 0), (1, 1)))
        s = 0.25 * vp[:, :-2] + 0.5 * vp[:, 1:-1] + 0.25 * vp[:, 2:]
        w = 0.25 * wp[:, :-2] + 0.5 * wp[:, 1:-1] + 0.25 * wp[:, 2:]
        ok_rows = (w > 0.2).sum(axis=1) >= 3
        sm = np.divide(s, w, out=np.full_like(s, -np.inf), where=w > 0.2)
        med = np.nanmedian(r_sub, axis=1)
        p = np.where(ok_rows, np.max(sm, axis=1) - med, 0.0)
    prom[rows] = np.maximum(0.0, p)

    max_prom = float(prom.max()) if nq else 0.0
    if max_prom <= 0.0:
        return np.full(ne, np.nan), np.zeros(nq, dtype=bool), prom

    thresh = max(float(bf_fraction), 0.01) * max_prom
    anchors = allow & (prom >= thresh)
    if not anchors.any():
        best_q = int(np.argmax(prom))
        anchors[best_q] = True

    selected = qe[anchors]
    sel_finite = np.isfinite(selected)
    counts = sel_finite.sum(axis=0)
    summed = np.sum(selected, axis=0, where=sel_finite, dtype=np.float64)
    # Sum counts across anchor rows so Poisson statistics retain true electron scale;
    # normalize only where partial q rows drop out inside the anchor set.
    n_anchors = int(anchors.sum())
    pooled = np.where(counts > 0, summed * (n_anchors / np.maximum(counts, 1)), np.nan)
    return pooled, anchors, prom


def _detect_flat_top(
    trace: np.ndarray,
    peak_idx: int,
    bg: float,
    *,
    auto_desaturate: bool = True,
    sat_threshold: float = 0.0,
) -> np.ndarray:
    """Return boolean mask of saturated / clipped channels on `trace`."""
    n = len(trace)
    finite = np.isfinite(trace)
    sat = np.zeros(n, dtype=bool)
    if sat_threshold > 0.0:
        sat |= finite & (trace >= sat_threshold)
    if not auto_desaturate:
        return sat

    lo = max(0, peak_idx - 12)
    hi = min(n, peak_idx + 13)
    win = trace[lo:hi]
    win_ok = np.isfinite(win)
    if win_ok.sum() < 5:
        return sat
    top = float(np.max(win[win_ok]))
    prom = top - bg
    if prom <= 0.0:
        return sat

    # Detect contiguous flat-top plateau (>= 3 equal/clipped channels at the apex)
    tol = 1.5e-3 * prom
    near_top = finite & (trace >= top - tol)
    l_idx = r_idx = peak_idx
    if not near_top[peak_idx]:
        local_peaks = np.flatnonzero(near_top[lo:hi])
        if not local_peaks.size:
            return sat
        l_idx = r_idx = lo + int(local_peaks[len(local_peaks) // 2])
    while l_idx > 0 and near_top[l_idx - 1]:
        l_idx -= 1
    while r_idx + 1 < n and near_top[r_idx + 1]:
        r_idx += 1

    plateau_len = r_idx - l_idx + 1
    if plateau_len >= 3:
        # Confirm both flanks actually drop below the plateau (not a completely flat spectrum).
        left_flank = trace[max(0, l_idx - 6):l_idx]
        right_flank = trace[r_idx + 1:min(n, r_idx + 7)]
        lf_ok = left_flank[np.isfinite(left_flank)]
        rf_ok = right_flank[np.isfinite(right_flank)]
        if lf_ok.size and rf_ok.size and lf_ok.min() < top - 0.1 * prom and rf_ok.min() < top - 0.1 * prom:
            sat[l_idx:r_idx + 1] = True
    return sat


def _half_max_bounds(smooth: np.ndarray, peak_idx: int, bg: float, top: float) -> tuple[float, float]:
    """Sub-channel left and right half-maximum crossings around `peak_idx`."""
    half = bg + 0.5 * (top - bg)
    n = len(smooth)

    left = float(peak_idx)
    for i in range(peak_idx, 0, -1):
        v1, v0 = smooth[i], smooth[i - 1]
        if not (np.isfinite(v1) and np.isfinite(v0)):
            left = float(i)
            break
        if v0 <= half <= v1:
            denom = v1 - v0
            left = (i - 1) + ((half - v0) / denom if denom > 1e-12 else 0.5)
            break
    else:
        left = 0.0

    right = float(peak_idx)
    for i in range(peak_idx, n - 1):
        v0, v1 = smooth[i], smooth[i + 1]
        if not (np.isfinite(v0) and np.isfinite(v1)):
            right = float(i)
            break
        if v1 <= half <= v0:
            denom = v0 - v1
            right = i + ((v0 - half) / denom if denom > 1e-12 else 0.5)
            break
    else:
        right = float(n - 1)

    return left, right


def _prominence_and_flanks_ok(
    trace: np.ndarray,
    smooth: np.ndarray,
    peak_idx: int,
    lo_band: int,
    hi_band: int,
    *,
    min_channels: int,
    detection_snr: float,
) -> tuple[bool, float, float]:
    """Validate two-sided peak flanks and robust MAD / Poisson shot-noise SNR."""
    n = len(trace)
    lo_b = max(0, lo_band)
    hi_b = min(n, hi_band)
    inside = trace[lo_b:hi_b]
    core_ok = inside[np.isfinite(inside)]
    if core_ok.size < min_channels:
        return False, 0.0, 0.0

    outside = np.r_[trace[:lo_b], trace[hi_b:]]
    outside_ok = outside[np.isfinite(outside)]
    if outside_ok.size >= min_channels:
        bg = float(np.median(outside_ok))
        mad_sigma = float(1.4826 * np.median(np.abs(outside_ok - bg)))
    else:
        all_ok = trace[np.isfinite(trace)]
        bg = float(np.percentile(all_ok, 15))
        low_half = all_ok[all_ok <= np.median(all_ok)]
        mad_sigma = float(1.4826 * np.median(np.abs(low_half - np.median(low_half)))) if low_half.size >= 3 else 0.0

    sm_val = smooth[peak_idx] if np.isfinite(smooth[peak_idx]) else np.nan
    raw_max = float(core_ok.max())
    top = max(float(sm_val) if np.isfinite(sm_val) else raw_max, raw_max)
    prom = top - bg
    if not np.isfinite(prom) or prom <= 0.0:
        return False, bg, prom

    # Two-flank visibility: require measured values significantly below apex on BOTH sides
    left_seg = trace[max(0, lo_b - 2):peak_idx]
    right_seg = trace[peak_idx + 1:min(n, hi_b + 2)]
    l_ok = left_seg[np.isfinite(left_seg)]
    r_ok = right_seg[np.isfinite(right_seg)]
    flank_ceil = bg + 0.75 * prom
    if not (l_ok.size >= 1 and r_ok.size >= 1 and l_ok.min() < flank_ceil and r_ok.min() < flank_ceil):
        return False, bg, prom

    if detection_snr <= 0.0:
        return True, bg, prom

    # Continuous noise gate (when background has measurable MAD > 0)
    if mad_sigma > 1e-12:
        if (raw_max - bg) <= detection_snr * mad_sigma:
            return False, bg, prom
    elif outside_ok.size >= min_channels:
        # Sparse discrete Poisson regime where >50% of background bins are 0 (MAD == 0):
        # reject single-electron dark noise spikes by requiring integrated net counts
        # across the peak core to exceed Poisson shot-noise threshold.
        bg_nonneg = max(bg, 0.0)
        net_core = float(np.sum(np.maximum(core_ok - bg, 0.0)))
        poisson_noise = np.sqrt(max(core_ok.size * max(bg_nonneg, 0.15), 1.0))
        if raw_max >= 1.0 and net_core < max(detection_snr * poisson_noise, 3.5):
            return False, bg, prom

    return True, bg, prom


def fit_zlp_voigt_1d(
    trace: np.ndarray,
    lo_search: int,
    hi_search: int,
    *,
    seed_ch: float | None = None,
    fixed_halfwidth: int = -1,
    band_floor: int = 16,
    band_fraction: float = 0.12,
    min_channels: int = 5,
    detection_snr: float = 4.0,
    fit_fwhm_factor: float = 1.35,
    auto_desaturate: bool = True,
    sat_threshold: float = 0.0,
    prior_sigma: float | None = None,
    prior_eta: float | None = None,
    reject_ambiguous_twins: bool = True,
    min_r2: float = 0.35,
) -> VoigtPeakFit | None:
    """Fit a single 1D spectrum's ZLP center via Masked Pseudo-Voigt Poisson Maximum Likelihood."""
    trace = np.asarray(trace, dtype=np.float64)
    n = len(trace)
    lo_s = max(0, int(lo_search))
    hi_s = min(n, int(hi_search))
    if hi_s - lo_s < min_channels or np.count_nonzero(np.isfinite(trace[lo_s:hi_s])) < min_channels:
        return None

    # Baseline-subtract before matched filtering so edges don't bias convolution
    finite_all = np.isfinite(trace[lo_s:hi_s])
    base_est = float(np.median(trace[lo_s:hi_s][finite_all]))

    # Local 5-point binomial envelope keeps reference and moving window selection
    # strictly translation- and scale-equivariant; matched filter guides wide searches.
    smooth, _ = _smooth_1d_nan(trace - base_est, _BINOM5)
    smooth += base_est
    if prior_sigma is not None and np.isfinite(prior_sigma) and prior_sigma >= 0.5:
        kr = int(np.clip(np.ceil(2.5 * prior_sigma), 2, 24))
        ku = np.arange(-kr, kr + 1, dtype=np.float64)
        eta_k = float(np.clip(prior_eta if prior_eta is not None else 0.25, 0.0, 1.0))
        kern = pseudo_voigt_profile(ku, float(prior_sigma), eta_k)
        kern /= kern.sum()
        guide_sm, _ = _smooth_1d_nan(trace - base_est, kern)
        guide_sm += base_est
    else:
        guide_sm = smooth

    sub_guide = guide_sm[lo_s:hi_s]
    sub_sm = smooth[lo_s:hi_s]
    if not np.isfinite(sub_guide).any() or not np.isfinite(sub_sm).any():
        return None

    if seed_ch is not None and np.isfinite(seed_ch):
        s_idx = int(np.clip(round(seed_ch), lo_s, hi_s - 1))
        a = max(lo_s, s_idx - band_floor)
        b = min(hi_s, s_idx + band_floor + 1)
        near_sm = smooth[a:b]
        near_idx = a + int(np.nanargmax(near_sm)) if np.isfinite(near_sm).any() else lo_s + int(np.nanargmax(sub_sm))
        max_sm = float(np.nanmax(sub_sm))
        if np.isfinite(smooth[near_idx]) and (smooth[near_idx] - base_est) >= band_fraction * (max_sm - base_est):
            peak_idx = near_idx
        else:
            coarse_idx = lo_s + int(np.nanargmax(sub_guide))
            ca, cb = max(lo_s, coarse_idx - max(3, band_floor // 2)), min(hi_s, coarse_idx + max(3, band_floor // 2) + 1)
            peak_idx = ca + int(np.nanargmax(smooth[ca:cb]))
    else:
        coarse_idx = lo_s + int(np.nanargmax(sub_guide))
        ca, cb = max(lo_s, coarse_idx - max(3, band_floor // 2)), min(hi_s, coarse_idx + max(3, band_floor // 2) + 1)
        peak_idx = ca + int(np.nanargmax(smooth[ca:cb]))

    # Determine elastic envelope bounds around peak_idx
    sm_prom_all = max(0.0, float(smooth[peak_idx] - base_est))
    guide_prom_all = max(0.0, float(guide_sm[peak_idx] - base_est))
    if sm_prom_all <= 0.0:
        return None

    if fixed_halfwidth > 0:
        env_hw = fixed_halfwidth
    else:
        below = np.isfinite(smooth) & ((smooth - base_est) <= band_fraction * sm_prom_all)
        left_out = np.flatnonzero(below[:peak_idx])
        right_out = np.flatnonzero(below[peak_idx + 1:])
        w_l = peak_idx - int(left_out[-1]) if left_out.size else min(peak_idx, band_floor)
        w_r = int(right_out[0]) + 1 if right_out.size else min(n - 1 - peak_idx, band_floor)
        env_hw = max(band_floor, w_l, w_r)

    # Reject ambiguous separated twin peaks ONLY when searching blind without a reference
    # zero-energy seed, and ONLY when another separated peak ties the global maximum.
    if reject_ambiguous_twins and seed_ch is None and guide_prom_all > 0.0:
        max_guide_prom = max(0.0, float(np.nanmax(sub_guide) - base_est))
        if guide_prom_all >= 0.94 * max_guide_prom:
            guard = max(4, min(env_hw, int(round(3.0 * (prior_sigma or 3.0)))))
            twin_mask = np.ones(hi_s - lo_s, dtype=bool)
            g_lo = max(0, (peak_idx - lo_s) - guard)
            g_hi = min(hi_s - lo_s, (peak_idx - lo_s) + guard + 1)
            twin_mask[g_lo:g_hi] = False
            other = sub_guide[twin_mask]
            other_ok = other[np.isfinite(other)]
            if other_ok.size:
                other_prom = float(other_ok.max()) - base_est
                if 0.94 * max_guide_prom <= other_prom <= 1.06 * max_guide_prom:
                    return None

    lo_band = max(0, peak_idx - env_hw)
    hi_band = min(n, peak_idx + env_hw + 1)
    ok_prom, bg, _ = _prominence_and_flanks_ok(
        trace, smooth, peak_idx, lo_band, hi_band,
        min_channels=min_channels, detection_snr=detection_snr,
    )
    if not ok_prom:
        return None

    sat = _detect_flat_top(trace, peak_idx, bg, auto_desaturate=auto_desaturate, sat_threshold=sat_threshold)
    sm_fine, _ = _smooth_1d_nan(trace, _BINOM3)
    top_fine = float(np.nanmax(sm_fine[lo_band:hi_band]))
    x_left, x_right = _half_max_bounds(sm_fine, peak_idx, bg, top_fine)
    mu0 = 0.5 * (x_left + x_right)
    fwhm0 = float(np.clip(x_right - x_left, 1.2, max(4.0, 2.0 * env_hw)))
    sigma0 = float(prior_sigma) if (prior_sigma is not None and sat.any()) else 0.5 * fwhm0
    sigma0 = float(np.clip(sigma0, 0.4, max(2.0, env_hw)))
    eta0 = float(np.clip(prior_eta if (prior_eta is not None and sat.any()) else 0.25, 0.0, 1.0))

    if fixed_halfwidth > 0:
        fit_hw = fixed_halfwidth
    else:
        sat_span = int(np.sum(sat[lo_band:hi_band]))
        base_hw = int(np.ceil(fit_fwhm_factor * fwhm0))
        fit_hw = max(3, base_hw + (sat_span // 2 + 4 if sat_span > 0 else 0))
        fit_hw = min(fit_hw, env_hw)

    w_lo = max(0, int(np.floor(mu0)) - fit_hw)
    w_hi = min(n, int(np.ceil(mu0)) + fit_hw + 1)
    x = np.arange(w_lo, w_hi, dtype=np.float64)
    raw_win = trace[w_lo:w_hi]
    valid = np.isfinite(raw_win) & ~sat[w_lo:w_hi]

    # If tight core was mostly saturated, widen to full elastic band flanks
    if valid.sum() < max(4, min_channels - 1) and (lo_band < w_lo or hi_band > w_hi):
        w_lo, w_hi = lo_band, hi_band
        x = np.arange(w_lo, w_hi, dtype=np.float64)
        raw_win = trace[w_lo:w_hi]
        valid = np.isfinite(raw_win) & ~sat[w_lo:w_hi]

    if valid.sum() < max(4, min_channels - 1) or not np.any(valid[:-1] & valid[1:]):
        return None
    xv = x[valid]
    if not (np.any(xv < mu0) and np.any(xv > mu0)):
        return None

    yv = np.maximum(raw_win[valid] - bg, 0.0)
    y_peak = float(yv.max())
    if y_peak <= 0.0:
        return None

    # Initialize amplitude accounting for possible flat-top truncation
    phi0 = pseudo_voigt_profile(xv - mu0, sigma0, eta0)
    amp0 = float(np.sum(yv * phi0) / max(np.sum(phi0 * phi0), 1e-12))
    amp0 = max(amp0, y_peak)

    # Scale-equivariant Poisson variance floor: exact Poisson MLE at low counts,
    # and invariant under pure multiplicative scaling y -> c * y.
    bg_pos = max(bg, 0.0)
    v_floor = max(bg_pos, 1e-3 * amp0, 1e-9)

    amp, mu, sigma, eta = amp0, float(mu0), sigma0, eta0
    mu_min, mu_max = float(w_lo), float(w_hi - 1)
    sigma_min, sigma_max = 0.35, max(2.5, float(w_hi - w_lo))
    amp_max = 50.0 * max(amp0, float(np.nanmax(trace[lo_band:hi_band]) - bg))

    def deviance(a_p: float, m_p: float, s_p: float, e_p: float) -> float:
        lam = a_p * pseudo_voigt_profile(xv - m_p, s_p, e_p) + v_floor
        pos = yv > 1e-15
        term = lam - yv
        term[pos] -= yv[pos] * np.log(lam[pos] / yv[pos])
        return float(2.0 * np.sum(term))

    cur_dev = deviance(amp, mu, sigma, eta)
    damping = 1e-2

    for _ in range(14):
        u = xv - mu
        s2 = sigma * sigma
        z2 = (u * u) / s2
        g = np.exp(-0.5 * np.minimum(z2, 700.0))
        l = 1.0 / (1.0 + z2)
        phi = (1.0 - eta) * g + eta * l
        model = amp * phi
        lam = np.maximum(model + v_floor, 1e-12)

        d_mu = amp * ((1.0 - eta) * g * (u / s2) + eta * (l * l) * (2.0 * u / s2))
        d_sigma = d_mu * (u / sigma)
        d_eta = amp * (l - g)
        jac = np.column_stack((phi, d_mu, d_sigma, d_eta))

        w = 1.0 / lam
        res = yv - model
        grad = jac.T @ (w * res)
        hess = jac.T @ (w[:, None] * jac)
        diag = np.maximum(np.diag(hess), 1e-9)
        hess_damped = hess + damping * np.diag(diag)

        try:
            step = np.linalg.solve(hess_damped, grad)
        except np.linalg.LinAlgError:
            break

        if not np.all(np.isfinite(step)):
            break

        accepted = False
        alpha = 1.0
        for _ in range(5):
            cand_a = float(np.clip(amp + alpha * step[0], 1e-9, amp_max))
            cand_m = float(np.clip(mu + alpha * step[1], mu_min, mu_max))
            cand_s = float(np.clip(sigma + alpha * step[2], sigma_min, sigma_max))
            cand_e = float(np.clip(eta + alpha * step[3], 0.0, 1.0))
            cand_dev = deviance(cand_a, cand_m, cand_s, cand_e)
            if cand_dev <= cur_dev + 1e-10:
                delta_mu = abs(cand_m - mu)
                amp, mu, sigma, eta, cur_dev = cand_a, cand_m, cand_s, cand_e, cand_dev
                damping = max(1e-4, damping * 0.4)
                accepted = True
                if delta_mu < 1e-6 and abs(alpha * step[2]) < 1e-5:
                    alpha = 0.0
                break
            alpha *= 0.5
        if not accepted:
            damping = min(1e4, damping * 4.0)
        elif alpha == 0.0:
            break

    pred = amp * pseudo_voigt_profile(xv - mu, sigma, eta)
    ss_res = float(np.sum((yv - pred) ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0
    # Low-count Poisson spectra (~10-30 electrons) naturally have shot-noise variance around
    # the smooth curve; compute cosine agreement as well so sparse Poisson peaks aren't penalized.
    denom_cos = float(np.linalg.norm(yv) * np.linalg.norm(pred))
    cos_sim = float(np.dot(yv, pred) / denom_cos) if denom_cos > 1e-15 else 0.0
    quality = max(r2, cos_sim * cos_sim)
    if quality < min_r2:
        return None

    return VoigtPeakFit(
        center=float(mu),
        sigma=float(sigma),
        eta=float(eta),
        amplitude=float(amp),
        baseline=float(bg),
        r2=float(np.clip(quality, 0.0, 1.0)),
        lo=int(lo_band),
        hi=int(hi_band),
        saturated_bins=int(np.sum(sat[w_lo:w_hi])),
    )


def estimate_q_profile_shift(
    ref_profile: np.ndarray,
    mov_profile: np.ndarray,
    *,
    q_limit: int,
    subchannel: bool = True,
) -> float:
    """Estimate diffraction momentum shift dq along q using plateau-safe Voigt center or masked ZNCC."""
    if q_limit <= 0:
        return 0.0
    nq = len(ref_profile)
    r_ok = np.isfinite(ref_profile)
    m_ok = np.isfinite(mov_profile)
    if r_ok.sum() < 3 or m_ok.sum() < 3:
        return np.nan
    r_ptp = float(np.ptp(ref_profile[r_ok]))
    m_ptp = float(np.ptp(mov_profile[m_ok]))
    if r_ptp <= 1e-12 or m_ptp <= 1e-12:
        return np.nan

    # Global masked ZNCC correlates the full q diffraction envelope (robust on broad/speckled
    # displaced-aperture Kikuchi/Bragg bands where a narrow Voigt would chase local speckles).
    from .spectral_ncc import match_windows
    shifts, _ = match_windows(
        ref_profile[None, :], mov_profile[None, :],
        limit=q_limit, min_channels=3, min_overlap=0.35, min_ncc=0.15, subchannel=subchannel,
    )
    if np.isfinite(shifts[0]):
        return float(shifts[0])

    # Fallback when ZNCC rejects a flat-top saturated bright-field q plateau (tied integer lags):
    r_fit = fit_zlp_voigt_1d(
        ref_profile, 0, nq, band_floor=max(3, min(8, nq // 4)),
        min_channels=3, detection_snr=2.0, reject_ambiguous_twins=True, min_r2=0.5,
    )
    if r_fit is not None:
        lo_m = max(0, int(np.floor(r_fit.center)) - q_limit - max(4, int(np.ceil(2.5 * r_fit.sigma))))
        hi_m = min(nq, int(np.ceil(r_fit.center)) + q_limit + max(4, int(np.ceil(2.5 * r_fit.sigma))) + 1)
        m_fit = fit_zlp_voigt_1d(
            mov_profile, lo_m, hi_m, band_floor=max(3, min(8, nq // 4)),
            min_channels=3, detection_snr=2.0, prior_sigma=r_fit.sigma, prior_eta=r_fit.eta,
            reject_ambiguous_twins=True, min_r2=0.5,
        )
        if m_fit is not None:
            dq = m_fit.center - r_fit.center
            if not subchannel:
                dq = float(np.round(dq))
            if abs(dq) <= q_limit:
                return float(dq)
    return np.nan


def fit_q_smile_curve(
    qe_map: np.ndarray,
    lo_search: int,
    hi_search: int,
    *,
    seed_ch: float | None = None,
    poly_deg: int = 2,
    bf_fraction: float = 0.08,
    min_channels: int = 5,
    detection_snr: float = 4.0,
    fit_fwhm_factor: float = 1.35,
    auto_desaturate: bool = True,
    sat_threshold: float = 0.0,
    max_shift_ch: float = 50.0,
) -> tuple[np.ndarray, dict]:
    """Estimate smooth non-isochromaticity ('smile') curve delta_E(q) across momentum axis q.

    Fits Pseudo-Voigt centers ONLY on true elastic q anchors (bright-field & Bragg spots),
    fits a ridge-stabilized low-order polynomial inside the anchor span, and clamps outside
    `[q_anchor_min, q_anchor_max]` to prevent polynomial blow-up in dark-field high-q wings.
    """
    nq, ne = qe_map.shape
    if nq < 4 or poly_deg <= 0:
        return np.zeros(nq, dtype=np.float64), {"applied": False, "anchors": 0}

    bf_trace, anchors, prom = pool_elastic_q(
        qe_map, lo_search, hi_search, bf_fraction=bf_fraction, min_channels=min_channels,
    )
    ref_fit = fit_zlp_voigt_1d(
        bf_trace, lo_search, hi_search, seed_ch=seed_ch,
        min_channels=min_channels, detection_snr=detection_snr,
        fit_fwhm_factor=fit_fwhm_factor, auto_desaturate=auto_desaturate, sat_threshold=sat_threshold,
    )
    if ref_fit is None:
        return np.zeros(nq, dtype=np.float64), {"applied": False, "anchors": 0}

    q_indices = []
    q_centers = []
    q_weights = []
    local_lo = max(0, int(np.floor(ref_fit.center - max_shift_ch - 3.0 * ref_fit.sigma)))
    local_hi = min(ne, int(np.ceil(ref_fit.center + max_shift_ch + 3.0 * ref_fit.sigma)) + 1)

    for q in np.flatnonzero(anchors):
        fit = fit_zlp_voigt_1d(
            qe_map[q], local_lo, local_hi, seed_ch=ref_fit.center,
            min_channels=min_channels, detection_snr=max(2.5, 0.75 * detection_snr),
            fit_fwhm_factor=fit_fwhm_factor, auto_desaturate=auto_desaturate,
            sat_threshold=sat_threshold, prior_sigma=ref_fit.sigma, prior_eta=ref_fit.eta,
        )
        if fit is not None and abs(fit.center - ref_fit.center) <= max_shift_ch:
            q_indices.append(int(q))
            q_centers.append(fit.center)
            q_weights.append(np.sqrt(max(prom[q], 1e-6)) * fit.r2)

    n_anc = len(q_indices)
    if n_anc < 2:
        return np.zeros(nq, dtype=np.float64), {"applied": False, "anchors": n_anc}

    qa = np.asarray(q_indices, dtype=np.float64)
    ca = np.asarray(q_centers, dtype=np.float64)
    wa = np.asarray(q_weights, dtype=np.float64)
    wa /= np.maximum(wa.max(), 1e-12)

    q_min, q_max = float(qa.min()), float(qa.max())
    span_frac = (q_max - q_min) / max(nq - 1, 1)
    # Use higher-degree polynomial only when anchors span a substantial fraction of q
    deg = min(int(poly_deg), n_anc - 1, 1 if span_frac < 0.15 else int(poly_deg))

    q_mid = 0.5 * (q_min + q_max)
    q_half = max(0.5 * (q_max - q_min), 1.0)
    qn = (qa - q_mid) / q_half
    ref_q = int(qa[int(np.argmax(wa))])
    c_ref = float(ca[int(np.argmax(wa))])
    yn = ca - c_ref

    # Weighted ridge polynomial fit: min || W (V c - yn) ||^2 + reg * || c[1:] ||^2
    vander = np.vander(qn, N=deg + 1, increasing=True)
    wv = vander * wa[:, None]
    lhs = wv.T @ wv
    reg_diag = np.zeros(deg + 1, dtype=np.float64)
    reg_diag[1:] = 1e-2 * float(np.sum(wa * wa))
    coeffs = np.linalg.solve(lhs + np.diag(reg_diag), wv.T @ (wa * yn))

    # Clamp normalized q outside [q_min, q_max] so edge dark-field q never extrapolates wildly
    q_all = np.clip(np.arange(nq, dtype=np.float64), q_min, q_max)
    qn_all = (q_all - q_mid) / q_half
    curve = np.vander(qn_all, N=deg + 1, increasing=True) @ coeffs
    # Pin exact reference anchor shift to 0.0; ignore numerical jitter < 0.02 channel
    curve -= curve[ref_q]
    curve = np.clip(curve, -max_shift_ch, max_shift_ch)
    applied = bool(np.ptp(curve) > 0.02)
    if not applied:
        curve = np.zeros(nq, dtype=np.float64)
    return curve, {
        "applied": applied,
        "anchors": n_anc,
        "degree": int(deg),
        "anchor_q_span": [int(q_min), int(q_max)],
        "reference_q": int(ref_q),
        "ptp_shift_ch": float(np.ptp(curve)),
    }


def straighten_packet_q_smile(
    data: np.ndarray,
    background: np.ndarray | None,
    axes: list[str],
    lo_search: int,
    hi_search: int,
    *,
    seed_ch: float | None = None,
    poly_deg: int = 2,
    bf_fraction: float = 0.08,
    min_channels: int = 5,
    detection_snr: float = 4.0,
    fit_fwhm_factor: float = 1.35,
    auto_desaturate: bool = True,
    sat_threshold: float = 0.0,
    max_shift_ch: float = 50.0,
    output_dtype=np.float64,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Straighten static q-axis non-isochromaticity ('smile') across an array containing ('q', 'E')."""
    if "q" not in axes or "E" not in axes or poly_deg <= 0:
        return data, background, {"applied": False, "anchors": 0}
    q_ax, e_ax = axes.index("q"), axes.index("E")
    moved = np.moveaxis(data, (q_ax, e_ax), (-2, -1))
    if moved.ndim > 2:
        lead = tuple(range(moved.ndim - 2))
        finite = np.isfinite(moved)
        counts = finite.sum(axis=lead)
        summed = np.sum(moved, axis=lead, where=finite, dtype=np.float64)
        qe_map = np.divide(summed, counts, out=np.full(moved.shape[-2:], np.nan), where=counts > 0)
    else:
        qe_map = np.asarray(moved, dtype=np.float64)

    curve, info = fit_q_smile_curve(
        qe_map, lo_search, hi_search, seed_ch=seed_ch, poly_deg=poly_deg,
        bf_fraction=bf_fraction, min_channels=min_channels, detection_snr=detection_snr,
        fit_fwhm_factor=fit_fwhm_factor, auto_desaturate=auto_desaturate,
        sat_threshold=sat_threshold, max_shift_ch=max_shift_ch,
    )
    if not info.get("applied"):
        return data, background, info

    shift_grid = np.broadcast_to(curve, moved.shape[:-1])
    aligned = np.moveaxis(align_energy(moved, shift_grid, 0.0, output_dtype=output_dtype), (-2, -1), (q_ax, e_ax))
    aligned_bg = background
    if background is not None:
        bg_moved = np.moveaxis(background, (q_ax, e_ax), (-2, -1))
        aligned_bg = np.moveaxis(align_energy(bg_moved, shift_grid, 0.0, output_dtype=output_dtype), (-2, -1), (q_ax, e_ax))
    return aligned, aligned_bg, info
