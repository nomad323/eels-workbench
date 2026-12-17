"""Fractional channel integration, Pearson VII + bounded soft-L1 fitting, Power-Law, Fourier-Log, and KK."""
from __future__ import annotations

from dataclasses import dataclass
import operator
import numpy as np

from .large_arrays import empty_output, reduce_array
from .spectral import _spectrum_tiles, align_energy


def _grid(energy: np.ndarray) -> tuple[np.ndarray, float]:
    e = np.asarray(energy, dtype=np.float64)
    if e.ndim != 1 or e.size < 2 or not np.all(np.isfinite(e)):
        raise ValueError("Expected a finite 1D energy axis with >= 2 channels")
    de = float(np.median(np.diff(e)))
    if de <= 0 or not np.allclose(np.diff(e), de, rtol=1e-5, atol=1e-9):
        raise ValueError("Uniform increasing channel centers required")
    return e, de


@dataclass(frozen=True)
class WindowIntegral:
    """Fractional uniform-channel integration of counts/channel; outside-window NaNs ignored."""
    channels: int
    indices: np.ndarray
    weights: np.ndarray

    @classmethod
    def prepare(cls, energy: np.ndarray, window: tuple[float, float]) -> "WindowIntegral":
        e, de = _grid(energy)
        lo, hi = float(window[0]), float(window[1])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi < lo:
            raise ValueError("Expected finite ordered integration bounds")
        weights = np.maximum(0.0, np.minimum(e + de / 2.0, hi) - np.maximum(e - de / 2.0, lo)) / de
        indices = np.flatnonzero(weights > 0)
        weights = weights[indices]
        indices.setflags(write=False)
        weights.setflags(write=False)
        return cls(len(e), indices, weights)

    def apply(self, counts: np.ndarray) -> np.ndarray:
        a = np.asarray(counts)
        if a.ndim == 0 or a.shape[-1] != self.channels:
            raise ValueError("Counts must match the prepared energy axis")
        if self.indices.size == 0:
            return np.zeros(a.shape[:-1], dtype=np.float64)
        out = empty_output(a.shape[:-1])
        contiguous = np.all(np.diff(self.indices) == 1)
        selected_channels = slice(self.indices[0], self.indices[-1] + 1) if contiguous else self.indices
        # Budget the working set by the selected channels, not the full spectrum.
        for tile in _spectrum_tiles(a.shape[:-1] + (len(self.indices),)):
            selected = np.multiply(a[tile][..., selected_channels], self.weights, dtype=np.float64)
            out[tile] = np.sum(selected, axis=-1)
        return out


def strict_axis_sum(
    a: np.ndarray,
    axes_to_sum: tuple[int, ...],
    mode: str = "mean_valid",
) -> np.ndarray:
    """Aggregate over selected spatial/momentum axes while respecting NaN support."""
    return reduce_array(a, axes_to_sum, mode)


# --- Pearson VII + Bounded Soft-L1 Solver ---

def pearson(e: np.ndarray, p: np.ndarray, unit: float, beta=2.) -> np.ndarray:
    amp = np.exp(p[0])
    center = p[1] * unit
    width = np.exp(p[2]) * unit
    m = np.exp(p[3])
    ratio = np.exp(p[4]) if len(p) > 4 else 1.0
    w = np.where(e > center, width * ratio, width)
    if beta != 2.:
        return amp * (1. + np.expm1(np.log(2.) / m) * np.abs(2. * (e - center) / w) ** beta) ** (-m)
    return amp * (1.0 + 4.0 * np.expm1(np.log(2.0) / m) * ((e - center) / w) ** 2) ** (-m)


def pearson_jacobian(e: np.ndarray, p: np.ndarray, unit: float, beta=2.) -> np.ndarray:
    e = np.asarray(e, dtype=np.float64)
    g = pearson(e, p, unit, beta)
    m = np.exp(p[3])
    width = np.exp(p[2]) * unit
    center = p[1] * unit
    right = e > center
    ratio = np.exp(p[4]) if len(p) > 4 else 1.0
    w = width * np.where(right, ratio, 1.0)
    z = (e - center) / w
    h = np.log(2.0) / m
    t = np.expm1(h)
    if beta == 2.:
        q = 1.0 + 4.0 * t * z * z
        dw = 8.0 * m * t * z * z / q
        dc = 8.0 * m * t * z / (w * q) * unit
        dm = -m * np.log(q) + 4.0 * m * z * z * h * np.exp(h) / q
    else:
        power = np.abs(2 * z) ** beta
        q = 1. + t * power
        dw = beta * m * t * power / q
        dc = np.divide(dw * unit, e - center, out=np.zeros_like(dw), where=e != center)
        dm = -m * np.log(q) + m * power * h * np.exp(h) / q
    columns = [np.ones_like(e), dc, dw, dm]
    if len(p) > 4:
        columns.append(dw * right)
    return np.stack(columns, axis=-1) * g[..., None]


def soft_l1(r: np.ndarray) -> float:
    return float(np.sum(2.0 * (np.sqrt(1.0 + r * r) - 1.0)))


def bounded_robust(fun, start, lo, hi, iterations: int = 800, jac=None) -> tuple[np.ndarray, dict]:
    iterations = operator.index(iterations)
    start, lo, hi = (np.asarray(v, dtype=np.float64) for v in (start, lo, hi))
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    p = np.clip(start, lo, hi)
    r = np.asarray(fun(p), dtype=np.float64)
    score, damping = soft_l1(r), 0.01
    accepted, converged, stop_reason = 0, False, "iteration limit"

    for iteration in range(iterations):
        if jac is None:
            cols = []
            for k in range(len(p)):
                if lo[k] == hi[k]:
                    cols.append(np.zeros_like(r))
                    continue
                step = 2e-5 * max(1.0, abs(p[k]))
                q = p.copy()
                q[k] = min(hi[k], p[k] + step)
                if q[k] == p[k]:
                    q[k] = max(lo[k], p[k] - step)
                cols.append((fun(q) - r) / (q[k] - p[k]))
            J = np.stack(cols, axis=-1)
        else:
            J = np.asarray(jac(p), dtype=np.float64)

        robust_w = 1.0 / np.sqrt(1.0 + r * r)
        H = J.T @ (robust_w[:, None] * J)
        g = J.T @ (robust_w * r)
        diag = np.maximum(np.diag(H), 1e-9)

        active = ((p <= lo + 1e-8) & (g > 0)) | ((p >= hi - 1e-8) & (g < 0)) | (lo == hi)
        free = ~active
        if not free.any():
            converged, stop_reason = True, "all feasible directions active"
            break
        delta = np.zeros_like(p)
        try:
            delta[free] = np.linalg.solve(
                H[np.ix_(free, free)] + damping * np.diag(diag[free]), -g[free]
            )
        except np.linalg.LinAlgError:
            damping *= 10.0
            continue
        q = np.clip(p + delta, lo, hi)
        rr = fun(q)
        ss = soft_l1(rr)
        if ss < score:
            change = score - ss
            p, r, score = q, rr, ss
            accepted += 1
            damping = max(damping / 2.0, 1e-8)
            if np.max(np.abs(delta)) < 1e-7 or change < 1e-9 * (1.0 + score):
                converged, stop_reason = True, "step/objective tolerance"
                break
        else:
            damping = min(damping * 5.0, 1e12)
        if damping >= 1e12:
            stop_reason = "damping limit"
            break

    return p, {
        "objective": score,
        "iterations": iteration + 1,
        "accepted_steps": accepted,
        "converged": converged,
        "stop_reason": stop_reason,
    }


def fit_pearson_background_1d(
    e: np.ndarray,
    y: np.ndarray,
    fit_windows: list[tuple[float, float]],
    asymmetric: bool = True,
    neg_penalty: float = 4.0,
    *,
    excluded=None,
    beta=2.,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit Pearson VII; excluded channels cannot influence the seed or constant floor."""
    e = np.asarray(e, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not 2 <= beta <= 8:
        raise ValueError("平顶指数须在 2–8 之间")
    use = np.zeros(len(e), dtype=bool)
    for lo_w, hi_w in fit_windows:
        use |= (e >= lo_w) & (e <= hi_w)
    support = np.isfinite(y)
    if excluded is not None:
        support &= ~excluded
    use &= support
    if np.count_nonzero(use) < 6:
        raise ValueError("Need at least 6 finite channels inside Pearson fit windows")

    steps = np.diff(e)
    if not np.isfinite(e).all() or not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError("Pearson 拟合需要有限、严格单调的能量轴")
    de = float(np.median(np.abs(steps)))
    unit = max(de, 1e-3)
    peak_idx = int(np.argmax(np.where(support, y, -np.inf)))
    c0 = float(e[peak_idx])
    baseline = float(np.nanpercentile(y[support], 5))
    peak_amp = max(float(y[peak_idx] - baseline), 1.0)
    fwhm_est = max(4.0 * de, float(np.ptp(e)) * 0.03)

    lo = np.array([np.log(peak_amp) - 5.0, (c0 - 5.0 * fwhm_est) / unit, np.log(de / unit), np.log(0.55), np.log(0.5)])
    hi = np.array([np.log(peak_amp) + 3.0, (c0 + 5.0 * fwhm_est) / unit, np.log(np.ptp(e) / unit), np.log(10.0), np.log(2.0)])
    p0 = np.array([np.log(peak_amp), c0 / unit, np.log(fwhm_est / unit), np.log(2.0), 0.0])
    if not asymmetric:
        lo, hi, p0 = lo[:-1], hi[:-1], p0[:-1]

    xx, yy = e[use], y[use]
    sigma = np.sqrt(np.maximum(np.abs(yy), 1.0))

    def fun(p):
        pred = baseline + pearson(xx, p, unit, beta)
        res = (pred - yy) / sigma
        return res * np.where(pred > yy, neg_penalty, 1.0)

    def jac(p):
        pred = baseline + pearson(xx, p, unit, beta)
        raw = pearson_jacobian(xx, p, unit, beta)
        factor = np.where(pred > yy, neg_penalty, 1.0) / sigma
        return raw * factor[:, None]

    best_p, info = bounded_robust(fun, p0, lo, hi, iterations=600, jac=jac)
    bg = baseline + pearson(e, best_p, unit, beta)
    bg[~np.isfinite(y)] = np.nan
    residual = y - bg
    info.update(
        center=float(best_p[1] * unit),
        fwhm_left=float(np.exp(best_p[2]) * unit),
        fwhm_right=float(np.exp(best_p[2] + (best_p[4] if asymmetric else 0.)) * unit),
        at_bound=bool(np.any((best_p == lo) | (best_p == hi))),
        shape_m=float(np.exp(best_p[3])),
        peak_height=float(np.exp(best_p[0])), beta=float(beta),
        baseline=baseline,
    )
    return bg, residual, info


def fit_powerlaw_background(
    e: np.ndarray,
    spectra: np.ndarray,
    bg_window: tuple[float, float],
    *, bg_windows: list[tuple[float, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Vectorized log-linear Power-Law background A * E^(-r) across 1D/2D/3D spectra."""
    e = np.asarray(e, dtype=np.float64)
    arr = np.asarray(spectra)
    lo, hi = float(bg_window[0]), float(bg_window[1])
    if lo <= 0:
        # Shift relative to minimum if operating in uncalibrated channel mode or near zero
        e_eff = e - min(0.0, float(e[0])) + 1.0
        lo_eff = lo - min(0.0, float(e[0])) + 1.0
        hi_eff = hi - min(0.0, float(e[0])) + 1.0
    else:
        e_eff, lo_eff, hi_eff = e, lo, hi

    mask = (e_eff >= lo_eff) & (e_eff <= hi_eff)
    if bg_windows is not None:
        if any(a <= 0 or a >= b or not np.isfinite([a, b]).all() for a, b in bg_windows):
            raise ValueError("Power-law 绝对拟合窗须满足 0 < 起点 < 终点")
        mask = np.zeros(e.shape, bool)
        for a, b in bg_windows:
            mask |= (e >= a) & (e <= b)
    if np.count_nonzero(mask) < 4:
        raise ValueError("Power-law fit window must contain at least 4 channels")

    lx = np.log(e_eff[mask])
    lx_mean = float(np.mean(lx))
    dx = lx - lx_mean
    denom = float(np.dot(dx, dx))

    eval_mask = e_eff >= lo_eff
    eval_log = np.log(e_eff[eval_mask])
    post_mask = e_eff > hi_eff
    background = empty_output(arr.shape)
    net = empty_output(arr.shape)
    parameters = np.empty(arr.shape[:-1] + (2,))
    negatives = post_count = 0
    for tile in _spectrum_tiles(arr.shape):
        part = np.asarray(arr[tile], dtype=np.float64)
        background[tile].fill(np.nan)
        net[tile].fill(np.nan)
        flat = part.reshape(-1, arr.shape[-1])
        sub = flat[:, mask]
        if bg_windows is None:
            # The legacy percentage window keeps its historical positive floor.
            ly = np.log(np.maximum(np.where(np.isfinite(sub), sub, 1e-9), 1e-9))
            ymean = np.mean(ly, axis=-1)
            slope = np.sum((ly - ymean[:, None]) * dx, axis=-1) / max(denom, 1e-12)
            xmean = lx_mean
        else:
            valid = np.isfinite(sub) & (sub > 0)
            n = valid.sum(axis=1)
            xmean = np.divide((valid * lx).sum(axis=1), n, out=np.full(len(flat), np.nan), where=n >= 4)
            logs = np.log(np.where(valid, sub, 1.))
            ymean = np.divide(logs.sum(axis=1), n, out=np.full(len(flat), np.nan), where=n >= 4)
            delta = lx[None, :] - xmean[:, None]
            denominator = np.where(valid, delta ** 2, 0.).sum(axis=1)
            slope = np.divide(np.where(valid, delta * (logs - ymean[:, None]), 0.).sum(axis=1), denominator,
                              out=np.full(len(flat), np.nan), where=(n >= 4) & (denominator > 0))
        r_exp = np.clip(-slope, 0.1, 12.0)
        log_a = ymean + r_exp * xmean
        bg_eval = log_a[:, None] - r_exp[:, None] * eval_log
        np.exp(bg_eval, out=bg_eval)
        if bg_windows is not None:
            bg_eval[~np.isfinite(flat[:, eval_mask])] = np.nan
        background[tile][..., eval_mask] = bg_eval.reshape(part.shape[:-1] + eval_log.shape)
        np.subtract(part, background[tile], out=net[tile], where=eval_mask)
        post = net[tile][..., post_mask]
        finite = np.isfinite(post)
        negatives += np.count_nonzero((post < 0) & finite)
        post_count += np.count_nonzero(finite)
        parameters[tile] = np.stack((log_a, r_exp), axis=-1).reshape(part.shape[:-1] + (2,))

    return background, net, {
        "median_exponent_r": float(np.nanmedian(parameters[..., 1])),
        "negative_post_edge_fraction": round(negatives / post_count, 4) if post_count else 0.,
        "fit_channels": int(np.count_nonzero(mask)),
        "parameters": parameters,
        "energy_shift": 1. - min(0., float(e[0])) if lo <= 0 else 0.,
    }


@dataclass(frozen=True)
class FiniteCellKK:
    """Finite-band piecewise-constant Cauchy PV KK operator (fixes boundary float check with isclose)."""
    kernel: np.ndarray
    weights: np.ndarray

    @classmethod
    def prepare(
        cls,
        left: np.ndarray,
        right: np.ndarray,
        evaluation: np.ndarray | None = None,
    ) -> "FiniteCellKK":
        left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
        if left.ndim != 1 or not left.size or right.shape != left.shape:
            raise ValueError("Expected matching nonempty cell endpoints")
        if not np.all(np.isfinite(left) & np.isfinite(right) & (left > 0) & (right > left)):
            raise ValueError("Cells must have finite 0 < left < right")
        e = (left + right) / 2.0 if evaluation is None else np.asarray(evaluation, dtype=np.float64)
        if e.ndim != 1 or not np.all(np.isfinite(e) & (e >= 0)):
            raise ValueError("Expected finite nonnegative evaluation energies")
        kernel = empty_output((len(e), len(left)))
        lsq, rsq = left ** 2, right ** 2
        for tile in _spectrum_tiles(kernel.shape):
            centers = e[tile][:, None]
            if np.isclose(centers, left, rtol=0.0, atol=1e-12).any() or np.isclose(
                    centers, right, rtol=0.0, atol=1e-12).any():
                raise ValueError("PV evaluation must not lie on or near a cell boundary")
            esq = centers ** 2
            block = kernel[tile]
            np.subtract(rsq, esq, out=block)
            np.divide(block, lsq - esq, out=block)
            np.abs(block, out=block)
            np.maximum(block, 1e-300, out=block)
            np.log(block, out=block)
            block /= np.pi
        weights = 2.0 / np.pi * np.log(right / left)
        kernel.setflags(write=False)
        weights.setflags(write=False)
        return cls(kernel, weights)

    def apply(self, loss: np.ndarray, *, zero_nonfinite=False, out=None) -> tuple[np.ndarray, np.ndarray]:
        loss = np.asarray(loss)
        if loss.ndim == 0 or loss.shape[-1] != len(self.weights):
            raise ValueError("Loss must match the prepared cells")
        moment = empty_output(loss.shape[:-1])
        if out is None:
            out = empty_output(loss.shape[:-1] + (len(self.kernel),))
        for tile in _spectrum_tiles(loss.shape[:-1] + (max(len(self.weights), len(self.kernel)),)):
            part = np.asarray(loss[tile], dtype=np.float64)
            if zero_nonfinite:
                part = np.where(np.isfinite(part), part, 0.)
            moment[tile] = np.sum(part * self.weights, axis=-1)
            np.matmul(part, self.kernel.T, out=out[tile])
        return out, moment


def fourier_log_deconv(
    a: np.ndarray,
    e: np.ndarray,
    zlp_window: tuple[float, float] = (-2.0, 2.0),
    damping_ratio: float = 0.01,
) -> tuple[np.ndarray, dict]:
    """Regularized finite-band Fourier-log single-scattering deconvolution."""
    a = np.asarray(a)
    e, de = _grid(e)
    if not a.ndim or a.shape[-1] != len(e):
        raise ValueError('Spectra must match the energy axis')
    iz = int(np.argmin(np.abs(e)))
    zmask = (e >= zlp_window[0]) & (e <= zlp_window[1])
    if np.count_nonzero(zmask) < 3:
        raise ValueError("ZLP window must cover at least 3 channels around E=0")

    out = empty_output(a.shape)
    nfft = int(2 ** np.ceil(np.log2(len(e) * 2)))
    shifts_idx = (np.arange(len(e)) - iz) % nfft
    thickness = []
    for tile in _spectrum_tiles(a.shape[:-1] + (nfft,)):
        part = np.asarray(a[tile], dtype=np.float64)
        transformed, t = _fourier_log_tile(part.reshape(-1, len(e)), zmask, nfft, shifts_idx, de, damping_ratio)
        if t.size:
            out[tile] = transformed.reshape(part.shape)
            thickness.append(t)
        else:
            out[tile].fill(np.nan)
    if not thickness:
        return out, {"valid_spectra": 0}
    t = np.concatenate(thickness)
    return out, {"valid_spectra": int(t.size), "median_t_over_lambda": round(float(np.median(t)), 4)}


def _fourier_log_tile(flat, zmask, nfft, shifts_idx, de, damping_ratio):
    # A non-wrapping energy shift (ZLP Align) leaves NaN only at the two ends of
    # a spectrum. Those unmeasured edges are zero-padded exactly like the FFT
    # padding and stay NaN in the output. A gap inside the measured span or
    # inside the ZLP window still invalidates the whole spectrum.
    finite = np.isfinite(flat)
    channels = np.arange(flat.shape[-1])
    first = np.argmax(finite, axis=-1)[:, None]
    last = flat.shape[-1] - 1 - np.argmax(finite[:, ::-1], axis=-1)[:, None]
    gaps = (channels >= first) & (channels <= last) & ~finite
    valid_rows = finite.any(axis=-1) & ~gaps.any(axis=-1) & finite[:, zmask].all(axis=-1)
    if not np.any(valid_rows):
        return None, np.empty(0)

    j_mat = np.where(finite[valid_rows], flat[valid_rows], 0.0)
    r_mat = np.where(zmask[None, :], np.maximum(j_mat, 0.0), 0.0)
    i0 = np.sum(r_mat, axis=-1)
    good = (np.sum(j_mat, axis=-1) > 0) & (i0 > 0)

    valid_idx = np.flatnonzero(valid_rows)[good]
    if valid_idx.size == 0:
        return None, np.empty(0)

    j_g, r_g, i0_g = j_mat[good], r_mat[good], i0[good]
    aj = np.zeros((len(valid_idx), nfft), dtype=np.float64)
    ar = np.zeros_like(aj)
    aj[:, shifts_idx] = j_g
    ar[:, shifts_idx] = r_g

    fj = np.fft.rfft(aj, axis=-1)
    fr = np.fft.rfft(ar, axis=-1)
    amp = np.maximum(np.abs(fr), 1e-14 * i0_g[:, None])
    ratio = fj / np.where(np.abs(fr) > 0, fr, 1e-14 * i0_g[:, None])
    phase = np.unwrap(np.angle(ratio), axis=-1)
    taper = amp / (amp + max(damping_ratio, 1e-5) * i0_g[:, None])
    taper /= np.maximum(taper[:, :1], 1e-12)
    lf = (np.log(np.maximum(np.abs(ratio), 1e-14)) + 1j * phase) * taper
    ss = np.fft.irfft(lf, nfft, axis=-1)
    out = np.full_like(flat, np.nan)
    out[valid_idx] = ss[:, shifts_idx] / de
    out[~finite] = np.nan

    t_over_lambda = np.log(np.maximum(np.sum(j_g, axis=-1) / i0_g, 1.0))
    return out, t_over_lambda
