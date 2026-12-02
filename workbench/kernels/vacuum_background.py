"""Measured vacuum template / true-Voigt Fourier convolution, fixed extra floor.

Array-model adaptation of temp/scripts/sico_upper118_total_kk.py::ReferenceFFT
and sico_c16_physics.py::fit_vacuum. No project imports/data/ROI/window policy.
SciPy bounded WLS replaces the project-local LM; mathematical Fourier transfer
is preserved. Padded FFT is periodic: padding/unknown-tail assumptions are
reported, NOT described as measured vacuum or physical acceptance.
"""
import numpy as np
from scipy.optimize import least_squares


def strict_interp(x, y, query):
    """Linear interpolation requiring only contributors with nonzero weight."""
    x, y, query = np.asarray(x, float), np.asarray(y, float), np.asarray(query, float)
    if x[-1] < x[0]:
        x, y = x[::-1], y[::-1]
    pos = (query - x[0]) / (x[1] - x[0])
    lower = np.floor(np.where(np.isfinite(pos), pos, 0.)).astype(int)
    fraction = pos - lower
    result = np.zeros(query.shape)
    valid = np.isfinite(query)
    for dj, w in ((0, 1 - fraction), (1, fraction)):
        j = lower + dj
        values = y[np.clip(j, 0, len(y) - 1)]
        needed = w > 1e-10
        good = (j >= 0) & (j < len(y)) & np.isfinite(values)
        valid &= ~needed | good
        result += np.where(needed & good, values, 0.) * w
    return np.where(valid, result, np.nan)


class VacuumFFT:
    """Explicit endpoint-extended Fourier true-Voigt convolution on native bins."""
    def __init__(self, energy, values, pad_factor=.5):
        e, values = np.asarray(energy, float), np.asarray(values, float)
        if e.ndim != 1 or values.shape != e.shape or len(e) < 2:
            raise ValueError("真空模板须为一维同长度能轴/谱")
        if e[-1] < e[0]:
            e, values = e[::-1], values[::-1]
        step = float(np.median(np.diff(e)))
        if not np.isfinite(e).all() or step <= 0 or not np.allclose(np.diff(e), step, rtol=1e-7, atol=1e-10):
            raise ValueError("真空模板能轴须为均匀有限采样")
        ids = np.flatnonzero(np.isfinite(values))
        if len(ids) < 2 or np.any(np.diff(ids) != 1):
            raise ValueError("Voigt 卷积需要连续实测真空支持；不能补内部缺口")
        if not np.isfinite(pad_factor) or pad_factor < 0:
            raise ValueError("FFT padding 比例须为有限非负数")
        self.energy = e[ids]
        self.values = values[ids]
        if np.any(self.values < 0) or self.values.max() <= 0:
            raise ValueError("卷积真空模板须非负且有正峰；不裁掉负值来制造 PSF")
        self.pad = int(np.ceil(len(ids) * pad_factor))
        self.vac = np.pad(self.values, self.pad, mode="edge")
        self.n = len(self.vac)
        self.step = step
        self.start = self.energy[0] - self.pad * step
        self.grid = self.start + np.arange(self.n) * step
        self.f = np.fft.rfftfreq(self.n, d=step)
        self.F = np.fft.rfft(self.vac)
        self.info = dict(measured_support_mev=[float(self.energy[0]), float(self.energy[-1])],
            padding_factor=pad_factor, padded_channels=self.n,
            transfer="exp(-2*pi^2*sigma^2*f^2 - 2*pi*gamma*abs(f) - 2j*pi*f*shift)",
            boundary_policy="endpoint replication of measured support; periodic padded FFT, not measured extra support",
            unknown_tail_and_padding_uncertainty=True, fixed_extra_baseline=0., physical_acceptance=False)

    def evaluate(self, e, shift, variance, gamma):
        if variance < 0 or gamma < 0 or not np.isfinite([shift, variance, gamma]).all():
            raise ValueError("Voigt 参数须有限，variance/gamma 非负")
        h = np.exp(-2 * np.pi ** 2 * variance * self.f ** 2 - 2 * np.pi * gamma * abs(self.f) - 2j * np.pi * self.f * shift)
        full = np.fft.irfft(self.F * h, n=self.n)
        return strict_interp(self.grid, full, e)


def fit_vacuum(e, y, windows, *, template_e, template_y, mode, settings, fft=None):
    """One spectrum, WLS, positive count scale, fixed (not fitted) extra floor."""
    e, y = np.asarray(e, float), np.asarray(y, float)
    mask = np.zeros(e.shape, bool)
    counts = []
    for lo, hi in windows:
        part = (e > lo) & (e < hi) & np.isfinite(y)
        counts.append(int(part.sum()))
        mask |= part
    npars = 4 if mode == "voigt" else 2
    diag = dict(success=False, background=None, parameters=None, boundary=False,
                mse=np.nan, r2=np.nan, fit_channels=0, fit_mask=mask, window_channels=counts, reason="", warnings=[])
    if min(counts) < settings["min_window_channels"] or mask.sum() < npars + settings["extra_fit_channels"]:
        return {**diag, "reason": "insufficient fit-window support"}
    finite_template = np.isfinite(template_y)
    raw_e = template_e[finite_template]
    # Never fit outside any query's measured template envelope, including bounded shifts.
    shift_limit = float(settings["max_model_shift_mev"])
    mask &= (e >= raw_e.min() + shift_limit) & (e <= raw_e.max() - shift_limit)
    if mode == "direct":
        mask &= np.isfinite(strict_interp(template_e, template_y, e - shift_limit)) & np.isfinite(strict_interp(template_e, template_y, e + shift_limit))
    if mask.sum() < npars + settings["extra_fit_channels"]:
        return {**diag, "reason": "insufficient common measured template support", "fit_mask": mask}
    floor = settings["fixed_baseline"]
    observed_for_weight = np.abs(y[mask]) if mode == "direct" else y[mask]
    sigma = np.sqrt(np.maximum(observed_for_weight, settings["noise_floor_counts"]))
    unit = max(float(np.nanmax(abs(y[mask] - floor))), settings["noise_floor_counts"])
    if mode == "voigt":
        if fft is None:
            fft = VacuumFFT(template_e, template_y, settings["padding_factor"])
        low = [0., -shift_limit, 0., 0.]
        high = [settings["amplitude_upper_normalized"], shift_limit, settings["max_sigma_mev"] ** 2, settings["max_gamma_mev"]]
        model = lambda p: p[0] * unit * fft.evaluate(e, p[1], p[2], p[3]) + floor
        initial = [1., 0., min(settings["initial_sigma_mev"], settings["max_sigma_mev"]) ** 2,
                   min(settings["initial_gamma_mev"], settings["max_gamma_mev"])]
    elif mode == "direct":
        low = [0., -shift_limit]
        high = [settings["amplitude_upper_normalized"], shift_limit]
        model = lambda p: p[0] * unit * strict_interp(template_e, template_y, e - p[1]) + floor
        initial = [1., 0.]
    else:
        raise ValueError("未知真空拟合模式")
    base = (model(np.asarray(initial)) - floor)[mask]
    den = np.sum((base / sigma) ** 2)
    if not np.isfinite(den) or den <= 0:
        return {**diag, "reason": "zero/nonfinite vacuum model support"}
    initial[0] = float(np.clip(np.sum(base * (y[mask] - floor) / sigma ** 2) / den, 0., high[0]))
    try:
        fit = least_squares(lambda p: (model(p)[mask] - y[mask]) / sigma, initial, bounds=(low, high),
                            max_nfev=settings["max_nfev"], x_scale="jac")
    except (ValueError, FloatingPointError) as exc:
        return {**diag, "reason": f"{type(exc).__name__}: {exc}"}
    if not fit.success or not np.isfinite(fit.x).all() or fit.x[0] <= 0:
        return {**diag, "reason": "solver did not converge to a positive finite vacuum scale"}
    background = model(fit.x)
    support = np.isfinite(y) & np.isfinite(background) & (e - fit.x[1] >= raw_e.min()) & (e - fit.x[1] <= raw_e.max())
    background[~support] = np.nan
    use = mask & support
    if use.sum() < npars + settings["extra_fit_channels"]:
        return {**diag, "reason": "insufficient finite prediction support"}
    score = float(np.mean((y[use] - background[use]) ** 2))
    total = np.sum((y[use] - y[use].mean()) ** 2)
    parameters = fit.x.copy()
    parameters[0] *= unit
    if mode == "voigt":
        parameters[2] = np.sqrt(parameters[2])
    # Zero additional widths are legitimate nested-model limits, not bad positive-width bounds.
    distances = np.minimum(fit.x - low, np.asarray(high) - fit.x)
    boundary = distances < settings["boundary_fraction"] * (np.asarray(high) - low)
    if mode == "voigt":
        boundary[2:] = (np.asarray(high)[2:] - fit.x[2:]) < settings["boundary_fraction"] * np.asarray(high)[2:]
    return {**diag, "success": True, "background": background, "parameters": parameters,
            "boundary": bool(boundary.any()), "mse": score, "r2": float(1 - score * use.sum() / total) if total > 0 else np.nan,
            "fit_channels": int(use.sum()), "fit_mask": use, "window_channels": [int(((e > lo) & (e < hi) & use).sum()) for lo, hi in windows]}
