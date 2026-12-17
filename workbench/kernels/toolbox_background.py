"""Pure-array port of AlGaN/scripts/eels_toolbox_background.py::profile.

Owner-approved extraction; no project imports, I/O, sample calibration or windows.
Default formulas, strict fit-window edges, normalization, bounds, objectives and
SciPy solve match the source. Configurable solver policy is declared by the blocks.
This is not MATLAB parity or physical acceptance. See docs/zlp_methods.md.
"""
from copy import deepcopy
import warnings

import numpy as np
from scipy.optimize import least_squares

PARAMETERS = {
    "toolbox-pearson": ["A", "FWHM_meV", "m", "center_meV"],
    "power": ["A_at_energy_scale", "exponent"],
    "exp2": ["A1", "rate1_per_energy_scale", "A2", "rate2_per_energy_scale"],
    **{f"exppoly{n}": [f"log_coefficient_scaled_E_power_{i}" for i in range(n + 1)] for n in (2, 3, 4)},
}
COMMON_DEFAULTS = dict(energy_scale_mev=100., min_window_channels=2, extra_fit_channels=3,
                       max_nfev=1000, boundary_fraction=.01, overfit_penalty=4.)
SOLVER_DEFAULTS = {
    "toolbox-pearson": dict(initial_guess=[1., 10., 1.5, .01],
                            lower_bounds=[.5, 2., .1, -1.], upper_bounds=[10., 50., 5., 1.]),
    "power": dict(lower_bounds=[0., -20.], upper_bounds=[10., 20.],
                  initial_clip_low=[1e-10, -19.], initial_clip_high=[9., 19.]),
    "exp2": dict(initial_guess=[.8, -1., .2, -.1],
                 lower_bounds=[0., -20., 0., -20.], upper_bounds=[10., 20., 10., 20.]),
}


def default_settings(method):
    if method not in PARAMETERS:
        raise ValueError(f"未知零峰背景方法: {method}")
    return deepcopy({**COMMON_DEFAULTS, **SOLVER_DEFAULTS.get(method, {})})


def validate_settings(method, settings):
    cfg = default_settings(method)
    if set(settings) - set(cfg):
        raise ValueError("未知拟合设置: " + ", ".join(sorted(set(settings) - set(cfg))))
    cfg.update(deepcopy(settings))
    for name in ("energy_scale_mev", "overfit_penalty", "boundary_fraction"):
        v = cfg[name]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v) or v <= 0:
            raise ValueError(f"{name} 必须为有限正数")
    if cfg["boundary_fraction"] > .5:
        raise ValueError("boundary_fraction 不得大于 0.5")
    for name in ("min_window_channels", "extra_fit_channels", "max_nfev"):
        v = cfg[name]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v) or v < 1 or int(v) != v:
            raise ValueError(f"{name} 必须为正整数")
        cfg[name] = int(v)
    if method in SOLVER_DEFAULTS:
        for name in SOLVER_DEFAULTS[method]:
            v = np.asarray(cfg[name])
            if v.dtype.kind not in "iuf" or v.shape != (len(PARAMETERS[method]),) or not np.isfinite(v).all():
                raise ValueError(f"{name} 长度/有限值不符合参数顺序 {PARAMETERS[method]}")
            cfg[name] = v.astype(float)
        low, high = cfg["lower_bounds"], cfg["upper_bounds"]
        if np.any(low >= high):
            raise ValueError("拟合下界必须小于上界")
        if method == "toolbox-pearson" and (low[0] < 0 or low[1] <= 0 or low[2] <= 0):
            raise ValueError("Pearson 振幅下界须非负，FWHM 和 m 下界须为正")
        if method in ("power", "exp2") and np.any(low[::2] < 0):
            raise ValueError("指数/幂律分量振幅下界须非负")
        if method == "power":
            a, b = cfg["initial_clip_low"], cfg["initial_clip_high"]
            if np.any(a > b) or np.any(a < low) or np.any(b > high):
                raise ValueError("Power 初值裁切范围必须位于拟合界内且有序")
        elif np.any(cfg["initial_guess"] < low) or np.any(cfg["initial_guess"] > high):
            raise ValueError("初值必须位于拟合界内")
    return cfg


def fit_profile(e, y, windows, method, settings=None):
    """One independent spectrum. Failures return diagnostics, never zero backgrounds.

    e and windows are explicitly meV. Returned amplitudes have input-count units;
    polynomial/rate parameters use the declared energy_scale_mev, default 100 meV.
    """
    return prepare_profile(e, windows, method, settings).fit(y)


def prepare_profile(e, windows, method, settings=None, *, excluded=None):
    """Prepare the immutable grid, open window masks and solver configuration once."""
    cfg = validate_settings(method, settings or {})
    e = np.asarray(e, dtype=float)
    if e.ndim != 1 or not np.isfinite(e).all():
        raise ValueError("背景拟合需要同长度的有限能轴和一维谱")
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 2 or windows.shape[1] != 2 or not len(windows) or not np.isfinite(windows).all() or np.any(windows[:, 0] >= windows[:, 1]):
        raise ValueError("拟合窗须为非空、有限、有序的 [lo, hi] 列表")
    parts = (e > windows[:, :1]) & (e < windows[:, 1:])
    if method == "power":
        parts &= e > 0
    x = e / cfg["energy_scale_mev"]
    within = (e >= windows[:, 0].min()) & (e <= windows[:, 1].max())
    return PreparedProfile(e, x, within, parts, method, cfg, excluded)


class PreparedProfile:
    def __init__(self, e, x, within, parts, method, cfg, excluded=None):
        # Keep prediction support separate from seed/bound normalization.
        self.scale_support = True
        if excluded is not None and np.any(excluded):
            self.scale_support = ~excluded
            parts &= self.scale_support
        self.e, self.x, self.within, self.parts = e, x, within, parts
        self.use = parts.any(axis=0)
        self.method, self.cfg = method, cfg
        self.minimum = len(PARAMETERS[method]) + cfg["extra_fit_channels"]
        self.window_counts = parts.sum(axis=1)

    def common_polynomial(self, rows):
        """Multi-RHS polyfit for well-conditioned, common fit-window support.

        Partial support and unusual numeric ranges take the scalar diagnostic
        path, including rank warnings and overflow/underflow behavior.
        """
        if (not self.method.startswith("exppoly") or len(rows) < 2 or
                self.use.sum() < self.minimum or self.window_counts.min() < self.cfg["min_window_channels"]):
            return None
        sub = rows[:, self.use]
        scales = np.fmax.reduce(rows, axis=1, where=self.scale_support, initial=-np.inf)
        ids = np.flatnonzero(np.all(np.isfinite(sub) & (sub > 0), axis=1) & np.isfinite(scales) & (scales > 0))
        if len(ids) < 2:
            return None
        sub, scales = sub[ids], scales[ids]
        degree = int(self.method[-1])
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
                pars, (_, rank, singular, _) = np.polynomial.polynomial.polyfit(
                    self.x[self.use], np.log(sub / scales[:, None]).T, degree, full=True)
                if rank != degree + 1 or singular[0] > 1e4 * singular[-1]:
                    return None
                log_scale = np.log(scales)
                # Use only channels in the measured prediction envelope.
                logbg = np.polynomial.polynomial.polyval(self.x[self.within], pars)
                if np.any(logbg + log_scale[:, None] >= np.log(np.finfo(float).max)):
                    return None
                predicted = np.exp(logbg) * scales[:, None]
                bg = np.full((len(ids), len(self.e)), np.nan)
                bg[:, self.within] = np.where(np.isfinite(rows[ids][:, self.within]), predicted, np.nan)
                pars[0] += log_scale
                mse = ((sub - bg[:, self.use]) ** 2).mean(axis=1)
                sst = ((sub - sub.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
                r2 = 1 - np.divide(mse * self.use.sum(), sst, out=np.full_like(mse, np.nan), where=sst > 0)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return None
        return ids, bg, pars.T, mse, r2

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        if y.shape != self.e.shape:
            raise ValueError("背景拟合需要同长度的有限能轴和一维谱")
        finite = np.isfinite(y)
        valid = finite & (y > 0) if self.method.startswith("exppoly") or self.method == "power" else finite
        mask = self.use & valid
        counts = np.count_nonzero(self.parts & valid, axis=1).tolist()
        scale = float(np.fmax.reduce(y, where=self.scale_support, initial=-np.inf))
        return _fit_prepared(self.e, self.x, self.within, y, finite, mask, counts, self.method, self.cfg, self.minimum, scale)


def _fit_prepared(e, x, within, y, finite, mask, counts, method, cfg, minimum, scale):
    diag = dict(success=False, background=None, parameters=None, boundary=False,
                mse=np.nan, r2=np.nan, fit_channels=0, fit_mask=mask,
                window_channels=counts, reason="", warnings=[])
    if min(counts) < cfg["min_window_channels"] or mask.sum() < minimum:
        return {**diag, "reason": "insufficient fit-window support"}
    if not np.isfinite(scale) or scale <= 0:
        return {**diag, "reason": "nonpositive or nonfinite scale"}
    yy = y[mask] / scale
    boundary = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if method.startswith("exppoly"):
                pars = np.polynomial.polynomial.polyfit(x[mask], np.log(yy), int(method[-1]))
                logbg = np.polynomial.polynomial.polyval(x, pars)
                bg = np.full_like(e, np.nan)
                valid = finite & within & (logbg + np.log(scale) < np.log(np.finfo(float).max))
                bg[valid] = np.exp(logbg[valid]) * scale
                pars[0] += np.log(scale)
            else:
                low, high = cfg["lower_bounds"], cfg["upper_bounds"]
                if method == "toolbox-pearson":
                    def evaluate(p, energy):
                        a, w, m, mu = p
                        return a * np.exp(-m * np.log1p(np.expm1(np.log(2) / m) * (2 * (energy - mu) / w) ** 2))
                    initial = cfg["initial_guess"]
                    xx = e[mask]
                    weight = np.sqrt(abs(xx))
                    # Keep full evaluation in extreme custom configurations that
                    # can emit numerical warnings outside the fit window.
                    edge = np.max(np.abs(e)) + max(abs(low[3]), abs(high[3]))
                    safe = low[2] >= .001 and edge / low[1] < 1e75
                    model = lambda p: evaluate(p, e)
                    def residual(p):
                        r = (yy - (evaluate(p, xx) if safe else model(p)[mask])) * weight
                        return np.where(r < 0, cfg["overfit_penalty"] * r, r)
                elif method == "power":
                    positive = e > 0
                    logx = np.log(x[positive])
                    fit_logx = np.log(x[mask])
                    def model(p):
                        result = np.full_like(e, np.nan)
                        result[positive] = p[0] * np.exp(p[1] * logx)
                        return result
                    exponent, intercept = np.polyfit(fit_logx, np.log(yy), 1)
                    initial = np.clip([np.exp(intercept), exponent], cfg["initial_clip_low"], cfg["initial_clip_high"])
                    safe = max(abs(low[1]), abs(high[1])) * np.max(abs(logx)) < 650 and high[0] < 1e20
                    residual = (lambda p: p[0] * np.exp(p[1] * fit_logx) - yy) if safe else (lambda p: model(p)[mask] - yy)
                else:
                    def evaluate(p, energy):
                        return p[0] * np.exp(p[1] * energy) + p[2] * np.exp(p[3] * energy)
                    initial = cfg["initial_guess"]
                    xx = x[mask]
                    safe = np.max(abs(x)) * np.max(np.abs([low[1::2], high[1::2]])) < 650 and max(high[::2]) < 1e20
                    model = lambda p: evaluate(p, x)
                    residual = (lambda p: evaluate(p, xx) - yy) if safe else (lambda p: model(p)[mask] - yy)
                fit = least_squares(residual, initial, bounds=(low, high), max_nfev=cfg["max_nfev"])
                diag.update(nfev=int(fit.nfev), solver_message=str(fit.message))
                if not fit.success:
                    return {**diag, "reason": "solver did not converge", "warnings": [str(w.message) for w in caught]}
                pars = fit.x.copy()
                bg = model(pars) * scale
                boundary = bool(np.any(np.minimum(pars - low, high - pars) < cfg["boundary_fraction"] * (high - low)))
                pars[0] *= scale
                if method == "exp2":
                    pars[2] *= scale
            bg[~finite | ~np.isfinite(bg) | ~within] = np.nan
            use = mask & np.isfinite(bg)
            if use.sum() < minimum:
                return {**diag, "reason": "insufficient finite prediction support", "warnings": [str(w.message) for w in caught]}
            sst = np.sum((y[use] - y[use].mean()) ** 2)
            score = float(np.mean((y[use] - bg[use]) ** 2))
        return {**diag, "success": True, "background": bg, "parameters": pars,
                "boundary": boundary, "mse": score,
                "r2": float(1 - score * use.sum() / sst) if sst > 0 else np.nan,
                "fit_channels": int(use.sum()), "fit_mask": use,
                "warnings": [str(w.message) for w in caught]}
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return {**diag, "reason": f"{type(exc).__name__}: {exc}"}
