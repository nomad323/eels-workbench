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
    cfg = validate_settings(method, settings or {})
    e, y = np.asarray(e, dtype=float), np.asarray(y, dtype=float)
    if e.ndim != 1 or y.shape != e.shape or not np.isfinite(e).all():
        raise ValueError("背景拟合需要同长度的有限能轴和一维谱")
    windows = np.asarray(windows, dtype=float)
    if windows.ndim != 2 or windows.shape[1] != 2 or not len(windows) or not np.isfinite(windows).all() or np.any(windows[:, 0] >= windows[:, 1]):
        raise ValueError("拟合窗须为非空、有限、有序的 [lo, hi] 列表")
    mask = np.zeros(len(e), bool)
    counts = []
    for lo, hi in windows:
        w = (e > lo) & (e < hi) & np.isfinite(y)
        if method.startswith("exppoly") or method == "power":
            w &= y > 0
        if method == "power":
            w &= e > 0
        counts.append(int(w.sum()))
        mask |= w
    diag = dict(success=False, background=None, parameters=None, boundary=False,
                mse=np.nan, r2=np.nan, fit_channels=0, fit_mask=mask,
                window_channels=counts, reason="", warnings=[])
    npars = len(PARAMETERS[method])
    if min(counts) < cfg["min_window_channels"] or mask.sum() < npars + cfg["extra_fit_channels"]:
        return {**diag, "reason": "insufficient fit-window support"}
    scale = float(np.nanmax(y))
    if not np.isfinite(scale) or scale <= 0:
        return {**diag, "reason": "nonpositive or nonfinite scale"}
    yy, x = y / scale, e / cfg["energy_scale_mev"]
    within = (e >= windows[:, 0].min()) & (e <= windows[:, 1].max())
    boundary = False
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if method.startswith("exppoly"):
                pars = np.polynomial.polynomial.polyfit(x[mask], np.log(yy[mask]), int(method[-1]))
                logbg = np.polynomial.polynomial.polyval(x, pars)
                bg = np.full_like(e, np.nan)
                valid = np.isfinite(y) & within & (logbg + np.log(scale) < np.log(np.finfo(float).max))
                bg[valid] = np.exp(logbg[valid]) * scale
                pars[0] += np.log(scale)
            else:
                low, high = cfg["lower_bounds"], cfg["upper_bounds"]
                if method == "toolbox-pearson":
                    def model(p):
                        a, w, m, mu = p
                        return a * np.exp(-m * np.log1p(np.expm1(np.log(2) / m) * (2 * (e - mu) / w) ** 2))
                    initial = cfg["initial_guess"]
                    def residual(p):
                        r = (yy[mask] - model(p)[mask]) * np.sqrt(abs(e[mask]))
                        return np.where(r < 0, cfg["overfit_penalty"] * r, r)
                elif method == "power":
                    def model(p):
                        result = np.full_like(e, np.nan)
                        positive = e > 0
                        result[positive] = p[0] * np.exp(p[1] * np.log(x[positive]))
                        return result
                    exponent, intercept = np.polyfit(np.log(x[mask]), np.log(yy[mask]), 1)
                    initial = np.clip([np.exp(intercept), exponent], cfg["initial_clip_low"], cfg["initial_clip_high"])
                    residual = lambda p: model(p)[mask] - yy[mask]
                else:
                    model = lambda p: p[0] * np.exp(p[1] * x) + p[2] * np.exp(p[3] * x)
                    initial = cfg["initial_guess"]
                    residual = lambda p: model(p)[mask] - yy[mask]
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
            bg[~np.isfinite(y) | ~np.isfinite(bg) | ~within] = np.nan
            use = mask & np.isfinite(bg)
            if use.sum() < npars + cfg["extra_fit_channels"]:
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
