"""Frozen pure numerical reference; not a production implementation.

Source: projects/AlGaN/scripts/eels_toolbox_background.py PARAMETERS and profile,
read during the owner-approved migration. Project I/O imports/fit_cube excluded.
Used only for synthetic source-parity tests; no MATLAB/physical equivalence claim.
"""
import numpy as np
from scipy.optimize import least_squares

PARAMETERS = {
    'toolbox-pearson': ['A', 'FWHM_mev', 'm', 'center_mev'],
    'power': ['A_at_100mev', 'exponent'],
    'exp2': ['A1', 'rate1_per_100mev', 'A2', 'rate2_per_100mev'],
    **{f'exppoly{n}': [f'log_coefficient_E_over_100_power_{i}' for i in range(n+1)] for n in (2,3,4)}}


def profile(e, y, windows, method):
    mask = np.zeros(len(e), bool)
    # Match toolbox's strict window edges, but never turn unsupported bins into counts.
    for lo, hi in windows:
        w = (e > lo) & (e < hi) & np.isfinite(y)
        if method.startswith('exppoly') or method == 'power':
            w &= y > 0
        if method == 'power':
            w &= e > 0
        if np.count_nonzero(w) < 2:
            return None
        mask |= w
    if method.startswith('exppoly') or method == 'power':
        mask &= y > 0
    if method == 'power':
        mask &= e > 0
    npars = len(PARAMETERS[method])
    if mask.sum() < npars+3 or not np.isfinite(y).any() or np.nanmax(y) <= 0:
        return None
    scale = float(np.nanmax(y)); yy = y/scale; x = e/100
    boundary = False
    try:
        if method.startswith('exppoly'):
            n = int(method[-1])
            pars = np.polynomial.polynomial.polyfit(x[mask], np.log(yy[mask]), n)
            logbg = np.polynomial.polynomial.polyval(x, pars)
            bg = np.full_like(e, np.nan)
            valid = (np.isfinite(y) & (e >= min(w[0] for w in windows)) &
                     (e <= max(w[1] for w in windows)) &
                     (logbg+np.log(scale) < np.log(np.finfo(float).max)))
            bg[valid] = np.exp(logbg[valid])*scale
            pars[0] += np.log(scale)
        else:
            if method == 'toolbox-pearson':
                def model(p):
                    a, w, m, mu = p
                    return a*np.exp(-m*np.log1p(np.expm1(np.log(2)/m)*(2*(e-mu)/w)**2))
                initial, low, high = [1,10,1.5,.01], [.5,2,.1,-1], [10,50,5,1]
                def residual(p):
                    r = (yy[mask]-model(p)[mask])*np.sqrt(abs(e[mask]))
                    return np.where(r < 0, 4*r, r)
            elif method == 'power':
                def model(p):
                    result = np.full_like(e, np.nan); positive = e > 0
                    result[positive] = p[0]*np.exp(p[1]*np.log(x[positive]))
                    return result
                exponent, intercept = np.polyfit(np.log(x[mask]), np.log(yy[mask]), 1)
                initial, low, high = [np.clip(np.exp(intercept), 1e-10, 9), np.clip(exponent, -19, 19)], [0,-20], [10,20]
                residual = lambda p: model(p)[mask]-yy[mask]
            else:
                model = lambda p: p[0]*np.exp(p[1]*x)+p[2]*np.exp(p[3]*x)
                initial, low, high = [.8,-1,.2,-.1], [0,-20,0,-20], [10,20,10,20]
                residual = lambda p: model(p)[mask]-yy[mask]
            fit = least_squares(residual, initial, bounds=(low,high), max_nfev=1000)
            if not fit.success:
                return None
            pars = fit.x.copy(); bg = model(pars)*scale
            boundary = bool(np.any(np.minimum(pars-np.array(low), np.array(high)-pars) < .01*(np.array(high)-low)))
            pars[0] *= scale
            if method == 'exp2':
                pars[2] *= scale
        within = (e >= min(w[0] for w in windows)) & (e <= max(w[1] for w in windows))
        bg[~np.isfinite(y) | ~np.isfinite(bg) | ~within] = np.nan
        use = mask & np.isfinite(bg)
        if use.sum() < npars+3:
            return None
        sst = np.sum((y[use]-y[use].mean())**2)
        score = float(np.mean((y[use]-bg[use])**2))
        return dict(background=bg, parameters=pars, boundary=boundary,
                    mse=score, r2=float(1-score*use.sum()/sst) if sst > 0 else np.nan,
                    fit_channels=int(use.sum()))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return None

