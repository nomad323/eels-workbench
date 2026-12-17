"""Optional count-space refinement. A zero count is an observation, not a gap."""
import numpy as np
from scipy.linalg import solve

from ..fit_jobs import fit_checkpoint
from .adaptive_background import SplineCorrection
from .signal_regions import annotation_mask, runs


class CountCorrection(SplineCorrection):
    """Preconditioned Poisson score with fixed, per-band reliability weights.

    A robust quasi-score for interpolated counts, not a calibrated uncertainty.
    Use a box on individual spline coefficients (nonnegative partition of unity)
    rather than allowing one poorly observed tail to shrink the entire curve.
    """
    def __init__(self, e, windows, protected, quiet, settings, *, inclusive, upper, channels, score_cap):
        super().__init__(e, windows, protected, quiet, settings, inclusive=inclusive)
        if not 1 <= score_cap <= 100:
            raise ValueError('计数偏差上限须在 1–100 之间')
        self.score_cap = float(score_cap)
        c = self.cfg
        x = e[self.span]
        # Equal total weight for each connected anchor band, before quiet bias.
        balance = np.zeros_like(x)
        for i, j in runs(self.weights > 0):
            balance[i:j] = 1. / (j - i)
        balance *= np.count_nonzero(self.weights) / balance.sum()
        self.weights *= balance
        self.groups = []
        if upper:
            if type(channels) not in (int, float) or not 3 <= channels <= 501 or int(channels) != channels:
                raise ValueError('上界分组须为 3–501 个通道')
            for a, b in upper:
                mask = annotation_mask(x, [(a, b)])
                if (mask & self.allowed).any() or mask.sum() < channels or mask.sum() != annotation_mask(e, [(a, b)]).sum():
                    raise ValueError('单向上界区间须位于保护区内且有足够的分组通道')
            for i, j in runs(annotation_mask(x, upper)):
                idx = np.arange(i, j)
                if x[0] > x[-1]:
                    idx = idx[::-1]
                self.groups.extend(np.array_split(idx, (j - i) // int(channels)))
        self.upper_phi = np.array([self.phi[g].mean(0) for g in self.groups])
        self.directional = np.diff(self.phi, axis=0) * self.direction[:, None]
        diagonal = self.weights * c.max_ratio + c.negative * self.allowed
        h = self.phi.T @ (diagonal[:, None] * self.phi) + self.penalty
        if self.groups:
            h += c.negative * self.upper_phi.T @ self.upper_phi
        if c.monotone:
            h += c.monotone * self.directional.T @ self.directional
        self.inverse = solve(h, np.eye(len(h)), assume_a='pos')

    def _ceilings(self, measured, elastic, valid, floor):
        # Approximate the group multiplier by its geometric mean using the
        # mean spline basis. Discard incomplete groups, never
        # interpolate over a hole. A single zero cannot anchor the background.
        limits = np.full((len(measured), len(self.groups)), np.inf)
        for j, g in enumerate(self.groups):
            ok = (valid[:, g] & (measured[:, g] >= 0)).all(1)
            y = measured[:, g].sum(1)
            nominal = elastic[:, g].sum(1)
            noise = (self.cfg.noise * np.sqrt(len(g)) if self.cfg.noise
                     else np.sqrt(np.maximum(y, 0.) + len(g)))
            upper = y - floor * len(g) + self.cfg.tolerance * noise
            limits[ok, j] = np.log(np.maximum(upper[ok] / nominal[ok], 1. / self.cfg.max_ratio))
        return limits

    def fit(self, measured, base, floor=0., fit_mask=None):
        c = self.cfg
        elastic = base - floor
        valid = np.isfinite(measured) & np.isfinite(elastic) & (elastic > 0)
        use = valid & self.allowed
        anchors = use & (self.weights > 0)
        if fit_mask is not None:
            anchors &= fit_mask | self.quiet
        ok = ((anchors.sum(1) >= 2) & np.all(anchors[:, self.quiet], axis=1)
              & ~((measured < 0) & (use if c.negative else anchors)).any(1))
        y = np.where(use, measured, 0.)
        b = np.where(valid, elastic, 1.)
        # Poisson score in log background divided by (base + one count).
        # Fixed denominators never select on the sign of the observation.
        weight = self.weights * anchors
        if c.negative:
            noise = c.noise or np.sqrt(np.maximum(y, 0.) + 1.)
            ceiling = np.log(np.maximum((y - floor + c.tolerance * noise) / b, 1. / c.max_ratio))
        if self.groups:
            grouped = self._ceilings(measured, elastic, valid, floor)
        if c.monotone:
            initial = np.diff(np.log(b), axis=1) * self.direction
            pairs = valid[:, 1:] & valid[:, :-1]
        coeff = np.zeros((len(y), self.phi.shape[1]))
        for _ in range(int(c.iterations)):
            fit_checkpoint()
            change = coeff @ self.phi.T
            score = (b * np.exp(change) + floor - y) / (b + 1.)
            grad = np.clip(score, -self.score_cap, self.score_cap) * weight
            if c.negative:
                grad += c.negative * use * np.maximum(change - ceiling, 0.)
            g = grad @ self.phi + coeff @ self.penalty
            if self.groups:
                excess = np.maximum(coeff @ self.upper_phi.T - grouped, 0.)
                g += c.negative * excess @ self.upper_phi
            if c.monotone:
                slope = initial + coeff @ self.directional.T
                g += c.monotone * (pairs * np.maximum(slope, 0.)) @ self.directional
            coeff = np.clip(coeff - g @ self.inverse, -self.limit, self.limit)
        corrected = floor + b * np.exp(coeff @ self.phi.T)
        ok &= np.isfinite(corrected).all(1)
        corrected[~valid | ~ok[:, None]] = np.nan
        coeff[~ok] = np.nan
        return corrected, coeff, ok, (abs(coeff) >= self.limit).any(1) & ok
