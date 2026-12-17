"""Small, shared-design log-spline correction of a fitted elastic background.

The raw intensity never enters the objective in protected channels. Only bands
chosen as anchors attract the fit towards the data. In particular there is no
penalty for a positive peak or for structure in the signed net spectrum.
"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import solve

from ..fit_jobs import fit_checkpoint
from .signal_regions import annotation_mask, interval_mask


@dataclass(frozen=True)
class Correction:
    nodes: int
    smooth: float
    ridge: float
    max_ratio: float
    negative: float
    tolerance: float
    noise: float
    monotone: float
    iterations: int
    quiet_weight: float

    def __post_init__(self):
        if not all(type(x) in (float, int) and np.isfinite(x) for x in vars(self).values()):
            raise ValueError('多点约束参数须为有限数值')
        if (int(self.nodes) != self.nodes or not 4 <= self.nodes <= 32 or
                int(self.iterations) != self.iterations or not 1 <= self.iterations <= 100):
            raise ValueError('修正节点须为 4–32 的整数，迭代次数须为 1–100 的整数')
        if (min(self.smooth, self.negative, self.tolerance, self.noise, self.monotone) < 0 or
                min(self.ridge, self.quiet_weight) <= 0 or not 1 < self.max_ratio <= 10):
            raise ValueError('约束权重或修正倍率无效')


def _noise(residual, usable):
    # Robust adjacent-difference MAD. Never take differences across gaps or protection.
    pairs = usable[:, 1:] & usable[:, :-1]
    diff = np.where(pairs, np.diff(residual, axis=1), np.nan)
    valid = pairs.sum(axis=1) >= 3
    sigma = np.full((len(residual), 1), np.nan)
    if valid.any():
        d = diff[valid]
        med = np.nanmedian(d, axis=1, keepdims=True)
        sigma[valid] = 1.4826 / np.sqrt(2) * np.nanmedian(abs(d - med), axis=1, keepdims=True)
    return sigma


class SplineCorrection:
    """One factorization per physical energy grid; no per-pixel nonlinear optimizer."""
    def __init__(self, e, windows, protected, quiet, settings, *, inclusive=False):
        lo, hi = min(a for a, _ in windows), max(b for _, b in windows)
        ids = np.flatnonzero((e >= lo) & (e <= hi))
        if len(ids) < 4:
            raise ValueError('多点修正需要至少四个实际能道')
        if any(a < lo or b > hi or not annotation_mask(e, [(a, b)])[ids].any() for a, b in quiet):
            raise ValueError('零净谱区须在实际拟合包络内且有测量通道')
        self.span = slice(ids[0], ids[-1] + 1)
        x = e[self.span]
        self.cfg = c = settings
        self.allowed = ~annotation_mask(e, protected)[self.span]
        self.quiet = annotation_mask(e, quiet)[self.span]
        if (self.quiet & ~self.allowed).any():
            raise ValueError('零净谱区不能与信号保护区重叠')
        anchor = interval_mask(x, windows, inclusive=inclusive) & self.allowed
        self.weights = np.where(self.quiet, c.quiet_weight, anchor.astype(float))
        if np.count_nonzero(self.weights) < 2:
            raise ValueError('多点修正需要至少两个非保护锚点通道')
        # Clamped cubic, evenly spaced breakpoints in energy, not channel index.
        k = min(int(c.nodes), len(x))
        knots = np.r_[np.zeros(3), np.linspace(0, 1, k - 2), np.ones(3)]
        self.phi = BSpline.design_matrix((x - lo) / (hi - lo), knots, 3).toarray()
        self.limit = np.log(c.max_ratio)
        self.direction = np.sign(np.diff(abs(x))) * (x[1:] * x[:-1] >= 0)
        d2 = np.diff(np.eye(k), 2, axis=0)
        # Upper bound on the Hessian for every missing-data/active-hinge pattern.
        # Normalize by anchor mass so denser sampling does not weaken the prior.
        self.penalty = (self.weights.sum() / k) * (c.ridge * np.eye(k) + c.smooth * d2.T @ d2)
        upper = self.weights + c.negative * self.allowed
        h = self.phi.T @ (upper[:, None] * self.phi) + self.penalty
        if c.monotone:
            d = np.diff(self.phi, axis=0) * self.direction[:, None]
            h += c.monotone * d.T @ d
        self.inverse = solve(h, np.eye(k), assume_a='pos')

    def fit(self, measured, base, floor=0., fit_mask=None):
        """2-D tiles inside span. Return corrected background, coefficients and flags."""
        c = self.cfg
        elastic = base - floor
        signal = measured - floor
        valid = np.isfinite(measured) & np.isfinite(elastic) & (elastic > 0)
        use = valid & self.allowed
        anchors = use & (signal > 0) & (self.weights > 0)
        if fit_mask is not None:
            anchors &= fit_mask | self.quiet
        ok = (anchors.sum(axis=1) >= 2) & np.all(anchors[:, self.quiet], axis=1)
        logb = np.log(np.where(valid, elastic, 1.))
        target = np.log(np.where(anchors, signal, 1.)) - logb
        weights = anchors * self.weights
        ceiling = None
        if c.negative:
            noise = c.noise or _noise(measured - base, anchors)
            upper = signal + c.tolerance * noise
            # Below the permitted multiplier even at the lower bound: pull towards
            # that bound, never replace zero counts with fabricated observations.
            ceiling = np.full_like(base, -self.limit)
            positive = use & (upper > 0)
            ceiling[positive] = np.log(upper[positive]) - logb[positive]
            ok &= np.isfinite(noise).ravel() if not c.noise else True
        coeff = np.zeros((len(base), self.phi.shape[1]))
        change = np.zeros_like(base)
        for _ in range(int(c.iterations)):
            fit_checkpoint()
            grad = (change - target) * weights
            if ceiling is not None:
                grad += c.negative * np.where(use, np.maximum(change - ceiling, 0.), 0.)
            if c.monotone:
                slope = self.direction * np.diff(logb + change, axis=1)
                force = c.monotone * self.direction * np.where(valid[:, 1:] & valid[:, :-1], np.maximum(slope, 0.), 0.)
                grad[:, 1:] += force
                grad[:, :-1] -= force
            coeff -= (grad @ self.phi + coeff @ self.penalty) @ self.inverse
            change = coeff @ self.phi.T
            if not c.negative and not c.monotone and np.all(anchors[:, self.weights > 0]):
                break  # common support: first step solves the normal equations exactly
        # Uniformly shrink the spline to the trust region, not the measured residual.
        scale = np.maximum(1., np.max(abs(change), axis=1) / self.limit)
        coeff /= scale[:, None]
        with np.errstate(over='ignore', invalid='ignore'):
            corrected = floor + elastic * np.exp(change / scale[:, None])
        ok &= np.all(~valid | np.isfinite(corrected), axis=1)
        corrected[~valid] = np.nan
        corrected[~ok] = np.nan
        coeff[~ok] = np.nan
        return corrected, coeff, ok, (scale > 1) & ok
