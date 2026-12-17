"""Batched, bounded local adjustments to a pooled elastic profile."""
import numpy as np

from ..fit_jobs import fit_checkpoint


class LocalPearson:
    """One shared m, beta and asymmetry; local amplitude, translation and dilation.

    The energy grid is never resampled. Fit only on actual finite anchors and
    evaluate the analytic model on the original channels, including protected ones.
    """
    def __init__(self, energy, anchors, info, params):
        self.energy = energy
        self.anchors = anchors
        self.center = info['center']
        self.left, self.right = info['fwhm_left'], info['fwhm_right']
        self.m, self.beta = info['shape_m'], info['beta']
        self.t = np.expm1(np.log(2.) / self.m)
        self.floor = info['baseline'] / info['peak_height']
        self.mode = params['local_fit']
        if self.mode not in ('robust', 'shift', 'width'):
            raise ValueError('未知局部峰形模式')
        self.penalty = float(params['neg_penalty'])
        shift = float(params['local_shift_ch'])
        ratio = float(params['local_width_ratio'])
        if not (0 < shift <= 100 and 1 < ratio <= 3 and 1 <= self.penalty <= 10):
            raise ValueError('局部位移、展宽或过扣权重无效')
        self.step = np.median(abs(np.diff(energy)))
        self.limits = np.array([shift * self.step, np.log(ratio)])
        self.steps = params['local_steps']
        if not (type(self.steps) in (int, float) and 1 <= self.steps <= 50 and int(self.steps) == self.steps):
            raise ValueError('局部拟合迭代次数须为 1–50 的整数')

    def _profile(self, x, p, jac=False):
        d = x - self.center - p[:, 1:2] * self.limits[0]
        width = np.where(d > 0, self.right, self.left) * np.exp(p[:, 2:3] * self.limits[1])
        z = 2. * d / width
        u = self.t * (z * z if self.beta == 2 else np.abs(z) ** self.beta)
        amp = np.exp(p[:, :1])
        elastic = amp * (1. + u) ** -self.m
        pred = elastic + amp * self.floor
        if not jac:
            return pred
        columns = [pred]
        if self.mode != 'robust':
            dw = self.beta * self.m * elastic * u / (1. + u)
            columns.append(np.divide(dw * self.limits[0], d, out=np.zeros_like(dw), where=d != 0))
            if self.mode == 'width':
                columns.append(dw * self.limits[1])
        return pred, np.stack(columns, axis=2)

    def fit(self, measured):
        x = self.energy[self.anchors]
        y = measured[:, self.anchors]
        valid = np.isfinite(y)
        y = np.where(valid, y, 0.)
        p = np.zeros((len(y), 3))
        seed = self._profile(x, p[:1])
        scale = (y * seed).sum(1) / np.maximum((valid * seed**2).sum(1), 1.e-30)
        ok = (valid.sum(1) >= 6) & (scale > 0) & np.isfinite(scale)
        if self.mode != 'robust':
            ok &= ((valid & (x < self.center)).sum(1) >= 2) & ((valid & (x > self.center)).sum(1) >= 2)
        scale = np.where(ok, scale, 1.)
        p[:, 0] = np.log(scale)
        # Freeze a variance proxy at the initial prediction: zero observations
        # carry information but cannot acquire unbounded inverse-count weight.
        inv = valid / np.sqrt(np.maximum(seed * scale[:, None], 1.))
        best = p.copy()
        score = np.full(len(y), np.inf)
        damping = np.full(len(y), .01)
        step = np.zeros_like(p)
        for iteration in range(int(self.steps) + 1):
            fit_checkpoint()
            pred, jac = self._profile(x, p, jac=True)
            factor = inv * np.where(pred > y, self.penalty, 1.)
            err = (pred - y) * factor
            root = np.hypot(1., err)
            # Weak ridge toward the pooled shape, not toward a zero net spectrum.
            cost = 2 * (root - 1.).sum(1) + np.sum(p[:, 1:]**2, axis=1)
            accept = cost < score
            best[accept], score[accept] = p[accept], cost[accept]
            if iteration == self.steps:
                break
            damping = np.clip(damping * np.where(accept, .5, 5.), 1.e-6, 1.e6)
            size = jac.shape[2]
            jt = np.swapaxes(jac, 1, 2)
            h = jt @ (jac * (factor**2 / root)[:, :, None])
            g = (jt @ (err * factor / root)[:, :, None])[:, :, 0]
            diag = np.arange(size)
            h[:, diag, diag] *= 1. + damping[:, None]
            h[:, diag, diag] += np.r_[1.e-8, np.ones(size - 1)]
            g[:, 1:] += p[:, 1:size]
            delta = np.linalg.solve(h, g[..., None])[..., 0]
            # Backtrack the last step on rejection; never reuse a Jacobian
            # evaluated at a rejected point as if it came from the best fit.
            step[accept, :size] = np.clip(delta[accept], -.5, .5)
            step[~accept] *= .5
            p = best - step
            p[:, 1:] = np.clip(p[:, 1:], -1., 1.)
        pred = self._profile(self.energy, best)
        ok &= np.isfinite(score) & np.isfinite(pred).all(1)
        pred[~np.isfinite(measured) | ~ok[:, None]] = np.nan
        bound = (abs(best[:, 1:]) >= 1. - 1.e-8).any(1) & ok
        best[:, 0] = np.exp(best[:, 0])
        best[:, 1] *= self.limits[0] / self.step
        best[:, 2] = np.exp(best[:, 2] * self.limits[1])
        best[~ok] = np.nan
        return pred, best, ok, bound
