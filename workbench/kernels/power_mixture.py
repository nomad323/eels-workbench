"""Positive loss-side continuum. No peak template, spatial pooling or sample windows."""
import numpy as np
from scipy.optimize import nnls


POWERS = (2, 3, 4)


class PowerMixture:
    """Three fixed inverse powers; nonnegative Fisher-scoring steps on measured anchors."""

    powers = POWERS
    names = tuple(f"A_{p}_at_energy_scale" for p in POWERS)

    def __init__(self, e, windows, excluded, settings):
        self.cfg = settings
        spans = np.asarray(windows, float)
        self.parts = (e > spans[:, :1]) & (e < spans[:, 1:])
        if excluded is not None:
            self.parts &= ~excluded
        self.span = (e >= spans[:, 0].min()) & (e <= spans[:, 1].max())
        if spans[:, 0].min() <= 0:
            raise ValueError("幂律组合只用于正能侧")
        self.matrix = np.full((len(e), len(self.powers)), np.nan)
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            self.matrix[self.span] = (e[self.span, None] / settings["energy_scale_mev"]) ** -np.asarray(self.powers)
        self.use = self.parts.any(axis=0)
        self.separated = np.any(np.diff(np.flatnonzero(self.use)) > 1)

    def fit(self, y):
        finite = np.isfinite(y)
        mask = finite & self.use
        counts = (self.parts & finite).sum(axis=1)
        result = dict(success=False, fit_mask=mask, window_channels=counts, warnings=[])
        if min(counts) < self.cfg["min_window_channels"] or mask.sum() < len(self.powers) + self.cfg["extra_fit_channels"]:
            return dict(result, reason="insufficient fit-window support")
        if (y[mask] < 0).any():
            return dict(result, reason="negative anchor counts")
        # Two separated measured flanks, not a single contiguous interval or
        # a split caused solely by missing data. Zeros remain observations.
        if not self.separated:
            return dict(result, reason="need separated fitting windows")
        if any(not np.any(y[part & finite] > 0) for part in self.parts):
            return dict(result, reason="empty anchor band")
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                k = self.matrix[mask]
                if not np.isfinite(k).all():
                    raise ValueError("nonfinite design")
                scale = y[mask].max()
                z = y[mask] / scale
                # Start at equal weights. Subsequent weights depend on the
                # prediction, never on inverse observed counts (including zeros).
                mu = np.ones_like(z)
                for _ in range(self.cfg["mixture_steps"]):
                    w = 1 / np.sqrt(mu)
                    a = w[:, None] * k
                    norm = np.linalg.norm(a, axis=0)
                    a /= norm
                    if np.linalg.cond(a) > 1 / np.sqrt(np.finfo(float).eps):
                        raise ValueError("ill-conditioned positive power grid")
                    coeff = nnls(a, w * z)[0] / norm
                    new = k @ coeff
                    if not (new > 0).all():
                        raise ValueError("nonpositive prediction")
                    if np.max(np.abs(new / mu - 1)) < 1e-8:
                        break
                    mu = new
                else:
                    return dict(result, reason="power mixture did not converge")
                coeff *= scale
                bg = self.matrix @ coeff
                if not np.isfinite(bg[self.span]).all():
                    raise ValueError("nonfinite background")
                bg[~finite] = np.nan
                err = np.mean((y[mask] - bg[mask]) ** 2)
                var = np.var(y[mask])
                return dict(result, success=True, reason="", parameters=coeff, background=bg,
                            mse=float(err), r2=float(1 - err / var) if var else np.nan,
                            fit_channels=int(mask.sum()), boundary=bool((coeff == 0).any()))
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return dict(result, reason=str(exc))
