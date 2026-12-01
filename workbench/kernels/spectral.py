"""Sub-channel 7-point log-quadratic ZLP localization and non-wrapping EnergyShift (bug-fixed)."""
from __future__ import annotations

from dataclasses import dataclass
import operator
import numpy as np


def centers(a: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """7-point log-quadratic peak localization; NaN-safe (fixes NaN argmax bug in eels_core)."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 0 or a.shape[-1] < 7:
        raise ValueError("Expected spectrum axis with >= 7 channels")
    n_ch = a.shape[-1]
    lo_i = max(3, int(round(lo)))
    hi_i = min(n_ch - 3, int(round(hi)))
    if lo_i >= hi_i:
        raise ValueError(f"Invalid peak search channel interval [{lo_i}, {hi_i}) for {n_ch} channels")

    # Replace NaNs in the 3-point search proxy ONLY so np.argmax never latches onto NaN
    safe_a = np.where(np.isfinite(a), a, -np.inf)
    b = (safe_a[..., lo_i - 1 : hi_i - 1] + 2.0 * safe_a[..., lo_i:hi_i] + safe_a[..., lo_i + 1 : hi_i + 1]) * 0.25
    k = np.argmax(b, axis=-1) + lo_i

    xx = np.arange(-3.0, 4.0)
    xx2 = xx * xx - np.mean(xx * xx)
    v = np.take_along_axis(a, k[..., None] + xx.astype(int), axis=-1)
    neighborhood_finite = np.all(np.isfinite(v), axis=-1)

    v_clean = np.where(np.isfinite(v), v, 1e-12)
    lv = np.log(np.maximum(v_clean, 1e-12))
    slope = np.sum(lv * xx, axis=-1) / np.sum(xx * xx)
    curve = np.sum(lv * xx2, axis=-1) / np.sum(xx2 * xx2)
    d = np.divide(-slope, 2.0 * curve, out=np.zeros_like(curve), where=curve < 0)

    win = a[..., lo_i:hi_i]
    base = np.nanmedian(win, axis=-1)
    base = np.where(np.isfinite(base), base, 0.0)
    top = np.where(neighborhood_finite, np.max(v_clean, axis=-1), -np.inf)

    good = (
        neighborhood_finite
        & (curve < 0)
        & (np.abs(d) <= 2.0)
        & (k > lo_i)
        & (k < hi_i - 1)
        & (top > base + 3.0 * np.sqrt(np.maximum(base, 1.0)))
    )
    peak_ch = np.where(good, k + d, np.nan)
    return peak_ch, good


@dataclass(frozen=True)
class EnergyShift:
    """Needed-contributor non-wrapping energy interpolation (fixes last-channel & 0*NaN bugs)."""
    channels: int
    lower: np.ndarray
    fraction: np.ndarray
    valid_shift: np.ndarray

    @classmethod
    def prepare(cls, channels: int, centers_ch: np.ndarray, reference: float) -> "EnergyShift":
        channels = operator.index(channels)
        c_arr = np.asarray(centers_ch, dtype=np.float64)
        if channels < 2 or not np.isfinite(reference):
            raise ValueError("Finite reference and >= 2 channels required")
        valid_shift = np.isfinite(c_arr)
        safe_c = np.where(valid_shift, c_arr, reference)
        pos = np.arange(channels, dtype=np.float64) + (safe_c - reference)[..., None]
        j = np.floor(pos).astype(np.intp)
        f = pos - j
        for array in (j, f, valid_shift):
            array.setflags(write=False)
        return cls(channels, j, f, valid_shift)

    def apply(self, spectra: np.ndarray) -> np.ndarray:
        a = np.asarray(spectra, dtype=np.float64)
        if a.shape != self.lower.shape:
            raise ValueError("Spectra shape must match prepared centers + energy axis")
        j, f = self.lower, self.fraction
        result = np.zeros_like(a, dtype=np.float64)
        ok = np.broadcast_to(self.valid_shift[..., None], a.shape).copy()

        for dj, w in [(0, 1.0 - f), (1, f)]:
            idx = j + dj
            needed = w > 1e-10
            inside = (idx >= 0) & (idx < self.channels)
            vals = np.take_along_axis(a, np.clip(idx, 0, self.channels - 1), axis=-1)
            good = inside & np.isfinite(vals)
            ok &= ~needed | good
            result += np.where(needed & good, vals, 0.0) * w

        result[~ok] = np.nan
        return result


def align_energy(a: np.ndarray, centers_ch: np.ndarray, reference: float) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b_centers = np.broadcast_to(centers_ch, a.shape[:-1])
    return EnergyShift.prepare(a.shape[-1], b_centers, reference).apply(a)
