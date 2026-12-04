"""Sub-channel 7-point log-quadratic ZLP localization and non-wrapping EnergyShift (bug-fixed)."""
from __future__ import annotations

from dataclasses import dataclass
import operator
import numpy as np

from ..fit_jobs import fit_checkpoint
from .large_arrays import empty_output


# Bound the number of (spectrum, channel) values per working array. A single
# spectrum is never split; basic slices also work on transposed/mapped inputs.
_TILE_VALUES = 65536


def _spectrum_tiles(shape):
    fit_checkpoint()
    size = shape[-1]
    for axis in reversed(range(len(shape) - 1)):
        span = max(1, _TILE_VALUES // max(1, size))
        if span < shape[axis]:
            suffix = (slice(None),) * (len(shape) - axis - 2)
            for prefix in np.ndindex(shape[:axis]):
                for start in range(0, shape[axis], span):
                    fit_checkpoint()
                    yield prefix + (slice(start, start + span),) + suffix
            return
        size *= shape[axis]
    yield ()


def mean_projection(a, keep=1):
    """Display mean over leading axes, weighted by actual non-NaN counts."""
    if a.ndim == keep:
        return a
    shape = a.shape[-keep:]
    total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.intp)
    for tile in _spectrum_tiles(a.shape[:-keep] + (total.size,)):
        part = a[tile]
        axes = tuple(range(part.ndim - keep))
        use = ~np.isnan(part)
        total += np.sum(part, where=use, axis=axes, dtype=np.float64)
        count += use.sum(axis=axes)
    return np.divide(total, count, out=np.full(shape, np.nan), where=count != 0)


def centers(a: np.ndarray, lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
    """7-point log-quadratic peak localization; NaN-safe (fixes NaN argmax bug in eels_core)."""
    a = np.asarray(a)
    if a.ndim == 0 or a.shape[-1] < 7:
        raise ValueError("Expected spectrum axis with >= 7 channels")
    n_ch = a.shape[-1]
    lo_i = max(3, int(round(lo)))
    hi_i = min(n_ch - 3, int(round(hi)))
    if lo_i >= hi_i:
        raise ValueError(f"Invalid peak search channel interval [{lo_i}, {hi_i}) for {n_ch} channels")

    peaks = np.empty(a.shape[:-1], dtype=np.float64)
    valid = np.empty(a.shape[:-1], dtype=bool)
    for tile in _spectrum_tiles(a.shape):
        peaks[tile], valid[tile] = _centers_tile(np.asarray(a[tile], dtype=np.float64), lo_i, hi_i)
    return peaks, valid


def _centers_tile(a, lo_i, hi_i):
    # Only the search proxy uses -inf. Fit and baseline see original values.
    band = a[..., lo_i - 1:hi_i + 1]
    safe = np.where(np.isfinite(band), band, -np.inf)
    b = (safe[..., :-2] + 2.0 * safe[..., 1:-1] + safe[..., 2:]) * 0.25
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
    base = np.nanmedian(win, axis=-1) if np.isnan(win).any() else np.median(win, axis=-1)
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


def _shift_tile(a, centers_ch, reference):
    """One gather per tile: adjacent output bins share a source contributor."""
    n = a.shape[-1]
    rows = a.reshape(-1, n)  # at most one tile copied for strided input
    delta = np.where(np.isfinite(centers_ch), centers_ch - reference, -n - 1.)
    delta = np.clip(delta, -n - 1, n + 1).reshape(-1, 1)
    grid = np.arange(n + 1)
    idx = grid + np.floor(delta).astype(np.intp)
    # Do not replace this with delta % 1: channel + delta can round to an
    # integer, changing the needed contributors next to a NaN or an edge.
    f = (grid[:-1] + delta) - idx[:, :-1]
    outside = (idx < 0) | (idx >= n)
    idx += np.arange(len(rows), dtype=np.intp)[:, None] * n
    values = rows.take(idx, mode='clip')
    values[outside | ~np.isfinite(values)] = np.nan
    w = 1.0 - f
    left = values[:, :-1] * w
    left[w <= 1e-10] = 0.
    right = values[:, 1:] * f
    right[f <= 1e-10] = 0.
    left += right
    return left.reshape(a.shape)


def align_energy(a: np.ndarray, centers_ch: np.ndarray, reference: float, *, output_dtype=np.float64) -> np.ndarray:
    """Interpolate in double; output dtype controls only the final tile write."""
    a = np.asarray(a)
    channels = a.shape[-1]
    if channels < 2 or not np.isfinite(reference):
        raise ValueError("Finite reference and >= 2 channels required")
    b_centers = np.broadcast_to(np.asarray(centers_ch, dtype=np.float64), a.shape[:-1])
    out = empty_output(a.shape, output_dtype)
    for tile in _spectrum_tiles(a.shape):
        c = b_centers[tile]
        if np.all(c == reference):
            # Global reference / identical centers: still convert inf to NaN
            # and produce an independent scientific output (including last bin).
            src = np.asarray(a[tile], dtype=np.float64)
            out[tile] = np.where(np.isfinite(src), src, np.nan)
        else:
            out[tile] = _shift_tile(np.asarray(a[tile], dtype=np.float64), c, reference)
    return out
