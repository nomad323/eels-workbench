"""Numerical semantics shared by the local workshop's example blocks."""
import numpy as np
from scipy.ndimage import gaussian_filter1d


def window_ratio(data, energy_axis, first, second):
    """Signed channel sums. An empty/partially missing window is not a zero signal."""
    spectra = np.moveaxis(data, energy_axis, -1)
    ratio = np.full(spectra.shape[:-1], np.nan)
    if not first.any() or not second.any():
        return ratio
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        numerator = spectra[..., first].sum(axis=-1, dtype=np.float64)
        denominator = spectra[..., second].sum(axis=-1, dtype=np.float64)
        np.divide(numerator, denominator, out=ratio,
                  where=np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0))
    return np.where(np.isfinite(ratio), ratio, np.nan)


def filter_spectra(data, energy_axis, sigma, order):
    """Missing contributors invalidate the filter support; never inject artificial zeros."""
    if not np.isfinite(sigma) or sigma <= 0 or order not in (0, 1, 2):
        raise ValueError("滤波需要正的有限核宽及 0–2 阶导数")
    values = np.where(np.isfinite(data), data, np.nan)
    return gaussian_filter1d(values, sigma, order=order, axis=energy_axis, output=np.float64)
