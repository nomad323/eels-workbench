"""Candidate protection, not peak assignment. All transforms are detection-only."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def _mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def signal_candidates(e, y, *, smooth, sigma, padding, core):
    """Require a resolved bump on two scales in the same finite run.

    asinh is linear at the noise floor and logarithmic on steep positive tails.
    Difference-of-Gaussian widths scale with the requested channel span. A
    single hot pixel cannot create a peak after the three-point median.
    """
    if smooth < 5 or smooth % 2 == 0 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('自动避峰平滑跨度须为 ≥5 的奇数，显著性倍数须为正')
    protected = np.zeros(len(e), bool)
    step = np.median(np.abs(np.diff(e)))
    for start, stop in runs(np.isfinite(y)):
        v = y[start:stop]
        if len(v) < 2 * smooth:
            continue
        scale = max(_mad(np.diff(v, 2)) / np.sqrt(6), np.finfo(float).eps * np.max(np.abs(v)))
        if not scale:
            continue
        t = np.arcsinh(v / scale)
        # Global noise in log space would systematically miss bumps on the brighter
        # inner wing. Estimate it in a rolling neighborhood; a quiet segment or
        # quantization must not give infinite significance to roundoff.
        diff = np.pad(np.diff(t, 2), 1, mode='edge')
        noise = 1.4826 * median_filter(np.abs(diff), size=4 * smooth + 1) / np.sqrt(6)
        floor = np.maximum(np.finfo(float).eps * np.max(np.abs(t)), scale / np.hypot(v, scale))
        noise = np.maximum(noise, floor)
        z = median_filter(t, size=3, mode='nearest')
        votes = []
        for width in (smooth / 6, smooth / 3, 2 * smooth / 3):
            contrast = gaussian_filter1d(z, width) - gaussian_filter1d(z, 2 * width)
            threshold = sigma * noise / np.sqrt(2 * np.sqrt(np.pi) * width)
            # On a convex tail even a resolved maximum can have negative contrast.
            # Test prominence, not absolute height; reject broad trend/edge lobes.
            peaks, props = find_peaks(contrast, prominence=threshold,
                                      width=(2, 8 * width), rel_height=.5)
            mask = np.zeros(len(v), bool)
            for peak, left, right in zip(peaks, props['left_ips'], props['right_ips']):
                if abs(e[start + peak]) <= core * step:
                    continue
                mask[max(0, int(left)):min(len(v), int(np.ceil(right)) + 1)] = True
            votes.append(mask)
        counts = np.sum(votes, axis=0)
        for a, b in runs(counts > 0):
            if not (counts[a:b] >= 2).any():
                continue
            lo, hi = max(start, start + a - padding), min(stop, start + b + padding)
            protected[lo:hi] |= np.abs(e[lo:hi]) > core * step
    return protected


def interval_mask(e, windows, *, inclusive=True):
    result = np.zeros(len(e), bool)
    for lo, hi in windows:
        result |= ((e >= lo) & (e <= hi)) if inclusive else ((e > lo) & (e < hi))
    return result


def annotation_mask(e, windows):
    """Closed annotation edges tolerate affine calibration and eV↔meV roundoff.

    Use the full axis scale, including its offset, even near zero. Do not
    change the base models' different open/closed fit-window conventions.
    """
    tol = 8 * np.finfo(float).eps * np.max(np.abs(e))
    return interval_mask(e, [(a - tol, b + tol) for a, b in windows])


def exclude_regions(e, windows, excluded, *, inclusive, minimum):
    """Split only affected bands; preserve each model's original edge semantics."""
    e, excluded = (e, excluded) if e[-1] > e[0] else (e[::-1], excluded[::-1])
    effective = []
    for lo, hi in windows:
        band = interval_mask(e, [(lo, hi)], inclusive=inclusive)
        if not (band & excluded).any():
            effective.append([lo, hi])
            continue
        for a, b in runs(band & ~excluded):
            if b - a < minimum:
                continue
            left = (e[a-1] + e[a]) / 2 if a and band[a-1] else lo
            right = (e[b-1] + e[b]) / 2 if b < len(e) and band[b] else hi
            effective.append([float(left), float(right)])
    return effective
