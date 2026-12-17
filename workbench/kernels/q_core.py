"""Contiguous elastic-core selection; no use of candidate loss peaks."""
import numpy as np

from .large_arrays import reduce_array, tiles


def strict_mean(a, axis):
    """Keep the denominator fixed, including for a failed individual fit."""
    result = reduce_array(a, (axis,), 'strict_common')
    result /= a.shape[axis]
    for key in tiles(result.shape):
        part = result[key]
        part[~np.isfinite(part)] = np.nan
    return result


def core_band(data, q_axis, e_axis, energy, *, half_width, fraction, support, valid=None):
    """Return half-open q range on the input grid and its auditable selection trace."""
    if not 0 < fraction <= 1 or not 0 < half_width < support:
        raise ValueError('核心比例须在 (0,1]，正侧覆盖上限须大于核心半宽')
    if energy.min() > -half_width or energy.max() < support:
        raise ValueError('测量能区未覆盖指定的双侧核心及正能范围')
    core = np.flatnonzero(abs(energy) <= half_width)
    if not len(core) or not (energy[core].min() < 0 < energy[core].max()):
        raise ValueError('核心须有零点两侧的实测通道，请核对标尺与半宽')
    view = np.moveaxis(data, (q_axis, e_axis), (0, -1))
    nq = len(view)
    eligible = np.ones(nq, bool)
    if valid is not None:
        mask = np.asarray(valid)
        expected = data.shape[:e_axis] + data.shape[e_axis+1:]
        if mask.dtype.kind != 'b' or mask.shape != expected:
            raise ValueError('上游校零有效掩膜与非 E 网格不符，请先核对配准')
        mask = np.moveaxis(mask, q_axis - int(e_axis < q_axis), 0)
        eligible &= mask.all(axis=tuple(range(1, mask.ndim)))
    # Basic slices only: a full-volume boolean temporary can be several GiB.
    domain = np.flatnonzero((energy >= -half_width) & (energy <= support))
    wing = view[..., domain[0]:domain[-1]+1]
    axes = tuple(range(1, view.ndim))
    for key in tiles(wing.shape):
        part = wing[key]
        eligible[key[0]] &= np.isfinite(part).all(axis=axes) & (part >= 0).all(axis=axes)
    trace = reduce_array(view[..., core[0]:core[-1]+1], axes, 'strict_common')
    trace /= np.prod(view.shape[1:-1], dtype=float) * len(core)
    eligible &= np.isfinite(trace)
    score = np.where(eligible, trace, -np.inf)
    peak = int(score.argmax())
    if not score[peak] > 0:
        raise ValueError('没有通过校零和共同非负计数覆盖检查的正强度核心')
    above = eligible & (score >= fraction * score[peak])
    lo, hi = peak, peak + 1
    while lo and above[lo-1]:
        lo -= 1
    while hi < nq and above[hi]:
        hi += 1
    return lo, hi, peak, trace, eligible
