"""Trim only empty outer scan lines; never fill internal holes or trim E/q/t."""
import numpy as np
from .npy_io import AxisCoord
from ..scratch_blocks.spatial_crop import companion_axes


def trim_support(pkt, valid, plane):
    valid = np.asarray(valid, bool)
    if not valid.any():
        raise ValueError('没有可用于空间裁边的有效像素')
    bounds = {}
    coords = pkt.copy_with().coords
    for i, axis in enumerate(plane):
        if axis not in ('x', 'y', 'z'):
            continue
        used = np.flatnonzero(valid.any(axis=tuple(j for j in range(valid.ndim) if i != j)))
        lo, hi = int(used[0]), int(used[-1]) + 1
        if lo or hi != valid.shape[i]:
            bounds[axis] = slice(lo, hi)
            coords[axis] = coords.get(axis, AxisCoord(1., 0., 'px')).selected(valid.shape[i], bounds[axis])
    def cut(array, axes):
        return array[tuple(bounds.get(a, slice(None)) for a in axes)]
    if not bounds:
        return pkt, tuple(slice(None) for _ in plane)
    def companion(array):
        return cut(array, companion_axes(pkt, array, '裁边伴随数组'))
    return pkt.copy_with(data=cut(pkt.data, pkt.axes), coords=coords,
        haadf=companion(pkt.haadf) if pkt.haadf is not None else None,
        masks={k: companion(v) for k, v in pkt.masks.items()},
        background=cut(pkt.background, pkt.axes) if pkt.background is not None else None,
        provenance=pkt.provenance + [f'support_box_{bounds}']), tuple(bounds.get(a, slice(None)) for a in plane)
