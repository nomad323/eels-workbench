"""Row-relative spatial resampling for 2D HAADF images and 3D EELS cubes."""
from __future__ import annotations

import numpy as np

from .large_arrays import empty_output, tile_shape, tiles


def warp_rows(
    a: np.ndarray,
    boundary: np.ndarray,
    u: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Output(y, u) = input(y, u + boundary(y)) with strict linear measured support."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or len(boundary) != len(a):
        raise ValueError("Expected 2D map and matching row shift trace")
    if u is None:
        u = np.arange(a.shape[1], dtype=np.float64)
    pos = np.asarray(boundary, dtype=np.float64)[:, None] + np.asarray(u, dtype=np.float64)[None, :]
    j = np.floor(pos).astype(int)
    f = pos - j
    y = np.arange(len(a))[:, None]
    result = np.zeros(pos.shape, dtype=np.float64)
    valid = np.ones(pos.shape, dtype=bool)
    for dj, w in [(0, 1.0 - f), (1, f)]:
        k = j + dj
        needed = w > 1e-10
        inside = (k >= 0) & (k < a.shape[1])
        v = a[y, np.clip(k, 0, a.shape[1] - 1)]
        good = inside & np.isfinite(v)
        valid &= ~needed | good
        result += np.where(needed & good, v, 0.0) * w
    result[~valid] = np.nan
    return result, valid


def warp_cube(
    a: np.ndarray,
    boundary: np.ndarray,
    u: np.ndarray | None = None,
) -> np.ndarray:
    """Strict x-only per-channel resampling; trailing axes are independent."""
    a = np.asarray(a)
    if a.ndim < 3 or len(boundary) != len(a):
        raise ValueError("Expected spatial cube (ny, nx, ...) and matching row shift trace")
    if u is None:
        u = np.arange(a.shape[1], dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    out = empty_output((len(a), len(u)) + a.shape[2:])
    steps = tile_shape(out.shape[1:])
    extra = (None,) * (a.ndim - 2)
    for y in range(len(a)):
        pos = u + float(boundary[y])
        j = np.floor(pos).astype(int)
        f = pos - j
        for key in tiles(out.shape[1:], steps):
            x = key[0]
            target = out[(y, *key)]
            target.fill(0.)
            target[~np.isfinite(f[x])] = np.nan
            for dj, w in [(0, 1.0 - f[x]), (1, f[x])]:
                source = j[x] + dj
                inside = (source >= 0) & (source < a.shape[1])
                needed = w > 1e-10
                target[needed & ~inside] = np.nan
                use = needed & inside
                if not use.any():
                    continue
                samples = np.asarray(a[(y, source[use], *key[1:])], dtype=np.float64)
                samples[~np.isfinite(samples)] = np.nan
                samples *= w[use][(...,) + extra]
                target[use] += samples
    return out


def align_along_axis(
    cube_or_img: np.ndarray,
    shifts: np.ndarray,
    align_axis: int = 1,
) -> np.ndarray:
    """Align a 2D image or 3D cube along spatial axis 0 or 1 according to 1D shifts."""
    arr = np.asarray(cube_or_img)
    if arr.ndim == 2:
        if align_axis == 1:
            warped, _ = warp_rows(arr, shifts)
            return warped
        elif align_axis == 0:
            warped_t, _ = warp_rows(arr.T, shifts)
            return warped_t.T
        raise ValueError("align_axis for 2D array must be 0 or 1")
    if arr.ndim >= 3:
        if align_axis == 1:
            return warp_cube(arr, shifts)
        elif align_axis == 0:
            return warp_cube(arr.swapaxes(0, 1), shifts).swapaxes(0, 1)
        raise ValueError("align_axis for cube must be spatial axis 0 or 1")
    raise ValueError("Expected at least two spatial axes")
