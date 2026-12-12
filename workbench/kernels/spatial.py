"""Spatial translation, 2D NCC registration (bug-fixed), and 1D scanline row-drift estimation."""
from __future__ import annotations

import numpy as np

from ..fit_jobs import fit_checkpoint


def _integer_overlap(shape, dy, dx):
    ny, nx = shape[:2]
    y0, y1 = max(0, -dy), min(ny, ny - dy)
    x0, x1 = max(0, -dx), min(nx, nx - dx)
    if y1 <= y0 or x1 <= x0:
        return None
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))


def sample_spatial(
    a: np.ndarray,
    dy: float,
    dx: float,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Output[y, x] = input[y + dy, x + dx] with strict bilinear valid support."""
    a = np.asarray(a)
    if a.ndim < 2 or min(a.shape[:2]) == 0:
        raise ValueError("Expected nonempty spatial axes")
    if not np.isfinite(dy) or not np.isfinite(dx):
        raise ValueError("Shifts must be finite")
    ny, nx = a.shape[:2]
    if valid is not None and np.shape(valid) != (ny, nx):
        raise ValueError("valid must match the two spatial axes")

    if float(dy).is_integer() and float(dx).is_integer():
        iy, ix = int(dy), int(dx)
        if valid is None:
            valid = (
                np.all(np.isfinite(a), axis=tuple(range(2, a.ndim)))
                if a.ndim > 2
                else np.isfinite(a)
            )
        out = np.full(a.shape, np.nan, dtype=np.float64)
        ok = np.zeros((ny, nx), dtype=bool)
        overlap = _integer_overlap(a.shape, iy, ix)
        if overlap is not None:
            target, source = overlap
            mask = np.asarray(valid, dtype=bool)[source]
            out[target] = np.where(mask[(...,) + (None,) * (a.ndim - 2)], a[source], np.nan)
            ok[target] = mask
        return out, ok

    yy, xx = np.arange(ny) + dy, np.arange(nx) + dx
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    fy, fx = (yy - y0)[:, None], (xx - x0)[None, :]
    result = np.zeros(a.shape, dtype=np.float64)
    ok = np.ones((ny, nx), dtype=bool)
    if valid is None:
        valid = (
            np.all(np.isfinite(a), axis=tuple(range(2, a.ndim)))
            if a.ndim > 2
            else np.isfinite(a)
        )
    for oy, ox, w in [
        (0, 0, (1 - fy) * (1 - fx)),
        (0, 1, (1 - fy) * fx),
        (1, 0, fy * (1 - fx)),
        (1, 1, fy * fx),
    ]:
        yi, xi = y0 + oy, x0 + ox
        needed = w > 1e-10
        inside = ((yi >= 0) & (yi < ny))[:, None] & ((xi >= 0) & (xi < nx))[None, :]
        gather = np.ix_(np.clip(yi, 0, ny - 1), np.clip(xi, 0, nx - 1))
        good = inside & valid[gather]
        ok &= ~needed | good
        ww = w[(...,) + (None,) * (a.ndim - 2)]
        result += np.where((good & needed)[(...,) + (None,) * (a.ndim - 2)], a[gather], 0.0) * ww
    result[~ok] = np.nan
    return result, ok


def highpass(a: np.ndarray, valid: np.ndarray, radius: int = 2) -> np.ndarray:
    accum = np.zeros(a.shape, dtype=np.float64)
    count = np.zeros(a.shape, dtype=np.float64)
    for dy in range(-radius, radius + 1):
        fit_checkpoint()
        for dx in range(-radius, radius + 1):
            overlap = _integer_overlap(a.shape, dy, dx)
            if overlap is not None:
                target, source = overlap
                use = valid[source]
                np.add(accum[target], a[source], out=accum[target], where=use)
                count[target] += use
    out = a - accum / np.maximum(count, 1.0)
    out[~valid] = np.nan
    return out


def corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Zero-variance-safe normalized cross-correlation (fixes NaN poisoning in max())."""
    if np.count_nonzero(mask) < 2:
        return -2.0
    x, y = a[mask], b[mask]
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    if not np.isfinite(denom) or denom <= 1e-15:
        return -2.0
    val = float(np.dot(x, y) / denom)
    return val if np.isfinite(val) else -2.0


def _ncc_scorers(r, m, rv, mv, overlap_fraction):
    minimum_overlap = overlap_fraction * min(rv.sum(), mv.sum())

    def score(dy: float, dx: float) -> float:
        b, ok = sample_spatial(m, dy, dx, mv)
        ok &= rv
        if np.count_nonzero(ok) < minimum_overlap:
            return -2.0
        return corr(r, b, ok)

    def coarse_score(dy, dx):
        if r.shape != m.shape:
            return score(dy, dx)
        overlap = _integer_overlap(m.shape, dy, dx)
        if overlap is None:
            return -2.0
        target, source = overlap
        ok = rv[target] & mv[source]
        if np.count_nonzero(ok) < minimum_overlap:
            return -2.0
        return corr(r[target], m[source], ok)

    return coarse_score, score


def _fft_coarse(r, m, rv, mv, ry, rx, minimum_overlap, exact, *, keep_axes=()):
    """Linear masked NCC over a wide search, with exact rescoring of contenders."""
    from scipy.fft import rfft2, irfft2, next_fast_len
    shape = tuple(next_fast_len(2*n-1, real=True) for n in r.shape)
    yy, xx = np.arange(-ry, ry+1), np.arange(-rx, rx+1)
    key = np.ix_(yy % shape[0], xx % shape[1])

    def moments(a, valid):
        centered = np.where(valid, a - a[valid].mean(), 0.) if valid.any() else np.zeros_like(a)
        return tuple(rfft2(v, shape) for v in (valid, centered, centered*centered))

    vr, a, aa = (v.conj() for v in moments(r, rv))
    vm, b, bb = moments(m, mv)

    def cross(left, right):
        return irfft2(left * right, shape)[key]

    count = np.rint(cross(vr, vm))
    n = np.maximum(count, 1)
    sx, sy = cross(a, vm), cross(vr, b)
    vx, vy = cross(aa, vm)-sx*sx/n, cross(vr, bb)-sy*sy/n
    denom = np.sqrt(np.maximum(vx, 0)*np.maximum(vy, 0))
    eps = 64*np.finfo(float).eps * (1+np.log2(np.prod(shape)))
    scale = max(np.max(np.abs(aa)), np.max(np.abs(bb)))
    error = eps * scale / np.maximum(np.minimum(vx, vy), np.finfo(float).eps)
    stable = (error < .01) & (denom > 1e-15)
    approx = np.divide(cross(a, b)-sx*sy/n, denom, out=np.zeros_like(denom), where=stable)
    supported = count >= max(2, minimum_overlap)
    reduce_axes = tuple(axis for axis in (0, 1) if axis not in keep_axes)
    if reduce_axes:
        floor = np.max(np.where(supported & stable, approx-error, -np.inf), axis=reduce_axes, keepdims=True)
        check = supported & (~stable | (approx+error >= floor))
        grid = np.full(denom.shape, -2.)
    else:
        # A two-axis path may need any lag, not just the winner of a row/column.
        # Use stable FFT scores for the coarse path; fine scores are always direct.
        check = supported & ~stable
        grid = np.where(supported & stable, np.clip(approx, -1., 1.), -2.)
    if scale > 0:
        for iy, ix in zip(*np.nonzero(check)):
            grid[iy, ix] = exact(int(yy[iy]), int(xx[ix]))
    return grid, np.where(supported & stable, approx, -2.)


def _refinement_positions(center, limit, radius, step):
    offsets = np.arange(-radius, radius + step / 2, step)
    return np.unique(np.clip(np.r_[center, center + offsets], -limit, limit).round(10))


def _registration_report(ref, moving, rv, mv, coarse, fine, ry, rx):
    s, y, x = fine
    shifted, ok = sample_spatial(moving, y, x, mv)
    return dict(
        sample_dy=round(y, 4),
        sample_dx=round(x, 4),
        highpass_ncc=float(s),
        raw_ncc=corr(ref, shifted, ok & rv),
        overlap_pixels=int((ok & rv).sum()),
        search_boundary=bool((ry > 0 and abs(coarse[1]) == ry) or (rx > 0 and abs(coarse[2]) == rx)),
    )


def register_2d(
    ref: np.ndarray,
    moving: np.ndarray,
    rv: np.ndarray | None = None,
    mv: np.ndarray | None = None,
    ry: int = 8,
    rx: int = 15,
    *,
    highpass_radius: int = 2,
    overlap_fraction: float = 0.5,
    refinement_radius: float = 0.6,
    refinement_step: float = 0.1,
) -> dict:
    """2D NCC translation search; refinement stays inside the requested bounds."""
    ref = np.asarray(ref, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    if rv is None:
        rv = np.isfinite(ref)
    if mv is None:
        mv = np.isfinite(moving)
    ry = max(0, int(ry))
    rx = max(0, int(rx))
    if not 0 < overlap_fraction <= 1 or refinement_radius < 0 or refinement_step <= 0:
        raise ValueError("Invalid NCC overlap/refinement settings")
    r, m = highpass(ref, rv, radius=highpass_radius), highpass(moving, mv, radius=highpass_radius)
    coarse_score, score = _ncc_scorers(r, m, rv, mv, overlap_fraction)
    if r.shape == m.shape and (2*ry+1)*(2*rx+1) > 441 and ry < r.shape[0] and rx < r.shape[1]:
        grid, approx = _fft_coarse(r, m, rv, mv, ry, rx, overlap_fraction*min(rv.sum(), mv.sum()), coarse_score)
        iy, ix = np.unravel_index(grid.argmax(), grid.shape)
        best = (grid[iy, ix], iy-ry, ix-rx)
        separate = np.ones(grid.shape, bool)
        separate[max(0,iy-1):iy+2,max(0,ix-1):ix+2] = False
        separated = float(approx[separate].max()) if separate.any() else best[0]
    else:
        scores = [(coarse_score(y, x), y, x) for y in range(-ry, ry + 1) for x in range(-rx, rx + 1)]
        best = max(scores, key=lambda item: item[0])
        separated = max((s for s, y, x in scores if abs(y-best[1]) >= 2 or abs(x-best[2]) >= 2), default=best[0])
    ys = _refinement_positions(best[1], ry, refinement_radius, refinement_step)
    xs = _refinement_positions(best[2], rx, refinement_radius, refinement_step)
    fine = [(score(float(y), float(x)), float(y), float(x)) for y in ys for x in xs]
    report = _registration_report(ref, moving, rv, mv, best, max(fine, key=lambda item: item[0]), ry, rx)
    report["coarse_separated_peak_gap"] = float(best[0] - separated)
    return report


def _monotone_path(rows, directions, keep_axes):
    """Maximize summed NCC with one candidate per constrained coordinate tuple."""
    history = []
    signs = directions[list(keep_axes)]
    for frame, row in enumerate(rows):
        if len(signs) == 1 and signs[0] < 0:
            row = row[::-1]  # Break one-axis ties in signed lag order, as before.
        points = row[:, 1:][:, keep_axes] * signs
        predecessors = None
        if history:
            # Rank predecessor scores so a prefix maximum on each constrained
            # axis returns the best path with all signed coordinates <= ours.
            axes, inverse = zip(*(np.unique(col, return_inverse=True) for col in previous.T))
            order = np.argsort(-totals, kind="stable")[::-1]
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            grid = np.zeros(tuple(len(axis) for axis in axes), dtype=np.intp)
            grid[inverse] = ranks
            for axis in range(len(axes)):
                np.maximum.accumulate(grid, axis=axis, out=grid)
            keys = [np.searchsorted(axis, col, side="right") - 1 for axis, col in zip(axes, points.T)]
            encoded = grid[tuple(np.maximum(key, 0) for key in keys)]
            keep = (encoded > 0) & np.all(np.asarray(keys) >= 0, axis=0)
            predecessors = order[encoded[keep] - 1]
            row, points = row[keep], points[keep]
        if not len(row):
            raise ValueError(f"叠谱：第 {frame} 帧在单向漂移约束下匹配失败或相关性不足；"
                             "未找到满足约束的轨迹，请检查原图方向、匹配质量或搜索范围。")
        totals = row[:, 0] if predecessors is None else row[:, 0] + totals[predecessors]
        previous = points
        history.append((row, predecessors))
    index = totals.argmax()
    path = []
    for row, predecessors in reversed(history):
        path.append(row[index])
        if predecessors is not None:
            index = predecessors[index]
    return path[::-1]


def register_monotone(guides, reference, directions, *, ry, rx, highpass_radius,
                      overlap_fraction, refinement_radius, refinement_step, min_ncc):
    """NCC path on t,row,column guides with the reference pinned at (0,0).

    Pass (-1, 0, or +1) signs for row and column, with 0 meaning free.
    At least one axis must be constrained.
    """
    directions = np.asarray(directions)
    keep_axes = tuple(np.flatnonzero(directions))
    ref = np.asarray(guides[reference], dtype=np.float64)
    rv = np.isfinite(ref)
    r = highpass(ref, rv, radius=highpass_radius)
    anchor = np.array([[1., 0., 0.]])

    def rows(coarse_path=None):
        for i, frame in enumerate(guides):
            fit_checkpoint()
            if i == reference:
                yield anchor
                continue
            moving = np.asarray(frame, dtype=np.float64)
            mv = np.isfinite(moving)
            m = highpass(moving, mv, radius=highpass_radius)
            coarse_score, score = _ncc_scorers(r, m, rv, mv, overlap_fraction)
            if coarse_path is None:
                ys, xs = np.arange(-ry, ry + 1), np.arange(-rx, rx + 1)
                if len(ys)*len(xs) > 441 and ry < r.shape[0] and rx < r.shape[1]:
                    grid, _ = _fft_coarse(r, m, rv, mv, ry, rx, overlap_fraction*min(rv.sum(), mv.sum()),
                                          coarse_score, keep_axes=keep_axes)
                else:
                    grid = np.array([[coarse_score(y, x) for x in xs] for y in ys])
                accepted = grid >= -1
            else:
                _, y, x = coarse_path[i]
                ys = np.unique(_refinement_positions(y, ry, refinement_radius, refinement_step).round(4))
                xs = np.unique(_refinement_positions(x, rx, refinement_radius, refinement_step).round(4))
                grid = np.array([[score(y, x) for x in xs] for y in ys])
                accepted = (grid > -1) & (grid >= min_ncc)
            # An unconstrained axis only needs its best match per constrained lag.
            if keep_axes == (0,):
                iy, ix = np.arange(len(ys)), grid.argmax(axis=1)
            elif keep_axes == (1,):
                iy, ix = grid.argmax(axis=0), np.arange(len(xs))
            else:
                iy, ix = np.nonzero(accepted)
            use = accepted[iy, ix]
            iy, ix = iy[use], ix[use]
            yield np.column_stack((grid[iy, ix], ys[iy], xs[ix]))

    coarse_path = _monotone_path(rows(), directions, keep_axes)
    path = _monotone_path(rows(coarse_path), directions, keep_axes)
    return [
        {"sample_dy": 0., "sample_dx": 0., "highpass_ncc": 1., "search_boundary": False}
        if i == reference else _registration_report(ref, frame, rv, np.isfinite(frame), coarse, fine, ry, rx)
        for i, (frame, coarse, fine) in enumerate(zip(guides, coarse_path, path))
    ]


def estimate_row_shifts_1d(
    image_2d: np.ndarray,
    max_shift: int = 12,
    reference_mode: str = "neighbor_chain",
    damping: float = 0.85,
) -> np.ndarray:
    """Estimate 1D per-row horizontal shifts along axis 1 (fast-scan axis) from a 2D HAADF map.

    Returns `shifts` of shape `(ny,)` such that resampling `image[y, x + shifts[y]]` aligns features.
    """
    img = np.asarray(image_2d, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Expected 2D image for row-by-row alignment")
    ny, nx = img.shape
    if ny < 2 or nx < 4 or max_shift <= 0:
        return np.zeros(ny, dtype=np.float64)

    max_s = min(int(max_shift), nx // 3)
    # Detrend each row gently to emphasize structural gradients/interfaces
    detrended = np.full_like(img, np.nan)
    for y in range(ny):
        fit_checkpoint()
        row = img[y]
        finite = np.isfinite(row)
        if np.count_nonzero(finite) < 4:
            continue
        med = np.median(row[finite])
        clean = np.where(finite, row - med, np.nan)
        detrended[y] = np.where(finite, np.gradient(clean), np.nan)

    def best_1d_shift(ref_1d: np.ndarray, mov_1d: np.ndarray) -> float:
        best_c, best_d = -2.0, 0
        def score(r, m):
            valid = np.isfinite(r) & np.isfinite(m)
            if valid.sum() < 4: return -2.
            r,m = r[valid],m[valid]
            denom = float(np.sqrt(np.dot(r,r)*np.dot(m,m)))
            return float(np.dot(r,m)/denom) if denom > 1e-12 else -2.
        for d in range(-max_s, max_s + 1):
            x0, x1 = max(0, -d), min(nx, nx - d)
            if x1 - x0 < max(4, nx // 3):
                continue
            r_seg = ref_1d[x0:x1]
            m_seg = mov_1d[x0 + d : x1 + d]
            c = score(r_seg,m_seg)
            if c > best_c:
                best_c, best_d = c, d
        # Subpixel 3-point parabolic refinement around best_d
        if -max_s < best_d < max_s:
            vals = []
            for dd in (best_d - 1, best_d, best_d + 1):
                x0, x1 = max(0, -dd), min(nx, nx - dd)
                r_seg = ref_1d[x0:x1]
                m_seg = mov_1d[x0 + dd : x1 + dd]
                vals.append(score(r_seg,m_seg))
            denom_p = 2.0 * (vals[0] - 2.0 * vals[1] + vals[2])
            if abs(denom_p) > 1e-12 and vals[1] >= vals[0] and vals[1] >= vals[2]:
                frac = np.clip((vals[0] - vals[2]) / denom_p, -0.5, 0.5)
                return float(best_d + frac)
        return float(best_d)

    shifts = np.zeros(ny, dtype=np.float64)
    if reference_mode == "median_profile":
        ref_prof = np.full(nx,np.nan)
        supported = np.isfinite(detrended).any(axis=0)
        ref_prof[supported] = np.nanmedian(detrended[:,supported],axis=0)
        for y in range(ny):
            fit_checkpoint()
            shifts[y] = best_1d_shift(ref_prof, detrended[y])
    else:
        # Neighbor-chained relative shift with zero-mean drift removal so straight vertical features stay vertical
        rel = np.zeros(ny, dtype=np.float64)
        for y in range(1, ny):
            fit_checkpoint()
            rel[y] = best_1d_shift(detrended[y - 1], detrended[y]) * damping
        cum = np.cumsum(rel)
        # Remove linear shear trend only if minimal, keep zero-median centering
        shifts = cum - np.median(cum)
    return np.clip(shifts, -max_s, max_s)
