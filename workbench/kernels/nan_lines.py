"""Compact all-NaN scan lines without treating Inf or partial gaps as missing lines."""
from itertools import product

import numpy as np

from .large_arrays import empty_output, tiles
from .npy_io import AxisCoord
from ..fit_jobs import fit_checkpoint
from ..packet import ValueStats
from ..scratch_blocks.spatial_crop import SPATIAL, companion_axes


def _runs(indices):
    """(source slice, packed slice) pairs; no fancy-index copy of a volume."""
    breaks = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1, indices.size]
    return tuple((slice(int(indices[lo]), int(indices[hi-1])+1), slice(lo, hi))
                 for lo, hi in zip(breaks[:-1], breaks[1:]))


def grid_selector(kept):
    """Select retained named-axis runs; use a view for a contiguous grid."""
    runs = {a: _runs(indices) for a, indices in kept.items()}
    whole = ((slice(None), slice(None)),)

    def cut(array, axes):
        grid = [runs.get(a, whole) for a in axes]
        if all(len(parts) == 1 for parts in grid):
            return array[tuple(parts[0][0] for parts in grid)]
        shape = tuple(kept[a].size if a in kept else n for a, n in zip(axes, array.shape))
        out = empty_output(shape, array.dtype)
        for regions in product(*grid):
            fit_checkpoint()
            src, dst = zip(*regions)
            np.copyto(out[dst], array[src])
        return out

    return cut


def trim_nan_lines(pkt, block_id, ctx):
    data = pkt.data
    stats = ctx.get('output_value_stats')
    if stats is not None and stats.finite == data.size:
        return pkt
    spatial = {i: np.zeros(data.shape[i], bool) for i, axis in enumerate(pkt.axes) if axis in SPATIAL}
    if not spatial or not data.size or data.dtype.kind not in 'fc':
        return pkt
    pending = dict(spatial)
    for key in tiles(data.shape):
        active = {i: used for i, used in pending.items() if not used[key[i]].all()}
        if not active:
            continue
        fit_checkpoint()
        supported = ~np.isnan(data[key])
        for i, used in active.items():
            used[key[i]] |= supported.any(axis=tuple(j for j in range(data.ndim) if j != i))
            if used.all():
                pending.pop(i)
        if not pending:
            return pkt

    if not next(iter(spatial.values())).any():
        # A zero-sized result has no physical grid to render/sample. Preserve the
        # all-NaN evidence rather than manufacturing an arbitrary retained line.
        ctx['output_value_stats'] = ValueStats()
        warning = '处理结果全部为 NaN，保留缺测网格供复核。'
        return pkt.copy_with(meta={**pkt.meta, 'unavailable': True, 'nan_line_all_missing': True},
                             warnings=[*pkt.warnings, warning])

    kept = {pkt.axes[i]: np.flatnonzero(used) for i, used in pending.items()}
    cut = grid_selector(kept)
    original_sizes = dict(zip(pkt.axes, data.shape))

    warnings = list(pkt.warnings)

    def companion(array, name):
        try:
            axes = companion_axes(pkt, array, name)
        except ValueError:
            warnings.append(f'{name} 与科学数组网格不匹配，自动裁剪后不沿用；原数组保留在上游。')
            return None
        return cut(array, axes)

    coords = pkt.copy_with().coords
    for a, indices in kept.items():
        coords[a] = coords.get(a, AxisCoord(1., 0., 'px')).selected(original_sizes[a], indices)
    haadf = None if pkt.haadf is None else companion(pkt.haadf, 'HAADF')
    masks = {name: selected for name, mask in pkt.masks.items()
             if (selected := companion(mask, f'掩膜 {name}')) is not None}
    background = None
    if pkt.background is not None:
        if pkt.background.shape == data.shape:
            background = cut(pkt.background, pkt.axes)
        else:
            warnings.append('背景与科学数组网格不匹配，自动裁剪后不沿用。')

    # Index mapping is relative to this node's computed grid, not to the
    # original acquisition. The fitting viewer uses it for upstream spectra
    # and for model parameters diagnosed before deletion.
    meta = {**pkt.meta, 'nan_line_indices': kept}
    non_e = [a for a in pkt.axes if a != 'E']
    if block_id == 'haadf_row_align':
        plane = meta['aligned_plane_axes']
        meta['aligned_guide'] = cut(meta['aligned_guide'], plane)
        trace = [a for a in plane if a != meta['aligned_axis']]
        meta['row_shifts_px'] = cut(meta['row_shifts_px'], trace)
    if block_id == 'zlp_energy_align':
        for key in ('zlp_shift_eV', 'zlp_valid'):
            if key in meta:
                meta[key] = cut(meta[key], non_e)
        if 'zlp_binding' in meta:
            binding = meta['zlp_binding']
            meta['zlp_binding'] = {**binding, 'reference_zero_eV': cut(binding['reference_zero_eV'], non_e)}
    if block_id == 'partition_area' and 'area_mask' in meta:
        meta['area_mask'] = cut(meta['area_mask'], non_e)
    if block_id == 'spectrum_normalize':
        meta['normalization_factor'] = cut(meta['normalization_factor'], non_e)

    out = cut(data, pkt.axes)
    preview = ctx.get('spatial_preview')
    if preview is not None and preview[0] is data:
        ctx['spatial_preview'] = (out, cut(preview[1], [a for a in pkt.axes if a in SPATIAL][-2:]))
    # Removing only NaN preserves ValueStats' finite count and extrema.
    counts = {a: original_sizes[a] - indices.size for a, indices in kept.items()}
    return pkt.copy_with(data=out, coords=coords, haadf=haadf, background=background, masks=masks,
                         meta=meta, warnings=list(dict.fromkeys(warnings)),
                         provenance=pkt.provenance + [f'trim_nan_lines_{counts}'])


def pretrim_indices(pkt, indices):
    """Translate packed positions back to this output's pre-trim result grid."""
    kept = pkt.meta.get('nan_line_indices', {})
    return {a: int(kept[a][i]) if a in kept else i for a, i in indices.items()}


class SpatialGridGap(ValueError):
    """The operator needs contiguous acquisition pixels, not packed positions."""


def require_contiguous(pkt, axes, operation):
    gaps = [a for a in axes if a in pkt.coords and pkt.coords[a].indices is not None]
    if gaps:
        raise SpatialGridGap(f'{operation} 需要连续的空间网格；{", ".join(gaps)} 轴有内部缺口（裁去全 NaN 行列，或导入时选择了不连续的扫描行），不能跨缺口把像素当作相邻。')
