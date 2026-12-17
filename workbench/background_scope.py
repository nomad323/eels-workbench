"""Apply an existing background block to the union of named q channel ranges."""
from dataclasses import replace
from functools import wraps

import numpy as np

from .block_spec import ParamSpec
from .kernels.large_arrays import empty_output, tiles
from .kernels.npy_io import AxisCoord

MODE = 'background_scope'
RANGES = 'background_q_ranges'
SEGMENTED = 'q_segments'
OUTSIDE = '当前 q 通道不在选区内，未扣背底'


def q_size(pkt):
    return pkt.data.shape[pkt.axes.index('q')] if pkt is not None and 'q' in pkt.axes else None


def selected_q(ranges, q):
    """Map a full-grid q index to a compact fit index; None means no fit here."""
    if ranges is None:
        return q
    offset = 0
    for start, stop in ranges:
        if start <= q < stop:
            return offset + q - start
        offset += stop - start
    return None


def _ranges(value, size):
    if not isinstance(value, list) or any(
        not isinstance(p, list) or len(p) != 2 or not all(type(v) is int for v in p)
        or not 0 <= p[0] < p[1] <= size for p in value
    ):
        raise ValueError(f'q 选区须为非空的整数通道区间 [起点, 终点)，边界范围 0–{size}')
    ranges = sorted(p.copy() for p in value)
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError('q 选区不能重叠')
    return ranges


def _copy(dst, src):
    for key in tiles(dst.shape):
        dst[key] = src[key]


def scoped_ranges(pkt, params):
    if params.get(MODE, 'all') == 'all':
        return None
    if params[MODE] != SEGMENTED:
        raise ValueError('未知背底扣除范围')
    size = q_size(pkt)
    if size is None:
        raise ValueError('分段扣背底需要 q 轴；请切换回全区')
    return _ranges(params.get(RANGES, []), size)


def scoped_input(pkt, ranges):
    """Use the same q union for initial candidate discovery and the formal fit."""
    if ranges is None:
        return pkt
    axis = pkt.axes.index('q')
    source = np.moveaxis(pkt.data, axis, 0)
    count = sum(b - a for a, b in ranges)
    if len(ranges) == 1:
        compact = source[slice(*ranges[0])]
    else:
        compact = empty_output((count, *source.shape[1:]), source.dtype)
        offset = 0
        for a, b in ranges:
            _copy(compact[offset:offset + b - a], source[a:b])
            offset += b - a
    q = np.concatenate([np.arange(a, b) for a, b in ranges])
    coord = pkt.coords.get('q', AxisCoord()).selected(q_size(pkt), q)
    return pkt.copy_with(data=np.moveaxis(compact, 0, axis), coords={**pkt.coords, 'q': coord},
                         series={}, haadf=None, masks={}, background=None)


def _scoped_fit(compute, pkt, params, ctx):
    mode = params.get(MODE, 'all')
    if mode == SEGMENTED or RANGES in pkt.meta or 'zlp_fit' in pkt.meta:
        # Scoped diagnostics index the compact q grid, never an upstream fit grid.
        pkt = pkt.copy_with(meta={k: v for k, v in pkt.meta.items()
                                  if k not in (RANGES, 'toolbox_zlp', 'pl_info', 'pearson_raw_1d', 'window_editor', 'zlp_fit')})
    ranges = scoped_ranges(pkt, params)
    if ranges is None:
        return compute(pkt, params, ctx)
    if not ranges:
        reason = '分段扣背底尚无 q 选区，请添加选区或切换全区。'
        return pkt.copy_with(background=None, warnings=[*pkt.warnings, reason],
                             meta={**pkt.meta, RANGES: [], 'unavailable': True, 'window_editor': {}})

    compact = scoped_input(pkt, ranges)
    axis = pkt.axes.index('q')
    source = np.moveaxis(pkt.data, axis, 0)
    size, count = source.shape[0], q_size(compact)
    fitted = compute(compact, params, ctx)
    warnings = fitted.warnings
    if pkt.series:
        warnings = [*warnings, '附带的一维谱没有 q 轴，分段扣背底不输出这些附带谱。']
    meta = {**fitted.meta, RANGES: ranges}
    provenance = [*fitted.provenance, f'background_q_ranges_{ranges}']
    if fitted.background is None:
        return pkt.copy_with(background=None, series={}, meta=meta, warnings=warnings, provenance=provenance)

    # Scatter to the original grid. Do not invent a fitted background where no
    # subtraction happened, and do not replace failed in-range fits with raw data.
    if count == size:
        data, background = fitted.data, fitted.background
    else:
        data, background = empty_output(pkt.data.shape), empty_output(pkt.data.shape)
        out, bg = (np.moveaxis(arr, axis, 0) for arr in (data, background))
        fit_data, fit_bg = (np.moveaxis(arr, axis, 0) for arr in (fitted.data, fitted.background))
        end = offset = 0
        for a, b in [*ranges, (size, size)]:
            if end < a:
                _copy(out[end:a], source[end:a])
                gap = bg[end:a]
                for key in tiles(gap.shape):
                    gap[key] = np.nan
            if a < b:
                stop = offset + b - a
                _copy(out[a:b], fit_data[offset:stop])
                _copy(bg[a:b], fit_bg[offset:stop])
                offset = stop
            end = b
    return pkt.copy_with(data=data, background=background, series={}, meta=meta,
                         warnings=warnings, provenance=provenance)


def with_background_scope(definition):
    """Opt in explicitly; other spectral operators are not background fits."""
    @wraps(definition.compute_fn)
    def compute(pkt, params, ctx):
        return _scoped_fit(definition.compute_fn, pkt, params, ctx)

    def render(pkt, params, ctx):
        ranges = pkt.meta.get(RANGES)
        if ranges == []:
            return [], {}, 'needs_review', '; '.join(pkt.warnings)
        figures, metrics, status, reason = definition.render_fn(pkt, params, ctx)
        if ranges:
            metrics = {**metrics, 'q 扣除范围': '、'.join(f'[{a}, {b})' for a, b in ranges)}
        return figures, metrics, status, reason

    specs = [
        ParamSpec(MODE, '扣背底范围', kind='select', default='all', options=[
            {'value': 'all', 'label': '全区'}, {'value': SEGMENTED, 'label': '分段（沿 q 轴）'}]),
        ParamSpec(RANGES, 'q 选区边界', kind='q_background_ranges', default=[],
                  description='输入网格通道边界 [起点, 终点)，终点不含；选区外不扣背底。'),
    ]
    return replace(definition, params=specs + definition.params, compute_fn=compute, render_fn=render)
