"""Non-overlapping spatial pooling with explicit edge and missing-support policies."""
from __future__ import annotations

import math
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..kernels import large_arrays
from ..kernels.large_arrays import empty_output, reduction_tiles, tile_shape, tiles
from ..packet import ValueStats
from .. import registered_sum
from ..kernels.npy_io import AxisCoord
from .spatial_crop import SPATIAL, integer, render as render_spatial, transform_companions, transformed_meta


class _Projection:
    """Observe finalized output tiles while hot, instead of rereading a multi-GiB file for display and state."""
    def __init__(self, shape, axes):
        self.keep = [i for i, ax in enumerate(axes) if ax in SPATIAL][-2:]
        self.reduce = tuple(i for i in range(len(shape)) if i not in self.keep)
        shape = tuple(shape[i] for i in self.keep)
        self.total = np.zeros(shape)
        self.count = np.zeros(shape, dtype=np.intp)
        self.stats = ValueStats()

    def add(self, key, part, valid=None):
        if valid is None:
            valid = np.isfinite(part)
        n = int(np.count_nonzero(valid))
        self.stats.add(part, n)
        dst = tuple(key[i] for i in self.keep)
        if n == part.size:
            self.total[dst] += np.sum(part, axis=self.reduce)
            self.count[dst] += math.prod(part.shape[i] for i in self.reduce)
        elif n:
            self.total[dst] += np.sum(part, axis=self.reduce, where=valid)
            self.count[dst] += valid.sum(axis=self.reduce)

    def mean(self):
        np.divide(self.total, self.count, out=self.total, where=self.count != 0)
        self.total[self.count == 0] = np.nan
        return self.total


def _pool_array(array, factors, mode, mask=False, *, check_trim=False, projection=None):
    shape = tuple(n // f for n, f in zip(array.shape, factors))
    out = empty_output(shape, bool if mask else np.float64)
    group = math.prod(factors)
    missing = False
    if group == 1:
        # Default on insertion. No reshape/reduction, cube-sized bool mask or
        # eager source promotion. Keep independent storage and strict Inf → NaN.
        for key in tiles(shape):
            target = out[key]
            np.copyto(target, array[key], casting='unsafe')
            valid = None
            if not mask and array.dtype.kind == 'f':
                valid = np.isfinite(target)
                if not valid.all():
                    missing = True
                    np.copyto(target, np.nan, where=~valid)
            if projection is not None:
                projection.add(key, target, valid)
        return out, missing

    ends = tuple(n * f for n, f in zip(shape, factors))
    trimmed = array[tuple(slice(end) for end in ends)]
    # Split each dimension in place (even a transposed or trimmed view). Do
    # not flatten the source or gather pixels into a second dense volume.
    blocks = trimmed.reshape(tuple(v for pair in zip(shape, factors) for v in pair))
    axes = tuple(range(1, blocks.ndim, 2))
    with np.errstate(invalid='ignore', over='ignore'):
        for src, dst, first, last in reduction_tiles(blocks.shape, axes, tile_shape(blocks.shape)):
            part, target = blocks[src], out[dst]
            if part.dtype.kind == 'f' and part.dtype.itemsize > 8:
                part = part.astype(np.float64)  # preserve the science input's representable domain
            if mask:
                if first:
                    np.all(part, axis=axes, out=target)
                else:
                    target &= np.all(part, axis=axes)
                continue
            if first:
                np.sum(part, axis=axes, dtype=np.float64, out=target)
            else:
                target += np.sum(part, axis=axes, dtype=np.float64)
            if array.dtype.kind == 'f' and not np.isfinite(target).all():
                # Preserve finite-input overflow as before; only nonfinite
                # *contributors* invalidate a cell, including lone +/-Inf.
                invalid = ~np.isfinite(part).all(axis=axes)
                if invalid.any():
                    missing = True
                    np.copyto(target, np.nan, where=invalid)
            if last:
                if mode == 'mean':
                    target /= group
                if projection is not None:
                    projection.add(dst, target)
    # The existing warning covers the whole primary input, including discarded
    # edges. Inspect only disjoint edge slabs, never rescan the kept volume.
    if check_trim and not missing and array.dtype.kind == 'f':
        kept = [slice(None)] * array.ndim
        for i, end in enumerate(ends):
            if end != array.shape[i]:
                kept[i] = slice(end, None)
                edge = array[tuple(kept)]
                if any(not np.isfinite(edge[k]).all() for k in tiles(edge.shape)):
                    missing = True
                    break
                kept[i] = slice(end)
    return out, missing


def compute(pkt, params, ctx):
    mode = params.get("pool_mode", "sum")
    edge = params.get("edge_policy", "trim")
    if mode not in ("sum", "mean") or edge not in ("trim", "error"):
        raise ValueError("Pooling 仅支持 sum/mean 和 trim/error 边界策略")
    factors, warnings = {}, list(pkt.warnings)
    coords = pkt.copy_with().coords
    for axis in pkt.axes:
        if axis not in SPATIAL:
            continue
        factor = integer(params.get(axis + "_factor", 1), axis + " 合并因子", 1)
        length = pkt.data.shape[pkt.axes.index(axis)]
        if factor > length:
            raise ValueError(f"{axis} 合并因子不能超过轴长度 {length}")
        if length % factor:
            if edge == "error":
                raise ValueError(f"{axis} 长度 {length} 不能被合并因子 {factor} 整除")
            warnings.append(f"Pooling：{axis} 末端 {length % factor} 个像素未参与合并；原始数据保留在上游。")
        factors[axis] = factor
        if factor > 1:
            from ..kernels.nan_lines import require_contiguous
            require_contiguous(pkt, [axis], "像素合并")
        coord = coords.setdefault(axis, AxisCoord(1., 0., "px"))
        coord.offset += (factor - 1) * coord.scale / 2
        coord.scale *= factor
    def axis_factors(axes):
        return tuple(factors.get(axis, 1) for axis in axes)

    main_factors = axis_factors(pkt.axes)
    if registered_sum.enabled(params) and math.prod(main_factors) > 1 and 'E' in pkt.axes:
        return registered_sum.reduce_groups(pkt.copy_with(warnings=warnings), factors, set(), slice(None), mode, params, coords)
    shape = tuple(n // f for n, f in zip(pkt.data.shape, main_factors))
    # For mapped results the extra passes for the 1D/2D projection and exact
    # claim check otherwise fault the output back from disk. Same finite counts.
    display_shape = [n for n, ax in zip(shape, pkt.axes) if ax in SPATIAL][-2:]
    projection = (_Projection(shape, pkt.axes) if math.prod(shape) * 8 >= large_arrays.MAP_BYTES
                  and len(display_shape) < len(shape) and math.prod(display_shape) <= large_arrays.TILE_VALUES else None)
    data, missing = _pool_array(pkt.data, main_factors, mode, check_trim=True, projection=projection)
    if projection is not None:
        ctx['spatial_preview'] = (data, projection.mean())
        ctx['output_value_stats'] = projection.stats
    haadf, masks, background = transform_companions(pkt, lambda a, axes, mask: _pool_array(a, axis_factors(axes), mode, mask)[0])
    if missing:
        warnings.append("Pooling：含缺测/非有限像素的合并单元保留 NaN，不按零补齐或跨支持域求平均；掩膜采用全覆盖规则。")
    return pkt.copy_with(data=data, coords=coords, haadf=haadf, masks=masks, background=background,
                         series={}, meta=transformed_meta(pkt), warnings=list(dict.fromkeys(warnings)),
                         provenance=pkt.provenance + [f"spatial_pooling_{mode}_{factors}_{edge}_strict_support"])


def render(pkt, params, ctx):
    return render_spatial(pkt, params, {**ctx, "block_id": "spatial_pooling"})


BLOCK_SPEC = BlockDefinition(
    block_id="spatial_pooling", title="Pooling · 像素合并", category="geometry",
    summary="沿命名空间轴 x/y/z 按整数因子做不重叠像素合并，可选求和（默认，累加计数）或平均。因子 1 保持该轴；E/q/t 不合并。同步变换 HAADF、背景和掩膜；标尺步长乘因子、原点移到合并像素中心。非整除边缘可明确裁去并警告或拒绝执行；任何缺测保持 NaN，掩膜须全部覆盖。旧分区/逐像素诊断和附带积分谱需在新网格重算。",
    requires_any_axes=list(SPATIAL), produces_desc="降采样的空间网格；保留能量、动量和帧轴",
    params=[ParamSpec(axis + "_factor", axis + " 合并因子", kind="number", default=1, min_val=1, step=1) for axis in SPATIAL] + [
        *registered_sum.controls(),
        ParamSpec("pool_mode", "合并方式", kind="select", default="sum", options=[
            {"value": "sum", "label": "求和（累加计数）"}, {"value": "mean", "label": "平均"}]),
        ParamSpec("edge_policy", "非整除边缘", kind="select", default="trim", options=[
            {"value": "trim", "label": "裁去末端余量并提示"}, {"value": "error", "label": "拒绝非整除尺寸"}]),
    ], native_input=True, compute_fn=compute, render_fn=render,
)
