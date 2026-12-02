"""Non-overlapping spatial pooling with explicit edge and missing-support policies."""
from __future__ import annotations

import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..kernels.npy_io import AxisCoord
from .spatial_crop import SPATIAL, integer, render as render_spatial, transform_companions, transformed_meta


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
        coord = coords.setdefault(axis, AxisCoord(1., 0., "px"))
        coord.offset += (factor - 1) * coord.scale / 2
        coord.scale *= factor
    def pool(array, axes, mask):
        # Reshape all spatial blocks before reducing once. This avoids the wrong
        # weighting that repeated nanmean would give partly missing 2D blocks.
        slices, shape, reduction = [], [], []
        for i, axis in enumerate(axes):
            factor = factors.get(axis, 1)
            count = array.shape[i] // factor
            slices.append(slice(0, count * factor))
            shape.extend((count, factor))
            reduction.append(2 * i + 1)
        blocks = np.asarray(array[tuple(slices)]).reshape(shape)
        reduction = tuple(reduction)
        if mask:
            return np.all(blocks, axis=reduction)
        valid = np.all(np.isfinite(blocks), axis=reduction)
        with np.errstate(invalid="ignore", over="ignore"):
            result = np.sum(blocks, axis=reduction, dtype=np.float64)
            if mode == "mean":
                result /= np.prod([shape[i] for i in reduction])
        return np.where(valid, result, np.nan)
    data = pool(pkt.data, pkt.axes, False)
    haadf, masks, background = transform_companions(pkt, pool)
    if np.any(~np.isfinite(pkt.data)):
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
        ParamSpec("pool_mode", "合并方式", kind="select", default="sum", options=[
            {"value": "sum", "label": "求和（累加计数）"}, {"value": "mean", "label": "平均"}]),
        ParamSpec("edge_policy", "非整除边缘", kind="select", default="trim", options=[
            {"value": "trim", "label": "裁去末端余量并提示"}, {"value": "error", "label": "拒绝非整除尺寸"}]),
    ], compute_fn=compute, render_fn=render,
)
