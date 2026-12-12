"""Named spatial pixel cropping; no file access or implicit q/E/t reduction."""
from __future__ import annotations

import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..kernels.large_arrays import copy_output
from ..kernels.npy_io import AxisCoord
from ..packet import DataPacket
from ..spatial_preview import render_spatial
from ..kernels.packet_grid import SPATIAL, integer, transform_companions, transformed_meta

def compute(pkt: DataPacket, params, ctx):
    ranges = {}
    coords = pkt.copy_with().coords
    for axis in pkt.axes:
        if axis not in SPATIAL:
            continue
        length = pkt.data.shape[pkt.axes.index(axis)]
        start = integer(params.get(axis + "_start", 0), axis + " 起点")
        stop = integer(params.get(axis + "_stop", 0), axis + " 终点") or length
        if not 0 <= start < stop <= length:
            raise ValueError(f"{axis} 裁剪须满足 0 ≤ 起点 < 终点 ≤ {length}（终点不包含，0 表示轴末端）")
        ranges[axis] = slice(start, stop)
        coords[axis] = coords.get(axis, AxisCoord(1., 0., "px")).selected(length, ranges[axis])
    def crop(array, axes, mask):
        view = array[tuple(ranges.get(axis, slice(None)) for axis in axes)]
        return copy_output(view, bool if mask else np.float64)
    data = crop(pkt.data, pkt.axes, False)
    haadf, masks, background = transform_companions(pkt, crop)
    return pkt.copy_with(data=data, coords=coords, haadf=haadf, masks=masks, background=background,
                         series={}, meta=transformed_meta(pkt),
                         provenance=pkt.provenance + [f"spatial_crop_{ {a: [s.start, s.stop] for a, s in ranges.items()} }"])


def render(pkt, params, ctx):
    return render_spatial(pkt, ctx, "裁剪结果")


BLOCK_SPEC = BlockDefinition(
    block_id="spatial_crop", title="Crop · 空间裁剪（旧配方）", category="geometry",
    summary="按命名空间轴 x/y/z 的像素索引裁剪（起点包含、终点不包含，终点 0 表示到末端）。同步裁剪 HAADF、背景和掩膜并更新坐标原点；不裁切 E/q/t，不修改上游原数组。旧分区/逐像素诊断和附带积分谱保留在上游，必要时在新网格重算。",
    requires_any_axes=list(SPATIAL), produces_desc="保留原命名轴的裁剪数据包",
    params=[spec for axis in SPATIAL for spec in (
        ParamSpec(axis + "_start", axis + " 起点 (px)", kind="number", default=0, min_val=0, step=1),
        ParamSpec(axis + "_stop", axis + " 终点 (0=末端)", kind="number", default=0, min_val=0, step=1),
    )], native_input=True, compute_fn=compute, render_fn=render,
)
