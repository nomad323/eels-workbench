"""Named spatial pixel cropping; no file access or implicit q/E/t reduction."""
from __future__ import annotations

import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..kernels.large_arrays import copy_output, reduce_array
from ..kernels.npy_io import AxisCoord
from ..packet import DataPacket
from ..plotting import make_image_figure, make_spectra_figure

SPATIAL = ("y", "x", "z")


def integer(value, name, minimum=0):
    if isinstance(value, bool):
        raise ValueError(f"{name} 须为整数")
    try:
        number = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"{name} 须为整数") from None
    if not np.isfinite(number) or not number.is_integer() or number < minimum:
        raise ValueError(f"{name} 须为不小于 {minimum} 的整数")
    return int(number)


def companion_axes(pkt, array, name):
    # Supported named grids, including frame-resolved HAADF and q-resolved masks.
    if array.ndim == 0 and not any(a in SPATIAL for a in pkt.axes):
        return []  # position-integrated scalar companion, not a spatial image
    candidates = [[a for a in pkt.axes if a not in ("E", "q")],
                  [a for a in pkt.axes if a != "E"],
                  [a for a in pkt.axes if a in SPATIAL]]
    if "y" in pkt.axes and "x" in pkt.axes:
        candidates.append(["y", "x"])
    for axes in candidates:
        if axes and tuple(pkt.data.shape[pkt.axes.index(a)] for a in axes) == array.shape:
            return axes
    raise ValueError(f"{name} 与当前命名空间网格不匹配；不能伪同步裁剪/合并像素")


def transform_companions(pkt, transform):
    haadf = None if pkt.haadf is None else transform(pkt.haadf, companion_axes(pkt, pkt.haadf, "HAADF"), False)
    masks = {name: transform(np.asarray(mask, dtype=bool), companion_axes(pkt, mask, f"掩膜 {name}"), True)
             for name, mask in pkt.masks.items()}
    background = None
    if pkt.background is not None:
        if pkt.background.shape != pkt.data.shape:
            raise ValueError("背景与主科学数组网格不匹配")
        background = transform(pkt.background, pkt.axes, False)
    return haadf, masks, background


def transformed_meta(pkt):
    # Derived upstream diagnostics are not recalculated by a spatial operator.
    # Keep calibration origins (used to map HAADF coordinates), source role and
    # energy-zero flags; do not pass stale grid arrays/means to downstream tools.
    excluded = ("partition_", "zlp_shift", "zlp_valid", "zlp_good", "zlp_binding",
                "before_mean", "zlp_after_mean", "aligned_", "row_shifts", "area_mask", "window_editor")
    return {key: value for key, value in pkt.meta.items() if not key.startswith(excluded)}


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
    title = "裁剪结果" if ctx.get("block_id", "spatial_crop") == "spatial_crop" else "像素合并结果"
    figures = []
    axes = [a for a in pkt.axes if a in SPATIAL]
    # Preview-only mean projection: never removes E/q/t from the scientific packet.
    if axes:
        display_axes = axes[-2:]
        reduction = tuple(i for i, a in enumerate(pkt.axes) if a not in display_axes)
        preview = ctx.get('spatial_preview')
        if preview is not None and preview[0] is pkt.data:
            image = preview[1]
        else:
            image = (reduce_array(pkt.data, reduction) if reduction else
                     np.where(np.isfinite(pkt.data), pkt.data, np.nan))
        if image.ndim == 1:
            figures.append(make_spectra_figure(pkt.axis_values(display_axes[0]), {title: image},
                            slot_id="spatial_profile", title=title, e_label=pkt.axis_label(display_axes[0])))
        else:
            y, x = display_axes
            figures.append(make_image_figure(image, slot_id="spatial_image", title=title + " · 均值投影（仅预览）",
                            x_vals=pkt.axis_values(x), y_vals=pkt.axis_values(y),
                            x_label=pkt.axis_label(x), y_label=pkt.axis_label(y), cmap="viridis", norm_mode="asinh",
                            local_origin=pkt.modality == 'HAADF'))
    return figures, {"输出形状": " × ".join(map(str, pkt.data.shape)), "命名轴": ", ".join(pkt.axes)}, \
        "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(
    block_id="spatial_crop", title="Crop · 空间裁剪（旧配方）", category="geometry",
    summary="按命名空间轴 x/y/z 的像素索引裁剪（起点包含、终点不包含，终点 0 表示到末端）。同步裁剪 HAADF、背景和掩膜并更新坐标原点；不裁切 E/q/t，不修改上游原数组。旧分区/逐像素诊断和附带积分谱保留在上游，必要时在新网格重算。",
    requires_any_axes=list(SPATIAL), produces_desc="保留原命名轴的裁剪数据包",
    params=[spec for axis in SPATIAL for spec in (
        ParamSpec(axis + "_start", axis + " 起点 (px)", kind="number", default=0, min_val=0, step=1),
        ParamSpec(axis + "_stop", axis + " 终点 (0=末端)", kind="number", default=0, min_val=0, step=1),
    )], native_input=True, compute_fn=compute, render_fn=render,
)
