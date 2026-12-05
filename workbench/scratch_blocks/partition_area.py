"""Independent, non-destructive output port of an automatic partition block."""
from __future__ import annotations

import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..kernels.large_arrays import empty_output, reduce_array, tiles
from ..packet import DataPacket, ValueStats
from ..plotting import make_image_figure, make_spectra_figure


def compute(pkt: DataPacket, params, ctx):
    if 'partition_segments' in pkt.meta:
        from ..image_lines import slice_packet
        index = int(params['area_index'])
        axis, bounds = pkt.meta['partition_segments']
        if not 1 <= index < len(bounds):
            why = f'area {index} 不在当前分段范围内'
            return pkt.copy_with(meta={**pkt.meta, 'unavailable': True}, warnings=[*pkt.warnings, why])
        out = slice_packet(pkt, {axis: bounds[index-1:index+1]}, f'segment_area_{index}')
        return out.copy_with(meta={**out.meta, 'segment_area': index})

    source = pkt.meta.get("partition_source")
    if not isinstance(source, DataPacket):
        raise ValueError("area 只能接在自动分区之后")
    index = int(params["area_index"])
    masks = pkt.meta["partition_area_masks"]
    spatial_shape = tuple(n for ax, n in zip(source.axes, source.data.shape) if ax != "E")
    mask = masks.get(index)
    if mask is None:
        mask = np.zeros(spatial_shape, dtype=bool)
    unavailable = not np.any(mask)
    support = np.expand_dims(mask, source.axes.index("E"))
    def masked(array):
        if unavailable:
            return np.broadcast_to(np.array(np.nan), array.shape)
        valid = np.broadcast_to(support, array.shape)
        out = empty_output(array.shape)
        for k in tiles(array.shape):
            out[k] = np.where(valid[k], array[k], np.nan)
        return out

    data = masked(source.data)
    haadf = source.haadf
    warnings = list(dict.fromkeys(pkt.warnings + source.warnings))
    from .spatial_crop import companion_axes
    non_e = [a for a in source.axes if a != 'E']
    def mask_for(array):
        names = companion_axes(source,array,'区域伴随图像')
        remaining = [a for a in non_e if a in names]
        return mask.any(axis=tuple(i for i,a in enumerate(non_e) if a not in names)).transpose([remaining.index(a) for a in names])
    if haadf is not None:
        try:
            haadf = np.where(mask_for(haadf), haadf, np.nan)
        except ValueError:
            # No spatial calibration linking the HAADF grid to the partition grid: do not invent one.
            haadf = None
            warnings.append("区域掩膜与 HAADF 网格不同；area 不显示未映射的 HAADF，上游原图保留。")
    if unavailable:
        ctx['output_value_stats'] = ValueStats()  # known all-NaN broadcast; no 4D rescan
        warnings.append(f"area {index} 在当前分区中无有效像素；保留积木与下游设置，暂停该分支。")
    region_masks = {}
    for name,value in source.masks.items():
        try:
            region_masks[name] = value & mask_for(value)
        except ValueError:
            warnings.append(f'掩膜 {name} 网格不匹配，区域输出未沿用。')
    region_masks[f"area {index}"] = mask.copy()
    return source.copy_with(
        data=data, haadf=haadf, masks=region_masks, series={},
        background=masked(source.background) if source.background is not None and source.background.shape == data.shape else None,
        meta={**source.meta, "area_index": index, "area_mask": mask, "unavailable": unavailable},
        warnings=warnings, provenance=source.provenance + [f"partition_area_{index}"],
    )


def render(pkt, params, ctx):
    index = int(params["area_index"])
    if pkt.meta.get("unavailable"):
        return [], {}, "needs_review", "; ".join(pkt.warnings)
    if pkt.meta.get('segment_area') and 'area_mask' not in pkt.meta:
        from ..image_lines import render as render_segment
        return render_segment(pkt, params, ctx)
    spectra = np.moveaxis(pkt.data, pkt.axes.index("E"), -1)
    # Outside the mask the packet is already NaN. No dense gather is needed.
    mean = reduce_array(spectra, tuple(range(spectra.ndim - 1)), 'display_mean')
    figs = []
    mask = pkt.meta["area_mask"]
    image = pkt.haadf if pkt.haadf is not None else mask.astype(float)
    if image.ndim > 2:
        image = reduce_array(image, tuple(range(image.ndim - 2)), 'nanmean')
    if image.ndim == 2:
        from .spatial_crop import companion_axes
        spatial_axes = companion_axes(pkt,pkt.haadf,'HAADF') if pkt.haadf is not None else [ax for ax in pkt.axes if ax != 'E']
        x_axis, y_axis = spatial_axes[-1], spatial_axes[-2]
        figs.append(make_image_figure(image, slot_id="area_image",
                                      title=f"area {index} · HAADF" if pkt.haadf is not None else f"area {index} · mask",
                                      x_vals=pkt.axis_values(x_axis), y_vals=pkt.axis_values(y_axis),
                                      x_label=pkt.axis_label(x_axis), y_label=pkt.axis_label(y_axis),
                                      local_origin=pkt.haadf is not None))
    figs.append(make_spectra_figure(pkt.axis_values("E"), {f"area {index}": mean}, slot_id="area_mean_eels",
                                    title=f"area {index} · EELS", e_label=pkt.axis_label("E")))
    return figs, {"有效区域像素": int(np.count_nonzero(mask))}, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(
    block_id="partition_area", title="area", category="partition",
    summary="独立区域输入。保留命名轴、物理坐标和区内科学信号；区外设为 NaN，自动裁去全 NaN 行列，不与其他区域混合。",
    requires_all_axes=["E"], produces_desc="独立区域数据，可继续追加处理积木",
    params=[ParamSpec("area_index", "区域", kind="hidden", default=1)],
    compute_fn=compute, render_fn=render,
)
