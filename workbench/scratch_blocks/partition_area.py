"""Independent, non-destructive output port of an automatic partition block."""
from __future__ import annotations

import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..packet import DataPacket
from ..plotting import make_image_figure, make_spectra_figure


def compute(pkt: DataPacket, params, ctx):
    source = pkt.meta.get("partition_source")
    if not isinstance(source, DataPacket):
        raise ValueError("area 只能接在自动分区之后")
    index = int(params["area_index"])
    masks = pkt.meta["partition_area_masks"]
    spatial_shape = tuple(n for ax, n in zip(source.axes, source.data.shape) if ax != "E")
    mask = masks.get(index, np.zeros(spatial_shape, dtype=bool))
    unavailable = not np.any(mask)
    support = np.expand_dims(mask, source.axes.index("E"))
    data = np.where(support, source.data, np.nan)
    haadf = source.haadf
    warnings = list(dict.fromkeys(pkt.warnings + source.warnings))
    if haadf is not None:
        if haadf.shape == mask.shape:
            haadf = np.where(mask, haadf, np.nan)
        else:
            # No spatial calibration linking the HAADF grid to the partition grid: do not invent one.
            haadf = None
            warnings.append("区域掩膜与 HAADF 网格不同；area 不显示未映射的 HAADF，上游原图保留。")
    if unavailable:
        warnings.append(f"area {index} 在当前分区中无有效像素；保留积木与下游设置，暂停该分支。")
    region_masks = {name: value & mask for name, value in source.masks.items() if value.shape == mask.shape}
    region_masks[f"area {index}"] = mask.copy()
    return source.copy_with(
        data=data, haadf=haadf, masks=region_masks, series={},
        background=np.where(support, source.background, np.nan) if source.background is not None and source.background.shape == data.shape else None,
        meta={**source.meta, "area_index": index, "area_mask": mask, "unavailable": unavailable},
        warnings=warnings, provenance=source.provenance + [f"partition_area_{index}"],
    )


def render(pkt, params, ctx):
    index = int(params["area_index"])
    if pkt.meta.get("unavailable"):
        return [], {}, "needs_review", "; ".join(pkt.warnings)
    spectra = np.moveaxis(pkt.data, pkt.axes.index("E"), -1)
    region = spectra[pkt.meta["area_mask"]]
    counts = np.sum(np.isfinite(region), axis=0)
    mean = np.divide(np.nansum(region, axis=0), counts, out=np.full(region.shape[-1], np.nan), where=counts > 0)
    figs = []
    mask = pkt.meta["area_mask"]
    image = pkt.haadf if pkt.haadf is not None else mask.astype(float)
    if image.ndim > 2:
        image = np.nanmean(image, axis=tuple(range(image.ndim - 2)))
    if image.ndim == 2:
        spatial_axes = [ax for ax in pkt.axes if ax != "E"]
        x_axis, y_axis = spatial_axes[-1], spatial_axes[-2]
        figs.append(make_image_figure(image, slot_id="area_image",
                                      title=f"area {index} · HAADF" if pkt.haadf is not None else f"area {index} · mask",
                                      x_vals=pkt.axis_values(x_axis), y_vals=pkt.axis_values(y_axis),
                                      x_label=pkt.axis_label(x_axis), y_label=pkt.axis_label(y_axis)))
    figs.append(make_spectra_figure(pkt.axis_values("E"), {f"area {index}": mean}, slot_id="area_mean_eels",
                                    title=f"area {index} · EELS", e_label=pkt.axis_label("E")))
    return figs, {"有效区域像素": int(np.count_nonzero(mask))}, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(
    block_id="partition_area", title="area", category="partition",
    summary="独立区域输入。保留原维度、标尺和区内科学信号；区外设为 NaN，不与其他区域混合。",
    requires_all_axes=["E"], produces_desc="独立区域数据，可继续追加处理积木",
    params=[ParamSpec("area_index", "区域", kind="hidden", default=1)],
    compute_fn=compute, render_fn=render,
)
