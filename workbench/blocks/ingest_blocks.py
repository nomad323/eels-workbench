"""[Category: Ingest] Synchronized EELS / EELS Image + HAADF + JSON paired import block."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.npy_io import AxisCoord, load_npy_safe, parse_sidecar_calibrations
from ..packet import DataPacket
from ..plotting import RenderedFigure, make_image_figure, make_spectra_figure


def _parse_rows_spec(rows_str: str, max_len: int) -> np.ndarray | None:
    s = str(rows_str or "all").strip().lower()
    if s in ("all", "*", ""):
        return None
    if s == "first":
        return np.array([0], dtype=int)
    if ":" in s:
        parts = s.split(":")
        start = int(parts[0]) if parts[0] else 0
        stop = int(parts[1]) if len(parts) > 1 and parts[1] else max_len
        return np.arange(max(0, start), min(max_len, stop), dtype=int)
    idxs = [int(tok.strip()) for tok in s.split(",") if tok.strip().isdigit()]
    valid = [i for i in idxs if 0 <= i < max_len]
    return np.array(valid, dtype=int) if valid else None


def _compute_ingest( _: DataPacket | None, params: dict[str, Any], ctx: dict[str, Any]) -> DataPacket:
    paired_item = ctx.get("paired_item")
    if paired_item is None:
        raise ValueError("未指定待导入的数据集，请在顶部数据集选择器中选定一组数据")

    eels_arr = load_npy_safe(paired_item.eels_path)
    eels_meta = None
    if paired_item.eels_json and Path(paired_item.eels_json).is_file():
        eels_meta = json.loads(Path(paired_item.eels_json).read_text(encoding="utf-8"))

    axes, coords, extra = parse_sidecar_calibrations(eels_meta, eels_arr.ndim, paired_item.modality)

    haadf_arr = None
    if paired_item.haadf_path and Path(paired_item.haadf_path).is_file():
        haadf_arr = load_npy_safe(paired_item.haadf_path)

    # Optional explicit row selection along axis 0 (matching eels-process --rows rule)
    row_idx = _parse_rows_spec(params.get("rows", "all"), eels_arr.shape[0])
    if row_idx is not None and eels_arr.ndim >= 2:
        eels_arr = eels_arr[row_idx]
        if axes[0] in coords:
            coords[axes[0]] = AxisCoord(
                scale=coords[axes[0]].scale,
                offset=coords[axes[0]].offset + float(row_idx[0]) * coords[axes[0]].scale,
                unit=coords[axes[0]].unit,
            )
        if haadf_arr is not None and haadf_arr.ndim >= 1 and haadf_arr.shape[0] >= int(np.max(row_idx)) + 1:
            haadf_arr = haadf_arr[row_idx]

    # Manual calibration override if user typed non-zero override dispersion
    override_disp = float(params.get("override_dispersion", 0.0) or 0.0)
    if override_disp > 0 and "E" in coords:
        coords["E"].scale = override_disp
        if coords["E"].unit == "ch":
            coords["E"].unit = "eV"

    warnings = []
    if not extra.get("calibrated", False) and override_disp <= 0:
        warnings.append("未检测到同名 .json 物理标尺，当前以通道/像素 (ch/px) 模式运行")

    kind = "eels_4d" if "q" in axes else ("eels_cube" if eels_arr.ndim >= 3 else "spectrum_1d")
    return DataPacket(
        sample_id=f"{paired_item.acq_mode}_{paired_item.acq_id}",
        acq_mode=paired_item.acq_mode,
        modality=paired_item.modality,
        kind=kind,
        axes=axes,
        data=eels_arr,
        coords=coords,
        haadf=haadf_arr,
        meta=extra,
        provenance=["ingest_synchronized"],
        warnings=warnings,
    )


def _render_ingest(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    figs: list[RenderedFigure] = []
    cmap = str(params.get("haadf_cmap", "magma"))
    pct = float(params.get("percentile", 99.5))

    if pkt.haadf is not None and pkt.haadf.ndim >= 2:
        spatial = [ax for ax in pkt.axes if ax not in ("E", "q")]
        y_ax, x_ax = (spatial[-2:] if len(spatial) >= 2 else ("y", spatial[0] if spatial else "x"))
        image = pkt.haadf if pkt.haadf.ndim == 2 else np.nanmean(pkt.haadf, axis=tuple(range(pkt.haadf.ndim - 2)))
        yv = pkt.axis_values(y_ax) if y_ax in pkt.axes and image.shape[0] == pkt.data.shape[pkt.axes.index(y_ax)] else None
        xv = pkt.axis_values(x_ax) if x_ax in pkt.axes and image.shape[1] == pkt.data.shape[pkt.axes.index(x_ax)] else None
        figs.append(
            make_image_figure(
                image,
                slot_id="raw_haadf",
                title=f"同谱 HAADF ({pkt.sample_id})",
                x_vals=xv,
                y_vals=yv,
                x_label=pkt.axis_label(x_ax) if x_ax in pkt.coords else "X (px)",
                y_label=pkt.axis_label(y_ax) if y_ax in pkt.coords else "Y (px)",
                cmap=cmap,
                percentile=pct,
            )
        )

    if "q" in pkt.axes and "E" in pkt.axes:
        # 4D / EELS Image: render mean E-q dispersion preview!
        sum_axes = tuple(i for i, a in enumerate(pkt.axes) if a not in ("q", "E"))
        eq_map = np.nanmean(pkt.data, axis=sum_axes) if sum_axes else pkt.data
        figs.append(
            make_image_figure(
                eq_map,
                slot_id="raw_eq_preview",
                title=f"原始动量-能量谱像均值 ({pkt.sample_id})",
                x_vals=pkt.axis_values("E"),
                y_vals=pkt.axis_values("q"),
                x_label=pkt.axis_label("E"),
                y_label=pkt.axis_label("q"),
                cmap="viridis",
                norm_mode="asinh",
                percentile=pct,
            )
        )
    elif "E" in pkt.axes:
        e_vals = pkt.axis_values("E")
        sp_axes = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
        mean_spec = np.nanmean(pkt.data, axis=sp_axes) if sp_axes else pkt.data
        figs.append(
            make_spectra_figure(
                e_vals,
                {"原始全域平均 EELS": mean_spec},
                slot_id="raw_mean_eels",
                title=f"原始全域平均 EELS ({pkt.sample_id})",
                e_label=pkt.axis_label("E"),
            )
        )

    status = "needs_review" if pkt.warnings else "ok"
    reason = "; ".join(pkt.warnings)
    metrics = {
        "维度与形状": f"{pkt.axes} = {list(pkt.data.shape)}",
        "配对 HAADF": "已同步关联" if pkt.haadf is not None else "无",
        "能量标尺": f"Δ={pkt.coords['E'].scale:g} {pkt.coords['E'].unit}, 起点={pkt.coords['E'].offset:g}" if "E" in pkt.coords else "N/A",
    }
    return figs, metrics, status, reason


register_block(
    BlockDefinition(
        block_id="ingest_synchronized",
        title="同步采集配对导入",
        category="ingest",
        summary="按三类统一命名正则自动配对 EELS / EELS Image + 同号 HAADF + 同名 .json 标尺",
        produces_desc="输出命名语义轴数据包 [y,x,E] 或 [z,q,E]",
        is_root=True,
        params=[
            ParamSpec("dataset_key", "固定数据源", kind="hidden", default="",
                      description="空值随主数据集重放；额外起点固定引用已导入的数据键，不从配方读取任意文件路径。"),
            ParamSpec(
                name="rows",
                label="扫描行选择 (rows)",
                kind="text",
                tier="heavy",
                default="all",
                description="支持 all、first、0:20 或 0,2,4",
            ),
            ParamSpec(
                name="override_dispersion",
                label="手动覆盖能量色散 (0=用JSON)",
                kind="slider",
                tier="heavy",
                default=0.0,
                min_val=0.0,
                max_val=2.0,
                step=0.05,
            ),
            ParamSpec(
                name="haadf_cmap",
                label="HAADF 伪彩色卡",
                kind="select",
                tier="light",
                default="magma",
                options=[
                    {"value": "magma", "label": "Magma (暗场经典)"},
                    {"value": "gray", "label": "Gray (灰度)"},
                    {"value": "viridis", "label": "Viridis"},
                    {"value": "inferno", "label": "Inferno"},
                ],
            ),
            ParamSpec(
                name="percentile",
                label="显示对比度截断 (%)",
                kind="slider",
                tier="light",
                default=99.5,
                min_val=90.0,
                max_val=100.0,
                step=0.2,
            ),
        ],
        compute_fn=_compute_ingest,
        render_fn=_render_ingest,
    )
)
