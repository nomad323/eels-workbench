"""[Category: Ingest] Synchronized EELS / EELS Image + HAADF + JSON paired import block."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.large_arrays import empty_output, tiles
from ..kernels.npy_io import parse_sidecar_calibrations
from ..packet import DataPacket
from ..import_data import load_signal
from ..fit_windows import display_params
from ..spectrum_preview import local_curve, select_indices
from ..plotting import RenderedFigure, make_image_figure, make_spectra_figure


_ROWS_FORMS = "支持 all、*、留空、first、a:b（如 0:20，可省略一端）或逗号分隔的非负行号（如 0,2,4）"


def _parse_rows_spec(rows_str: str, max_len: int) -> np.ndarray | None:
    s = str(rows_str or "all").strip().lower()
    if s in ("all", "*", ""):
        return None
    if s == "first":
        return np.array([0], dtype=int)
    try:
        if ":" in s:
            parts = s.split(":")
            if len(parts) != 2:
                raise ValueError
            start = int(parts[0]) if parts[0] else 0
            stop = int(parts[1]) if parts[1] else max_len
            return np.arange(max(0, start), min(max_len, stop), dtype=int)
        tokens = [tok.strip() for tok in s.split(",") if tok.strip()]
        if not tokens or not all(tok.isdigit() for tok in tokens):
            raise ValueError
        idxs = [int(tok) for tok in tokens]
    except ValueError:
        raise ValueError(f"无法解析扫描行选择 rows={rows_str!r}；{_ROWS_FORMS}") from None
    # Out-of-range rows are dropped; if none remain the selection is empty, never "all rows".
    return np.array([i for i in idxs if 0 <= i < max_len], dtype=int)


def _select_rows(array, indices):
    if not len(indices):
        raise ValueError('所选行区间为空')
    if len(indices) == 1 or np.all(np.diff(indices) == 1):
        return array[indices[0]:indices[-1] + 1]  # preserve the read-only mapping
    out = empty_output((len(indices), *array.shape[1:]), array.dtype)
    for tile in tiles(out.shape):
        out[tile] = array[(indices[tile[0]], *tile[1:])]
    return out


def _reject_zero_scale(coords, role):
    for axis, coord in coords.items():
        if coord.scale == 0:
            raise ValueError(f"{role} 的 {axis} 轴标尺 scale 为 0，无法作为坐标轴；请检查 JSON 或文件内置标尺")


def _compute_ingest( _: DataPacket | None, params: dict[str, Any], ctx: dict[str, Any]) -> DataPacket:
    paired_item = ctx.get("paired_item")
    if paired_item is None:
        raise ValueError("未指定待导入的数据集，请在顶部数据集选择器中选定一组数据")

    notes = []
    eels_arr, eels_meta = load_signal(paired_item.eels_path, paired_item.modality, params.get("dm4_dataset", 0))
    if paired_item.eels_json and Path(paired_item.eels_json).is_file():
        if Path(paired_item.eels_path).suffix.lower() == ".npy":
            eels_meta = json.loads(Path(paired_item.eels_json).read_text(encoding="utf-8"))
        else:
            notes.append("DM4 使用内置标尺，未用同名 JSON 覆盖其坐标")

    axes, coords, extra = parse_sidecar_calibrations(eels_meta, eels_arr.ndim, paired_item.modality)
    if len(axes) != eels_arr.ndim or not eels_arr.size:
        raise ValueError("所选组合的数据维度不受支持或数组为空，请检查 EELS/HAADF 类型和文件")
    _reject_zero_scale(coords, "EELS")
    extra["source_format"] = Path(paired_item.eels_path).suffix.lower().lstrip(".")
    if eels_meta and eels_meta.get("dm4_axis_permutation") is not None:
        extra["dm4_axis_permutation"] = eels_meta["dm4_axis_permutation"]
        extra["calibration_source"] = eels_meta["calibration_source"]

    extra["haadf_source_format"] = (Path(paired_item.haadf_path).suffix.lower().lstrip(".")
                                    if paired_item.haadf_path else "")
    haadf_arr, hcoords, haxes = None, {}, []
    if paired_item.haadf_path and Path(paired_item.haadf_path).is_file():
        if paired_item.haadf_path == paired_item.eels_path:
            haadf_arr, hmeta = eels_arr, eels_meta
        else:
            haadf_arr, hmeta = load_signal(paired_item.haadf_path, "HAADF", params.get("haadf_dm4_dataset", 0))
        if paired_item.haadf_json and Path(paired_item.haadf_json).is_file():
            if Path(paired_item.haadf_path).suffix.lower() == ".npy":
                hmeta = json.loads(Path(paired_item.haadf_json).read_text(encoding="utf-8"))
            elif paired_item.haadf_path != paired_item.eels_path:
                notes.append("HAADF DM4 使用内置标尺，未用同名 JSON 覆盖其坐标")
        haxes, hcoords, _ = parse_sidecar_calibrations(hmeta, haadf_arr.ndim, "HAADF")
        if len(haxes) != haadf_arr.ndim:
            raise ValueError("HAADF 维度不受支持，请选择正确的图像数据集")
        _reject_zero_scale(hcoords, "HAADF")
        if any(c.unit in ("eV", "meV") for c in hcoords.values()):
            raise ValueError("所选 HAADF 文件含能量轴，请检查文件角色或 DM4 数据集索引")

    # Optional explicit row selection along axis 0 (matching eels-process --rows rule)
    row_idx = _parse_rows_spec(params.get("rows", "all"), eels_arr.shape[0])
    # Non-contiguous rows keep their true coordinates as interior gaps (AxisCoord.indices).
    if row_idx is not None and eels_arr.ndim >= 2:
        n_rows = eels_arr.shape[0]
        eels_arr = _select_rows(eels_arr, row_idx)
        if axes[0] in coords:
            coords[axes[0]] = coords[axes[0]].selected(n_rows, row_idx)
        if haadf_arr is not None and haadf_arr.ndim >= 1 and haadf_arr.shape[0] >= int(np.max(row_idx)) + 1:
            n_rows = haadf_arr.shape[0]
            haadf_arr = _select_rows(haadf_arr, row_idx)
            if haxes:
                hcoords[haxes[0]] = hcoords[haxes[0]].selected(n_rows, row_idx)

    # Manual calibration override if user typed non-zero override dispersion
    override_disp = float(params.get("override_dispersion", 0.0) or 0.0)
    if override_disp > 0 and "E" in coords:
        coords["E"].scale = override_disp
        if coords["E"].unit == "ch":
            coords["E"].unit = "eV"

    warnings = notes
    if not extra.get("calibrated", False) and override_disp <= 0:
        warnings.append("未检测到同名 .json 物理标尺，当前以通道/像素 (ch/px) 模式运行")
    elif "E" in coords and coords["E"].unit not in ("eV", "meV"):
        # Spatial calibration alone must not hide an uncalibrated energy axis.
        warnings.append(f"能量轴没有 eV/meV 标尺（当前单位 {coords['E'].unit}）；需要物理能量的积木将拒绝运行")

    if haadf_arr is not None:
        extra["haadf_native_coordinates"] = [hcoords[a].to_dict() for a in haxes]
        spatial = [a for a in axes if a not in ("E", "q")]
        if tuple(eels_arr.shape[axes.index(a)] for a in spatial) == haadf_arr.shape:
            extra["haadf_coordinates"] = {a: hcoords[haxes[i]].to_dict() for i, a in enumerate(spatial)}
            extra["source_spatial_coordinates"] = {a: coords[a].to_dict() for a in spatial}
            for a in spatial:
                hc, ec = extra["haadf_coordinates"][a], coords[a]
                if hc["unit"] not in ("px", "ch", "frame") and ec.unit not in ("px", "ch", "frame") and (
                    hc["unit"] != ec.unit or not np.isclose(hc["scale"], ec.scale) or not np.isclose(hc["offset"], ec.offset)):
                    warnings.append("HAADF/EELS 空间标尺不一致；当前仅按像素索引联动，需复核物理配准")
                    break
        elif "E" in axes:
            warnings.append("HAADF 与 EELS 命名网格不匹配，不能伪同步联动")

    kind = "image_2d" if paired_item.modality == "HAADF" else ("eels_4d" if "q" in axes else ("eels_cube" if eels_arr.ndim >= 3 else "spectrum_1d"))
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

    if pkt.haadf is not None and pkt.haadf.ndim >= 1:
        spatial = [ax for ax in pkt.axes if ax not in ("E", "q")]
        y_ax, x_ax = (spatial[-2:] if len(spatial) >= 2 else ("y", spatial[0] if spatial else "x"))
        image = pkt.haadf[tuple(n // 2 for n in pkt.haadf.shape[:-2])]
        if image.ndim == 1:
            image = image[None, :]
        yv = pkt.axis_values(y_ax) if y_ax in pkt.axes and image.shape[0] == pkt.data.shape[pkt.axes.index(y_ax)] else None
        xv = pkt.axis_values(x_ax) if x_ax in pkt.axes and image.shape[1] == pkt.data.shape[pkt.axes.index(x_ax)] else None
        x_label = pkt.axis_label(x_ax) if x_ax in pkt.coords else "X (px)"
        y_label = pkt.axis_label(y_ax) if y_ax in pkt.coords else "Y (px)"
        native = pkt.meta.get("haadf_native_coordinates", [])
        if native:
            xc = native[-1]; yc = native[-2] if len(native) >= 2 else dict(offset=0., scale=1., unit="px")
            # Gapped axes (non-contiguous rows) carry their true per-sample values.
            xv = np.asarray(xc["values"]) if "values" in xc else xc["offset"] + np.arange(image.shape[1]) * xc["scale"]
            yv = np.asarray(yc["values"]) if "values" in yc else yc["offset"] + np.arange(image.shape[0]) * yc["scale"]
            x_label, y_label = f"空间 X ({xc['unit']})", f"空间 Y ({yc['unit']})"
        figs.append(
            make_image_figure(
                image,
                slot_id="raw_haadf",
                title=f"{'HAADF' if pkt.modality == 'HAADF' else '同谱 HAADF'} ({pkt.sample_id})",
                x_vals=xv,
                y_vals=yv,
                x_label=x_label,
                y_label=y_label,
                cmap=cmap,
                percentile=pct,
                local_origin=True,
            )
        )

    indices = {a: i for a, i in select_indices(pkt, {}).items() if a != "q"}
    if "q" in pkt.axes and "E" in pkt.axes:
        selection = tuple(indices[a] if a in indices else slice(None) for a in pkt.axes)
        remaining = [a for a in pkt.axes if a not in indices]
        eq_map = np.moveaxis(pkt.data[selection], (remaining.index("q"), remaining.index("E")), (0, 1))
        figs.append(
            make_image_figure(
                eq_map,
                slot_id="raw_eq_preview",
                title=f"局部动量-能量谱像 ({pkt.sample_id} · {indices})",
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
        point_spec = local_curve(pkt, pkt.data, indices)
        figs.append(
            make_spectra_figure(
                e_vals,
                {"局部原始 EELS": point_spec},
                slot_id="raw_local_eels",
                title=f"局部原始 EELS ({pkt.sample_id} · {indices})",
                e_label=pkt.axis_label("E"),
            )
        )

    status = "needs_review" if pkt.warnings else "ok"
    reason = "; ".join(pkt.warnings)
    metrics = {
        "维度与形状": f"{pkt.axes} = {list(pkt.data.shape)}",
        "配对 HAADF": "HAADF" if pkt.modality == "HAADF" else "已同步关联" if pkt.haadf is not None else "无",
        "源存储": f"只读映射 ({pkt.data.dtype})" if isinstance(pkt.data, np.memmap) else str(pkt.data.dtype),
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
        params=display_params(fitting=False) + [
            ParamSpec("dm4_dataset", "主文件 DM4 数据集索引", kind="number", default=0, min_val=0, step=1, advanced=True),
            ParamSpec("haadf_dm4_dataset", "配对 HAADF DM4 数据集索引", kind="number", default=0, min_val=0, step=1, advanced=True),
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
