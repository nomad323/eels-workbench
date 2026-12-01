"""[Category: Integrate] Multi-axis EELS integration and real-time fractional energy-window mapping."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.fitting_kk import WindowIntegral, strict_axis_sum
from ..packet import DataPacket
from ..plotting import make_image_figure, make_spectra_figure


def _compute_spatial_integrate(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    target = str(params.get("axes_mode", "all_spatial"))
    agg_mode = str(params.get("agg_mode", "mean_valid"))
    q_lo_pct = float(params.get("subrange_lo_pct", 0.0)) / 100.0
    q_hi_pct = float(params.get("subrange_hi_pct", 100.0)) / 100.0

    work_data = pkt.data
    # Optional sub-range crop along first non-E axis (or q axis for 4D-EELS!)
    non_e_indices = [i for i, ax in enumerate(pkt.axes) if ax != "E"]
    if non_e_indices and (q_lo_pct > 0.0 or q_hi_pct < 1.0):
        target_ax_idx = pkt.axes.index("q") if "q" in pkt.axes else non_e_indices[-1]
        n_len = work_data.shape[target_ax_idx]
        i0 = max(0, int(round(q_lo_pct * n_len)))
        i1 = min(n_len, max(i0 + 1, int(round(q_hi_pct * n_len))))
        slicer = [slice(None)] * work_data.ndim
        slicer[target_ax_idx] = slice(i0, i1)
        work_data = work_data[tuple(slicer)]

    if target == "all_spatial":
        sum_axes = tuple(non_e_indices)
    elif target == "dim0_only" and len(non_e_indices) >= 1:
        sum_axes = (non_e_indices[0],)
    elif target == "dim1_only" and len(non_e_indices) >= 2:
        sum_axes = (non_e_indices[1],)
    else:
        sum_axes = tuple(non_e_indices)

    reduced = strict_axis_sum(work_data, sum_axes, mode=agg_mode)
    remaining_axes = [ax for i, ax in enumerate(pkt.axes) if i not in sum_axes]
    new_coords = {ax: pkt.coords[ax] for ax in remaining_axes if ax in pkt.coords}
    new_kind = "spectrum_1d" if remaining_axes == ["E"] else "eels_cube"

    new_series = {}
    if remaining_axes == ["E"]:
        new_series[f"全域积分谱 ({pkt.sample_id})"] = reduced

    return pkt.copy_with(
        kind=new_kind,
        axes=remaining_axes,
        data=reduced,
        coords=new_coords,
        series=new_series,
        provenance=pkt.provenance + [f"integrate_{target}"],
    )


def _render_spatial_integrate(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    weight_mode = str(params.get("weight_mode", "none"))
    log_y = bool(params.get("log_y", False))
    e_lo_pct = float(params.get("view_e_lo_pct", 0.0)) / 100.0
    e_hi_pct = float(params.get("view_e_hi_pct", 100.0)) / 100.0

    e_vals = pkt.axis_values("E")
    e_min = float(e_vals[0] + e_lo_pct * (e_vals[-1] - e_vals[0]))
    e_max = float(e_vals[0] + max(e_lo_pct + 0.02, e_hi_pct) * (e_vals[-1] - e_vals[0]))

    if pkt.axes == ["E"]:
        fig = make_spectra_figure(
            e_vals,
            pkt.series or {"积分 EELS 谱": pkt.data},
            slot_id="integrated_eels_1d",
            title=f"EELS 积分谱 ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            e_range=(e_min, e_max),
            weight_mode=weight_mode,
            log_y=log_y,
        )
    else:
        other_ax = pkt.axes[0]
        fig = make_image_figure(
            pkt.data,
            slot_id="integrated_2d_profile",
            title=f"单维投影谱像 ({other_ax}–E, {pkt.sample_id})",
            x_vals=e_vals,
            y_vals=pkt.axis_values(other_ax),
            x_label=pkt.axis_label("E"),
            y_label=pkt.axis_label(other_ax),
            cmap="viridis",
            norm_mode="asinh",
        )

    snr_est = 0.0
    fin = pkt.data[np.isfinite(pkt.data)]
    if fin.size > 8:
        noise = float(np.median(np.abs(np.diff(fin))) * 1.4826)
        snr_est = float(np.percentile( np.abs(fin), 95 ) / max(noise, 1e-9))

    metrics = {
        "输出维度": str(pkt.axes),
        "通道总数": int(len(e_vals)),
        "估计峰值信噪比": round(snr_est, 1),
    }
    return [fig], metrics, "ok", ""


register_block(
    BlockDefinition(
        block_id="eels_spatial_integrate",
        title="EELS 积分 (指定维度)",
        category="integrate",
        summary="沿选定空间/动量轴 (如维度 1,2 全积分，或仅单轴线扫/选定 q 区间) 求平均谱或总和谱",
        produces_desc="降维至 [E] 整体谱或 [x,E] / [z,E] 剖面谱像",
        requires_all_axes=["E"],
        requires_min_spatial_dims=1,
        params=[
            ParamSpec(
                name="axes_mode",
                label="积分消除维度",
                kind="select",
                tier="heavy",
                default="all_spatial",
                options=[
                    {"value": "all_spatial", "label": "全部非能量维 (如维度 1,2 -> 整体 1D EELS)"},
                    {"value": "dim0_only", "label": "仅消除第 1 维 (保留横向/q 轴剖面)"},
                    {"value": "dim1_only", "label": "仅消除第 2 维 (保留纵向/z 轴剖面)"},
                ],
            ),
            ParamSpec(
                name="agg_mode",
                label="有效像素聚合口径",
                kind="select",
                tier="heavy",
                default="mean_valid",
                options=[
                    {"value": "mean_valid", "label": "有效支持像素均值 (Mean)"},
                    {"value": "sum_valid", "label": "有效支持像素总计数 (Sum)"},
                ],
            ),
            ParamSpec("subrange_lo_pct", "子区间裁切起点 (%)", kind="slider", tier="heavy", default=0.0, min_val=0.0, max_val=90.0, step=1.0),
            ParamSpec("subrange_hi_pct", "子区间裁切终点 (%)", kind="slider", tier="heavy", default=100.0, min_val=10.0, max_val=100.0, step=1.0),
            ParamSpec("view_e_lo_pct", "显示能区左端 (% 实时)", kind="slider", tier="light", default=0.0, min_val=0.0, max_val=95.0, step=1.0),
            ParamSpec("view_e_hi_pct", "显示能区右端 (% 实时)", kind="slider", tier="light", default=100.0, min_val=5.0, max_val=100.0, step=1.0),
            ParamSpec(
                name="weight_mode",
                label="显示能量权重 (实时)",
                kind="select",
                tier="light",
                default="none",
                options=[
                    {"value": "none", "label": "None (原始强度)"},
                    {"value": "e2", "label": "E² 增强高能特征"},
                    {"value": "bose", "label": "Bose 因子对照 (293K)"},
                ],
            ),
            ParamSpec("log_y", "对数纵坐标 (Log Y 实时)", kind="checkbox", tier="light", default=False),
        ],
        compute_fn=_compute_spatial_integrate,
        render_fn=_render_spatial_integrate,
    )
)


# --- Block 2: Fractional Energy Window Integral Map (Instant Light Slider!) ---

def _compute_window_map(pkt: DataPacket, _params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    # Keep the full 3D cube cached in this node so dragging the energy window slider is 100% instant!
    return pkt.copy_with(provenance=pkt.provenance + ["energy_window_mapper"])


def _render_window_map(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    e_vals = pkt.axis_values("E")
    c_pct = float(params.get("center_pct", 60.0)) / 100.0
    w_pct = float(params.get("width_pct", 12.0)) / 100.0
    cmap = str(params.get("cmap", "viridis"))
    norm_mode = str(params.get("norm_mode", "linear"))

    span = float(e_vals[-1] - e_vals[0])
    center_e = float(e_vals[0] + c_pct * span)
    half_w = max(float(np.median(np.diff(e_vals))), 0.5 * w_pct * span)
    lo_e = max(float(e_vals[0]), center_e - half_w)
    hi_e = min(float(e_vals[-1]), center_e + half_w)

    integrator = WindowIntegral.prepare(e_vals, (lo_e, hi_e))
    mapped_2d = integrator.apply(pkt.data)
    if mapped_2d.ndim > 2:
        mapped_2d = np.nanmean(mapped_2d, axis=0)

    sp_axes = [ax for ax in pkt.axes if ax != "E"]
    y_ax = sp_axes[-2] if len(sp_axes) >= 2 else sp_axes[0]
    x_ax = sp_axes[-1]
    unit = pkt.coords["E"].unit if "E" in pkt.coords else "ch"

    fig_map = make_image_figure(
        mapped_2d if mapped_2d.ndim == 2 else mapped_2d[None, :],
        slot_id="energy_window_map",
        title=f"能窗积分衬度图 [{lo_e:.1f} ~ {hi_e:.1f} {unit}]",
        x_vals=pkt.axis_values(x_ax) if mapped_2d.ndim == 2 else None,
        y_vals=pkt.axis_values(y_ax) if mapped_2d.ndim == 2 else None,
        x_label=pkt.axis_label(x_ax),
        y_label=pkt.axis_label(y_ax) if mapped_2d.ndim == 2 else "Row",
        cmap=cmap,
        norm_mode=norm_mode,
    )
    mean_spec = np.nanmean(pkt.data, axis=tuple(range(pkt.data.ndim - 1)))
    fig_win = make_spectra_figure(
        e_vals,
        {"全域平均谱": mean_spec},
        slot_id="window_position_guide",
        title=f"积分窗口位置指示 [{lo_e:.1f} ~ {hi_e:.1f} {unit}]",
        e_label=pkt.axis_label("E"),
        shaded_windows=[(lo_e, hi_e, "#10B981")],
    )
    metrics = {
        "积分区间": f"[{lo_e:.2f}, {hi_e:.2f}] {unit}",
        "有效通道权重和": round(float(np.sum(integrator.weights)), 2),
    }
    return [fig_map, fig_win], metrics, "ok", ""


register_block(
    BlockDefinition(
        block_id="energy_window_map",
        title="能量窗积分衬度图",
        category="integrate",
        summary="精确部分通道覆盖积分 (WindowIntegral)，拖动滑块毫秒级实时查看任意能量窗的空间/动量分布",
        produces_desc="实时输出二维能量窗衬度图 + 选窗位置指示谱",
        requires_all_axes=["E"],
        requires_min_spatial_dims=1,
        params=[
            ParamSpec("center_pct", "能量窗中心位置 (% 实时)", kind="slider", tier="light", default=62.0, min_val=2.0, max_val=98.0, step=0.5),
            ParamSpec("width_pct", "能量窗宽度 (% 实时)", kind="slider", tier="light", default=12.0, min_val=1.0, max_val=50.0, step=0.5),
            ParamSpec(
                name="cmap",
                label="衬度图色卡 (实时)",
                kind="select",
                tier="light",
                default="viridis",
                options=[
                    {"value": "viridis", "label": "Viridis"},
                    {"value": "inferno", "label": "Inferno"},
                    {"value": "RdBu_r", "label": "RdBu_r (双极残差)"},
                    {"value": "magma", "label": "Magma"},
                ],
            ),
            ParamSpec(
                name="norm_mode",
                label="强度映射 (实时)",
                kind="select",
                tier="light",
                default="linear",
                options=[
                    {"value": "linear", "label": "Linear (线性)"},
                    {"value": "asinh", "label": "Asinh (弱特征增强)"},
                    {"value": "symlog", "label": "SymLog"},
                ],
            ),
        ],
        compute_fn=_compute_window_map,
        render_fn=_render_window_map,
    )
)
