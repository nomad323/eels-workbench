"""[Category: Spectral] Power-Law background, Pearson VII elastic envelope, and Fourier-Log / KK transforms."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.fitting_kk import (
    FiniteCellKK,
    WindowIntegral,
    fit_pearson_background_1d,
    fit_powerlaw_background,
    fourier_log_deconv,
)
from ..packet import DataPacket
from ..plotting import make_image_figure, make_spectra_figure


def _compute_powerlaw(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    e_vals = pkt.axis_values("E")
    span = float(e_vals[-1] - e_vals[0])

    # Automatically honor upstream AI Intuition Advisor hint if use_advisor_hint=True!
    use_hint = bool(params.get("use_advisor_hint", True))
    if use_hint and "bg_window" in pkt.advisor_hints:
        lo_e, hi_e = pkt.advisor_hints["bg_window"]
    else:
        w_lo_pct = float(params.get("win_lo_pct", 32.0)) / 100.0
        w_hi_pct = float(params.get("win_hi_pct", 46.0)) / 100.0
        lo_e = float(e_vals[0] + w_lo_pct * span)
        hi_e = float(e_vals[0] + max(w_lo_pct + 0.04, w_hi_pct) * span)

    bg, net, fit_info = fit_powerlaw_background(e_vals, pkt.data, (lo_e, hi_e))

    # Also subtract background on named 1D series if present
    net_series = {}
    for name, curve in pkt.series.items():
        _, s_net, _ = fit_powerlaw_background(e_vals, curve, (lo_e, hi_e))
        net_series[f"{name} (净信号)"] = s_net

    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    raw_mean = np.nanmean(pkt.data, axis=sp) if sp else pkt.data
    bg_mean = np.nanmean(bg, axis=sp) if sp else bg
    net_mean = np.nanmean(net, axis=sp) if sp else net

    meta = dict(pkt.meta)
    meta.update(
        pl_window=(lo_e, hi_e),
        pl_raw_mean=raw_mean,
        pl_bg_mean=bg_mean,
        pl_net_mean=net_mean,
        pl_info=fit_info,
    )
    warnings = list(pkt.warnings)
    if fit_info["negative_post_edge_fraction"] > 0.08:
        warnings.append(f"扣背景后边后负值像素占比偏高 ({100*fit_info['negative_post_edge_fraction']:.1f}%)，建议微调前置背景窗")

    return pkt.copy_with(
        data=net,
        background=bg,
        series=net_series,
        meta=meta,
        warnings=warnings,
        provenance=pkt.provenance + ["powerlaw_bg_sub"],
    )


def _render_powerlaw(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    e_vals = pkt.axis_values("E")
    lo_e, hi_e = pkt.meta.get("pl_window", (float(e_vals[0]), float(e_vals[-1]) * 0.3))
    raw_m = pkt.meta.get("pl_raw_mean", pkt.data)
    bg_m = pkt.meta.get("pl_bg_mean", np.zeros_like(e_vals))
    net_m = pkt.meta.get("pl_net_mean", pkt.data)
    info = pkt.meta.get("pl_info", {})
    unit = pkt.coords["E"].unit if "E" in pkt.coords else "ch"

    figs = [
        make_spectra_figure(
            e_vals,
            {"原始谱": raw_m, "Power-Law 背景拟合": bg_m, "扣除后净边谱 (Net)": net_m},
            slot_id="powerlaw_fit_diagnostic",
            title=f"幂律背景拟合与净谱提取 [{lo_e:.1f}~{hi_e:.1f} {unit}]",
            e_label=pkt.axis_label("E"),
            shaded_windows=[(lo_e, hi_e, "#F59E0B")],
        )
    ]

    if pkt.series:
        figs.append(
            make_spectra_figure(
                e_vals,
                pkt.series,
                slot_id="powerlaw_net_series",
                title=f"各分区扣背景净谱对比 ({pkt.sample_id})",
                e_label=pkt.axis_label("E"),
                e_range=(lo_e, float(e_vals[-1])),
            )
        )
    elif len(pkt.spatial_axes) >= 2:
        sig_width = float(params.get("signal_win_pct", 18.0)) / 100.0 * float(e_vals[-1] - e_vals[0])
        sig_hi = min(float(e_vals[-1]), hi_e + max(sig_width, float(np.median(np.diff(e_vals))) * 3))
        net_map = WindowIntegral.prepare(e_vals, (hi_e, sig_hi)).apply(pkt.data)
        if net_map.ndim > 2:
            net_map = np.nanmean(net_map, axis=0)
        figs.append(
            make_image_figure(
                net_map,
                slot_id="powerlaw_net_element_map",
                title=f"净信号积分元素分布图 [{hi_e:.1f}~{sig_hi:.1f} {unit}]",
                cmap=str(params.get("map_cmap", "inferno")),
                x_label=pkt.axis_label(pkt.spatial_axes[-1]),
                y_label=pkt.axis_label(pkt.spatial_axes[-2]),
            )
        )

    neg_f = info.get("negative_post_edge_fraction", 0.0)
    status = "needs_review" if neg_f > 0.08 else "ok"
    reason = f"边后负值率 {100*neg_f:.1f}% > 8%" if status == "needs_review" else ""
    metrics = {
        "拟合窗口": f"[{lo_e:.2f}, {hi_e:.2f}] {unit}",
        "幂律指数 r 中位数": round(float(info.get("median_exponent_r", 0.0)), 3),
        "边后负残差比例": f"{100.0 * neg_f:.2f}%",
    }
    return figs, metrics, status, reason


register_block(
    BlockDefinition(
        block_id="powerlaw_background",
        title="幂律 Power-Law 扣背景与成图",
        category="spectral",
        summary="拟合 A·E^(-r) 前置背景并提取净电离边谱及元素衬度图；若上游接有 AI 直觉参谋块，可自动采纳推荐窗口",
        produces_desc="输出净残差谱/立方体 + 拟合诊断图 + 净信号元素分布图",
        requires_all_axes=["E"],
        params=[
            ParamSpec("use_advisor_hint", "优先采纳上游 AI 参谋推荐窗口", kind="checkbox", tier="heavy", default=True),
            ParamSpec("win_lo_pct", "手动背景窗起点 (%)", kind="slider", tier="heavy", default=32.0, min_val=2.0, max_val=85.0, step=1.0),
            ParamSpec("win_hi_pct", "手动背景窗终点 (%)", kind="slider", tier="heavy", default=46.0, min_val=6.0, max_val=92.0, step=1.0),
            ParamSpec("signal_win_pct", "边后积分成图宽度 (% 实时)", kind="slider", tier="light", default=18.0, min_val=3.0, max_val=50.0, step=1.0),
            ParamSpec(
                name="map_cmap",
                label="元素分布色卡 (实时)",
                kind="select",
                tier="light",
                default="inferno",
                options=[
                    {"value": "inferno", "label": "Inferno"},
                    {"value": "viridis", "label": "Viridis"},
                    {"value": "magma", "label": "Magma"},
                ],
            ),
        ],
        compute_fn=_compute_powerlaw,
        render_fn=_render_powerlaw,
    )
)


# --- Block 2: Pearson VII Elastic Envelope Subtraction (from eels_core/models.py + robust.py) ---

def _compute_pearson_bg(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    e_vals = pkt.axis_values("E")
    span = float(e_vals[-1] - e_vals[0])
    w1_lo = float(e_vals[0] + float(params.get("left_win_lo_pct", 5.0)) / 100.0 * span)
    w1_hi = float(e_vals[0] + float(params.get("left_win_hi_pct", 22.0)) / 100.0 * span)
    w2_lo = float(e_vals[0] + float(params.get("right_win_lo_pct", 68.0)) / 100.0 * span)
    w2_hi = float(e_vals[0] + float(params.get("right_win_hi_pct", 92.0)) / 100.0 * span)
    asymmetric = bool(params.get("asymmetric", True))
    neg_penalty = float(params.get("neg_penalty", 4.0))

    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    y_pool = np.nanmean(pkt.data, axis=sp) if sp else pkt.data
    bg_1d, res_1d, info = fit_pearson_background_1d(
        e_vals,
        y_pool,
        [(w1_lo, max(w1_lo + 1e-6, w1_hi)), (w2_lo, max(w2_lo + 1e-6, w2_hi))],
        asymmetric=asymmetric,
        neg_penalty=neg_penalty,
    )

    # Scale fitted unit elastic profile per pixel/row for cubes
    if pkt.data.ndim > 1:
        fit_mask = ((e_vals >= w1_lo) & (e_vals <= w1_hi)) | ((e_vals >= w2_lo) & (e_vals <= w2_hi))
        denom = max(float(np.nansum(bg_1d[fit_mask] ** 2)), 1e-12)
        scale_map = np.nansum(np.where(np.isfinite(pkt.data[..., fit_mask]), pkt.data[..., fit_mask], 0.0) * bg_1d[fit_mask], axis=-1) / denom
        bg_full = scale_map[..., None] * bg_1d
        res_full = pkt.data - bg_full
    else:
        bg_full, res_full = bg_1d, res_1d

    meta = dict(pkt.meta)
    meta.update(
        pearson_windows=[(w1_lo, w1_hi), (w2_lo, w2_hi)],
        pearson_raw_1d=y_pool,
        pearson_bg_1d=bg_1d,
        pearson_res_1d=res_1d,
        pearson_info=info,
    )
    return pkt.copy_with(
        data=res_full,
        background=bg_full,
        meta=meta,
        provenance=pkt.provenance + ["pearson_vii_envelope"],
    )


def _render_pearson_bg(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    e_vals = pkt.axis_values("E")
    raw_1d = pkt.meta.get("pearson_raw_1d", pkt.data)
    bg_1d = pkt.meta.get("pearson_bg_1d", np.zeros_like(e_vals))
    res_1d = pkt.meta.get("pearson_res_1d", pkt.data)
    wins = pkt.meta.get("pearson_windows", [])
    info = pkt.meta.get("pearson_info", {})
    weight_mode = str(params.get("weight_mode", "none"))
    norm_mode = str(params.get("norm_mode", "asinh"))

    figs = [
        make_spectra_figure(
            e_vals,
            {"原始谱": raw_1d, "Pearson VII 弹性包络": bg_1d},
            slot_id="pearson_envelope_fit",
            title=f"Pearson VII 弹性尾包络拟合 ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            shaded_windows=[(w[0], w[1], "#3B82F6") for w in wins],
            log_y=False,
        ),
        make_spectra_figure(
            e_vals,
            {"有符号科学残差 (Residual)": res_1d},
            slot_id="pearson_signed_residual_1d",
            title=f"扣除弹性尾后净残差谱 ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            weight_mode=weight_mode,
        ),
    ]

    if pkt.data.ndim >= 2:
        # E-q or x-E 2D residual map with RdBu_r + asinh (directly inspired by eels toolbox!)
        map_2d = pkt.data if pkt.data.ndim == 2 else np.nanmean(pkt.data, axis=0)
        other_ax = pkt.axes[-2]
        figs.append(
            make_image_figure(
                map_2d,
                slot_id="pearson_residual_2d_map",
                title=f"二维有符号残差谱像 ({other_ax}–E, RdBu_r)",
                x_vals=e_vals,
                y_vals=pkt.axis_values(other_ax),
                x_label=pkt.axis_label("E"),
                y_label=pkt.axis_label(other_ax),
                cmap="RdBu_r",
                norm_mode=norm_mode,
            )
        )

    metrics = {
        "求解器收敛": "是" if info.get("converged") else info.get("stop_reason", ""),
        "拟合半高宽": f"{info.get('fwhm_left', 0.0):.3g}",
        "Pearson 指数 m": round(float(info.get("shape_m", 2.0)), 3),
    }
    return figs, metrics, "ok", ""


register_block(
    BlockDefinition(
        block_id="pearson_background",
        title="Pearson VII 弹性峰包络扣除",
        category="spectral",
        summary="复用解析雅可比与有界阻尼软 L1 求解器拟合对称/非对称零损失峰长尾，支持 E²/Bose 权重与 asinh 双极残差图",
        produces_desc="保留有符号残差谱/谱像，显示加权与科学数据严格分离",
        requires_all_axes=["E"],
        params=[
            ParamSpec("asymmetric", "启用左右非对称展宽 (Asymmetric)", kind="checkbox", tier="heavy", default=True),
            ParamSpec("neg_penalty", "过拟合穿模惩罚权重", kind="slider", tier="heavy", default=4.0, min_val=1.0, max_val=10.0, step=0.5),
            ParamSpec("left_win_lo_pct", "左侧拟合窗起点 (%)", kind="slider", tier="heavy", default=6.0, min_val=0.0, max_val=40.0, step=1.0),
            ParamSpec("left_win_hi_pct", "左侧拟合窗终点 (%)", kind="slider", tier="heavy", default=22.0, min_val=5.0, max_val=50.0, step=1.0),
            ParamSpec("right_win_lo_pct", "右侧拟合窗起点 (%)", kind="slider", tier="heavy", default=70.0, min_val=40.0, max_val=95.0, step=1.0),
            ParamSpec("right_win_hi_pct", "右侧拟合窗终点 (%)", kind="slider", tier="heavy", default=92.0, min_val=50.0, max_val=100.0, step=1.0),
            ParamSpec(
                name="weight_mode",
                label="残差显示权重 (实时)",
                kind="select",
                tier="light",
                default="none",
                options=[
                    {"value": "none", "label": "None"},
                    {"value": "e2", "label": "E² 声子/损失增强"},
                    {"value": "bose", "label": "Bose (293 K)"},
                ],
            ),
            ParamSpec(
                name="norm_mode",
                label="二维残差色阶 (实时)",
                kind="select",
                tier="light",
                default="asinh",
                options=[
                    {"value": "asinh", "label": "Asinh (推荐)"},
                    {"value": "linear", "label": "Linear"},
                    {"value": "symlog", "label": "SymLog"},
                ],
            ),
        ],
        compute_fn=_compute_pearson_bg,
        render_fn=_render_pearson_bg,
    )
)


# --- Block 3: Fourier-Log Deconvolution & Finite-Band KK ---

def _compute_kk_deconv(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    mode = str(params.get("transform_mode", "fourier_log"))
    damping = float(params.get("damping_ratio", 0.015))
    e_vals = pkt.axis_values("E")

    if mode == "fourier_log":
        span = float(e_vals[-1] - e_vals[0])
        hw = max(0.04 * span, float(np.median(np.diff(e_vals))) * 3.0)
        c0 = 0.0 if (e_vals[0] <= 0 <= e_vals[-1]) else float(e_vals[int(np.nanargmax(np.nanmean(pkt.data.reshape(-1, len(e_vals)), axis=0)))])
        ssd, info = fourier_log_deconv(pkt.data, e_vals - c0, zlp_window=(-hw, hw), damping_ratio=damping)
        meta = dict(pkt.meta, kk_mode="fourier_log", kk_info=info)
        return pkt.copy_with(data=ssd, meta=meta, provenance=pkt.provenance + ["fourier_log_ssd"])

    # FiniteCellKK Cauchy PV transform on positive energy axis
    de = float(np.median(np.diff(e_vals)))
    pos_mask = (e_vals - de / 2.0) > 0
    if np.count_nonzero(pos_mask) < 6:
        e_pos = np.arange(1, len(e_vals) + 1, dtype=np.float64) * max(de, 0.1)
        left, right = e_pos - 0.45 * max(de, 0.1), e_pos + 0.45 * max(de, 0.1)
        pv, moment = FiniteCellKK.prepare(left, right).apply(np.where(np.isfinite(pkt.data), pkt.data, 0.0))
        out = pv
    else:
        sub_e = e_vals[pos_mask]
        left, right = sub_e - 0.49 * de, sub_e + 0.49 * de
        pv, moment = FiniteCellKK.prepare(left, right).apply(np.where(np.isfinite(pkt.data[..., pos_mask]), pkt.data[..., pos_mask], 0.0))
        out = np.full_like(pkt.data, np.nan)
        out[..., pos_mask] = pv

    meta = dict(pkt.meta, kk_mode="finite_cell_kk", kk_info={"median_static_moment": round(float(np.nanmedian(moment)), 4)})
    return pkt.copy_with(data=out, meta=meta, provenance=pkt.provenance + ["finite_cell_kk"])


def _render_kk_deconv(pkt: DataPacket, _params: dict[str, Any], _ctx: dict[str, Any]):
    e_vals = pkt.axis_values("E")
    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    curve = np.nanmean(pkt.data, axis=sp) if sp else pkt.data
    mode = pkt.meta.get("kk_mode", "fourier_log")
    label = "单散射分布 SSD (Fourier-Log)" if mode == "fourier_log" else "有限带 KK 主值积分 Re-proxy"
    fig = make_spectra_figure(
        e_vals,
        {label: curve},
        slot_id="kk_or_ssd_spectrum",
        title=f"{label} ({pkt.sample_id})",
        e_label=pkt.axis_label("E"),
    )
    return [fig], dict(pkt.meta.get("kk_info", {})), "ok", ""


register_block(
    BlockDefinition(
        block_id="fourier_kk_transform",
        title="Fourier-Log 去卷积 / 有限带 KK",
        category="spectral",
        summary="提供正则化 Fourier-Log 单散射去卷积 (含相对厚度 t/λ 估计) 与有限带分段常数 Kramers-Kronig 主值算子",
        produces_desc="输出单散射分布或 KK 实部代理曲线",
        requires_all_axes=["E"],
        params=[
            ParamSpec(
                name="transform_mode",
                label="物理算子选择",
                kind="select",
                tier="heavy",
                default="fourier_log",
                options=[
                    {"value": "fourier_log", "label": "正则化 Fourier-Log 单散射去卷积"},
                    {"value": "finite_cell_kk", "label": "有限带 Cauchy PV Kramers-Kronig 算子"},
                ],
            ),
            ParamSpec("damping_ratio", "频域阻尼比 (Fourier-Log)", kind="slider", tier="heavy", default=0.015, min_val=0.001, max_val=0.1, step=0.005),
        ],
        compute_fn=_compute_kk_deconv,
        render_fn=_render_kk_deconv,
    )
)
