"""[Category: Spectral] Power-Law background, Pearson VII elastic envelope, and Fourier-Log / KK transforms."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..background_scope import RANGES
from ..block_spec import BlockDefinition, ParamSpec
from ..kernels.fitting_kk import (
    FiniteCellKK,
    fit_pearson_background_1d,
    fit_powerlaw_background,
    fourier_log_deconv,
)
from ..kernels.large_arrays import empty_output, has_finite, reduce_array
from ..kernels.spectral import _spectrum_tiles
from ..packet import DataPacket
from ..fit_windows import display_params, energy_mev, parse_windows, pooled_spectrum, window_params
from ..fit_display import display_range
from ..plotting import make_image_figure, make_spectra_figure


def powerlaw_absolute_windows(e_mev, params, primary):
    if primary is not None or params.get("window_mode") == "manual":
        return primary
    # Split the declared legacy starting support, not a new experimental window.
    ends = [float(e_mev[0] + float(params.get(key, default)) / 100. * (e_mev[-1] - e_mev[0]))
            for key, default in (("win_lo_pct", 32.), ("win_hi_pct", 46.))]
    a, b = sorted(ends)
    midpoint = (a + b) / 2
    return [[a, midpoint], [midpoint, b]]


def _compute_powerlaw(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    if pkt.meta.get("source_role") == "alignment_reference":
        raise ValueError("零峰绑定仅用于能量对齐，不参与背景拟合")
    e_vals = pkt.axis_values("E")
    span = float(e_vals[-1] - e_vals[0])

    # Automatically honor upstream AI Intuition Advisor hint if use_advisor_hint=True!
    use_hint = bool(params.get("use_advisor_hint", True))
    primary = parse_windows(params.get("primary_windows"))
    absolute = params.get("window_mode", "legacy") != "legacy" or primary is not None
    if absolute:
        e_mev, factor = energy_mev(pkt)
        primary = powerlaw_absolute_windows(e_mev, params, primary)
        if primary is None:
            reason = "请添加至少一个绝对能量拟合区间"
            editor = dict(x=e_mev, y=pooled_spectrum(pkt), mode="manual", primary=[], energy_unit="meV")
            return pkt.copy_with(background=None, series={}, meta={**pkt.meta, "unavailable": True, "window_editor": editor},
                                 warnings=pkt.warnings + [reason])
        windows = [(a / factor, b / factor) for a, b in primary]
        lo_e, hi_e = min(a for a, _ in windows), max(b for _, b in windows)
    elif use_hint and "bg_window" in pkt.advisor_hints:
        lo_e, hi_e = pkt.advisor_hints["bg_window"]
    else:
        w_lo_pct = float(params.get("win_lo_pct", 32.0)) / 100.0
        w_hi_pct = float(params.get("win_hi_pct", 46.0)) / 100.0
        lo_e = float(e_vals[0] + w_lo_pct * span)
        hi_e = float(e_vals[0] + max(w_lo_pct + 0.04, w_hi_pct) * span)

    kwargs = {"bg_windows": windows} if absolute else {}
    moved = np.moveaxis(pkt.data, pkt.axes.index("E"), -1)
    bg, net, fit_info = fit_powerlaw_background(e_vals, moved, (lo_e, hi_e), **kwargs)
    bg, net = (np.moveaxis(a, -1, pkt.axes.index("E")) for a in (bg, net))

    # Also subtract background on named 1D series if present
    net_series = {}
    for name, curve in pkt.series.items():
        _, s_net, _ = fit_powerlaw_background(e_vals, curve, (lo_e, hi_e), **kwargs)
        net_series[f"{name} (净信号)"] = s_net

    raw_mean = pooled_spectrum(pkt)
    bg_mean = pooled_spectrum(pkt.copy_with(data=bg))
    net_mean = pooled_spectrum(pkt.copy_with(data=net))

    meta = dict(pkt.meta)
    meta.update(
        pl_window=(lo_e, hi_e),
        pl_raw_mean=raw_mean,
        pl_bg_mean=bg_mean,
        pl_net_mean=net_mean,
        pl_info=fit_info,
    )
    factor = 1000. if pkt.coords.get("E") and pkt.coords["E"].unit == "eV" else 1.
    coord = pkt.coords.get("E")
    meta["window_editor"] = dict(x=e_vals * factor, y=raw_mean, mode="manual",
                                 primary=primary if absolute else [[lo_e * factor, hi_e * factor]],
                                 energy_unit="meV" if coord and coord.unit in ("eV", "meV") else "ch")
    warnings = list(pkt.warnings)
    meta["unavailable"] = not has_finite(net)
    if meta["unavailable"]:
        warnings.append("所选窗口无足够局部有效支持；拟合/残差保留 NaN，请调整绝对能量区间")
    if absolute:
        fitted = np.moveaxis(bg, pkt.axes.index('E'), -1)
        failed = sum(int(np.count_nonzero(np.isfinite(moved[t]).any(axis=-1) & ~np.isfinite(fitted[t]).any(axis=-1)))
                     for t in _spectrum_tiles(moved.shape))
        if failed:
            warnings.append(f"Power-law 有 {failed} 条局部谱缺少足够正值拟合支持；背景/残差保留 NaN")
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
    if pkt.meta.get("unavailable"):
        return [], {}, "needs_review", "; ".join(pkt.warnings)
    e_vals = pkt.axis_values("E")
    lo_e, hi_e = pkt.meta.get("pl_window", (float(e_vals[0]), float(e_vals[-1]) * 0.3))
    raw_m = pkt.meta.get("pl_raw_mean", pkt.data)
    bg_m = pkt.meta.get("pl_bg_mean", np.zeros_like(e_vals))
    net_m = pkt.meta.get("pl_net_mean", pkt.data)
    info = pkt.meta.get("pl_info", {})
    unit = pkt.coords["E"].unit if "E" in pkt.coords else "ch"
    factor = 1000. if unit == "eV" else 1.
    windows = pkt.meta.get("window_editor", {}).get("primary", [[lo_e * factor, hi_e * factor]])

    figs = [
        make_spectra_figure(
            e_vals,
            {"原始谱": raw_m, "Power-Law 背景拟合": bg_m, "扣除后净边谱 (Net)": net_m},
            slot_id="powerlaw_fit_diagnostic",
            title=f"幂律背景拟合与净谱提取 [{lo_e:.1f}~{hi_e:.1f} {unit}]",
            e_range=display_range(pkt, params),
            e_label=pkt.axis_label("E"),
            shaded_windows=[(a / factor, b / factor, "#F59E0B") for a, b in windows],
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
                e_range=display_range(pkt, params),
            )
        )

    # Energy-window mapping is a separate downstream block, not part of BG subtraction.
    if not pkt.series:
        figs.append(make_spectra_figure(
            e_vals, {"净 EELS": net_m}, slot_id="powerlaw_net_spectrum",
            title=f"Power-law BG · EELS ({pkt.sample_id})", e_label=pkt.axis_label("E"), e_range=display_range(pkt, params),
        ))

    neg_f = info.get("negative_post_edge_fraction", 0.0)
    status = "needs_review" if pkt.warnings or neg_f > 0.08 else "ok"
    reason = "; ".join(pkt.warnings) or (f"边后负值率 {100*neg_f:.1f}% > 8%" if neg_f > 0.08 else "")
    metrics = {
        "拟合窗口": f"[{lo_e:.2f}, {hi_e:.2f}] {unit}",
        "幂律指数 r 中位数": round(float(info.get("median_exponent_r", 0.0)), 3),
        "边后负残差比例": f"{100.0 * neg_f:.2f}%",
    }
    return figs, metrics, status, reason


POWERLAW_BACKGROUND = BlockDefinition(
    block_id="powerlaw_background",
    title="C·E^(−r)",
    category="spectral",
    summary="B(E)=C·E^(−r)，E>0。拟合 core-loss 前置背景并保留有符号净谱；用绝对能量多区间选窗，成图请另接能窗成图积木；兼容旧百分比/AI 推荐窗。",
    produces_desc="输出净残差谱/立方体 + 拟合诊断图（不集成能窗成图）",
    requires_all_axes=["E"],
    params=display_params() + [
        ParamSpec("window_mode", "窗口坐标", kind="hidden", default="split"),
        ParamSpec("primary_windows", "主拟合窗 (meV)", kind="windows", default=""),
        ParamSpec("use_advisor_hint", "旧配方：采纳 AI 推荐窗", kind="hidden", default=True),
        ParamSpec("win_lo_pct", "旧背景窗起点 (%)", kind="hidden", default=32.0),
        ParamSpec("win_hi_pct", "旧背景窗终点 (%)", kind="hidden", default=46.0),
    ],
    native_input=True, compute_fn=_compute_powerlaw,
    render_fn=_render_powerlaw,
)


# --- Block 2: Pearson VII Elastic Envelope Subtraction (from eels_core/models.py + robust.py) ---

def _scale_pearson_background(values, bg_1d, fit_mask):
    """The same finite-support local scale for formal packets and previews."""
    use = fit_mask & np.isfinite(bg_1d)
    weights = bg_1d[use]
    squares = weights ** 2
    out = empty_output(values.shape)
    for tile in _spectrum_tiles(values.shape):
        part = values[tile]
        # Keep the same energy-contiguous reduction for both cube and local preview.
        selected = np.ascontiguousarray(part[..., use])
        valid = np.isfinite(selected)
        numerator = np.sum(np.multiply(selected, weights, out=np.zeros_like(selected, dtype=float), where=valid), axis=-1)
        denominator = np.sum(np.where(valid, squares, 0.), axis=-1)
        scale = np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)
        np.multiply(scale[..., None], bg_1d, out=out[tile])
        np.copyto(out[tile], np.nan, where=~np.isfinite(part))
    return out


def _preview_pearson_bg(raw, trace, params, pooled=None, *, selection=None):
    """Fit the formal pooled shape, but scale only the selected trace.

    A 1D input keeps the original unscaled 1D fit. No full background/residual
    cube is allocated and no scientific packet or descendant is modified.
    """
    if raw.data.ndim == 1:
        return _compute_pearson_bg(trace, params, {}, selection=selection)
    if pooled is None:
        axes = tuple(i for i, a in enumerate(raw.axes) if a != "E")
        pooled = reduce_array(raw.data, axes, 'mean_valid' if selection is not None else 'nanmean')
    model = _compute_pearson_bg(trace.copy_with(data=pooled), params, {}, selection=selection)
    if model.meta.get("unavailable"):
        return model.copy_with(data=trace.data, background=None)
    energy = trace.axis_values("E")
    fit_mask = np.zeros(len(energy), bool)
    for lo, hi in model.meta["pearson_windows"]:
        fit_mask |= (energy >= lo) & (energy <= hi)
    background = _scale_pearson_background(trace.data, model.background, fit_mask)
    return model.copy_with(data=trace.data - background, background=background)


def _compute_pearson_bg(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any], *, selection=None) -> DataPacket:
    if pkt.meta.get("source_role") == "alignment_reference":
        raise ValueError("零峰绑定仅用于能量对齐，不参与背景拟合")
    e_vals = pkt.axis_values("E")
    span = float(e_vals[-1] - e_vals[0])
    w1_lo = float(e_vals[0] + float(params.get("left_win_lo_pct", 5.0)) / 100.0 * span)
    w1_hi = float(e_vals[0] + float(params.get("left_win_hi_pct", 22.0)) / 100.0 * span)
    w2_lo = float(e_vals[0] + float(params.get("right_win_lo_pct", 68.0)) / 100.0 * span)
    w2_hi = float(e_vals[0] + float(params.get("right_win_hi_pct", 92.0)) / 100.0 * span)
    windows = [tuple(sorted(pair)) for pair in ((w1_lo, w1_hi), (w2_lo, w2_hi))]
    editor, notes = None, []
    if params.get("window_mode", "legacy") != "legacy":
        from ..fit_windows import resolve_windows
        primary, editor, notes = selection or resolve_windows(pkt, params)
        if primary is None:
            reason = editor.get("reason", "请在积分谱选择主拟合区间")
            return pkt.copy_with(series={}, meta={**pkt.meta, "unavailable": True, "window_editor": editor}, warnings=pkt.warnings + [reason])
        factor = 1000. if pkt.coords["E"].unit == "eV" else 1.
        windows = [(lo / factor, hi / factor) for lo, hi in primary]
    asymmetric = bool(params.get("asymmetric", True))
    neg_penalty = float(params.get("neg_penalty", 4.0))

    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    if sp and selection is not None:
        y_pool = editor['y']
    else:
        y_pool = reduce_array(pkt.data, sp, 'nanmean') if sp else np.asarray(pkt.data, dtype=np.float64)
    shape = params.get('peak_shape', 'classic') if selection is not None else 'classic'
    if shape not in ('classic', 'flat', 'auto'):
        raise ValueError('未知 Pearson 峰形')
    beta = params.get('flat_beta', 4.) if shape != 'classic' else 2.

    def solve(exponent):
        return fit_pearson_background_1d(
            e_vals, y_pool, windows, asymmetric=asymmetric, neg_penalty=neg_penalty,
            excluded=editor.get('excluded') if selection is not None else None, beta=exponent)

    bg_1d, res_1d, info = solve(beta if shape == 'flat' else 2.)
    if shape == 'auto' and beta != 2.:
        # Equal parameter counts, same anchors, fixed exponents. No signal-band selection.
        alternative = solve(beta)
        scores = (info['objective'], alternative[2]['objective'])
        if alternative[2]['converged'] and (not info['converged'] or scores[1] < scores[0]):
            bg_1d, res_1d, info = alternative
        info['shape_objectives'] = scores

    fit_mask = np.zeros(len(e_vals), bool)
    for lo, hi in windows:
        fit_mask |= (e_vals >= lo) & (e_vals <= hi)
    if pkt.data.ndim > 1:
        moved = np.moveaxis(pkt.data, pkt.axes.index("E"), -1)
        bg_full = np.moveaxis(_scale_pearson_background(moved, bg_1d, fit_mask), -1, pkt.axes.index("E"))
        res_full = np.subtract(pkt.data, bg_full, out=empty_output(pkt.data.shape))
    else:
        bg_full, res_full = bg_1d, res_1d
    series = {}
    for name, curve in pkt.series.items():
        if np.shape(curve) != e_vals.shape:
            raise ValueError("附带谱与 E 轴不匹配")
        series[name] = curve - _scale_pearson_background(np.asarray(curve), bg_1d, fit_mask)

    meta = dict(pkt.meta)
    for key in ("pearson_alternate_bg_1d", "pearson_alternate_info", "pearson_window_delta_1d"):
        meta.pop(key, None)  # Do not propagate retired diagnostics from an upstream packet.
    meta.update(
        pearson_windows=windows,
        pearson_raw_1d=y_pool,
        pearson_bg_1d=bg_1d,
        pearson_res_1d=res_1d,
        pearson_info=info,
    )
    if editor is not None:
        meta["window_editor"] = editor
    if not info["converged"]:
        notes.append(f"Pearson 求解未收敛（{info['stop_reason']}），仅供复核。")
    if info["at_bound"]:
        notes.append("Pearson 参数触及边界，请检查能量范围和模型适用性。")
    meta["unavailable"] = not has_finite(res_full)
    return pkt.copy_with(
        data=res_full, series=series,
        background=bg_full,
        meta=meta, warnings=pkt.warnings + notes,
        provenance=pkt.provenance + ["pearson_vii_envelope"],
    )


def _render_pearson_bg(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    if pkt.meta.get("unavailable"):
        return [], {}, "needs_review", "; ".join(pkt.warnings)
    e_vals = pkt.axis_values("E")
    raw_1d = pkt.meta.get("pearson_raw_1d", pkt.data)
    bg_1d = pkt.meta.get("pearson_bg_1d", np.zeros_like(e_vals))
    res_1d = pkt.meta.get("pearson_res_1d", pkt.data)
    wins = pkt.meta.get("pearson_windows", [])
    info = pkt.meta.get("pearson_info", {})
    weight_mode = str(params.get("weight_mode", "none"))
    norm_mode = str(params.get("norm_mode", "asinh"))

    name = 'Pearson VII' if info.get('beta', 2) == 2 else f"广义平顶 β={info['beta']:g}"
    figs = [
        make_spectra_figure(
            e_vals,
            {"原始谱": raw_1d, f"{name} 弹性包络": bg_1d},
            slot_id="pearson_envelope_fit",
            title=f"{name} 弹性尾包络拟合 ({pkt.sample_id})",
            e_range=display_range(pkt, params),
            e_label=pkt.axis_label("E"),
            shaded_windows=[(w[0], w[1], "#3B82F6") for w in wins],
            log_y=False,
        ),
        make_spectra_figure(
            e_vals,
            {"有符号科学残差 (Residual)": res_1d},
            slot_id="pearson_signed_residual_1d",
            title=f"扣除弹性尾后净残差谱 ({pkt.sample_id})",
            e_range=display_range(pkt, params),
            e_label=pkt.axis_label("E"),
            weight_mode=weight_mode,
        ),
    ]

    if pkt.data.ndim >= 2:
        # E-q or x-E 2D residual map with RdBu_r + asinh (directly inspired by eels toolbox!)
        other_ax = "q" if "q" in pkt.axes else [ax for ax in pkt.axes if ax != "E"][-1]
        data = np.moveaxis(pkt.data, (pkt.axes.index(other_ax), pkt.axes.index("E")), (-2, -1))
        dims = tuple(range(data.ndim - 2))
        map_2d = reduce_array(data, dims, 'display_mean') if dims else data
        if ranges := pkt.meta.get(RANGES):
            # This diagnostic is a residual map, not the mixed scientific output.
            masked = np.full_like(map_2d, np.nan)
            for a, b in ranges:
                masked[a:b] = map_2d[a:b]
            map_2d = masked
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
        "左/右侧宽度参数": f"{info['fwhm_left']:.3g} / {info['fwhm_right']:.3g}",
        "Pearson 指数 m": round(float(info.get("shape_m", 2.0)), 3),
    }
    return figs, metrics, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


PEARSON_BACKGROUND = BlockDefinition(
    block_id="pearson_background",
    title="Pearson VII 弹性峰包络扣除",
    category="zlp",
    summary="B(E)=C+A·[1+(2^(1/m)−1)·(2(E−μ)/w(E))²]^(−m)；w(E) 左侧为 wL，右侧为 wR，对称时 wL=wR，C 为估计的常数底。复用解析雅可比与有界阻尼软 L1 求解器拟合零损失峰长尾；支持 E²/Bose 显示权重与 asinh 双极残差图",
    produces_desc="保留有符号残差谱/谱像，显示加权与科学数据严格分离",
    requires_all_axes=["E"],
    params=window_params() + [
        ParamSpec("asymmetric", "启用左右非对称展宽 (Asymmetric)", kind="checkbox", tier="heavy", default=True),
        ParamSpec("neg_penalty", "过拟合穿模惩罚权重", kind="slider", tier="heavy", default=4.0, min_val=1.0, max_val=10.0, step=0.5),
        ParamSpec("left_win_lo_pct", "旧左侧拟合窗起点 (%)", kind="slider", tier="heavy", default=6.0, min_val=0.0, max_val=40.0, step=1.0, advanced=True),
        ParamSpec("left_win_hi_pct", "旧左侧拟合窗终点 (%)", kind="slider", tier="heavy", default=22.0, min_val=5.0, max_val=50.0, step=1.0, advanced=True),
        ParamSpec("right_win_lo_pct", "旧右侧拟合窗起点 (%)", kind="slider", tier="heavy", default=70.0, min_val=40.0, max_val=95.0, step=1.0, advanced=True),
        ParamSpec("right_win_hi_pct", "旧右侧拟合窗终点 (%)", kind="slider", tier="heavy", default=92.0, min_val=50.0, max_val=100.0, step=1.0, advanced=True),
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


# --- Block 3: Fourier-Log Deconvolution & Finite-Band KK ---

def _compute_kk_deconv(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    mode = str(params.get("transform_mode", "fourier_log"))
    damping = float(params.get("damping_ratio", 0.015))
    e_vals = pkt.axis_values("E")

    axis = pkt.axes.index('E')
    spectra = np.moveaxis(pkt.data, axis, -1)
    if mode == "fourier_log":
        span = float(e_vals[-1] - e_vals[0])
        hw = max(0.04 * span, float(np.median(np.diff(e_vals))) * 3.0)
        c0 = 0.0 if (e_vals[0] <= 0 <= e_vals[-1]) else float(e_vals[int(np.nanargmax(reduce_array(spectra, tuple(range(spectra.ndim - 1)), 'nanmean')))])
        ssd, info = fourier_log_deconv(spectra, e_vals - c0, zlp_window=(-hw, hw), damping_ratio=damping)
        meta = dict(pkt.meta, kk_mode="fourier_log", kk_info=info, unavailable=not info["valid_spectra"])
        warnings = list(pkt.warnings)
        if meta["unavailable"]:
            warnings.append("Fourier-Log 没有可用谱：零峰窗内须有正计数，且零峰窗和测量区间内部不能有缺测通道（仅两端缺测可接受）")
        return pkt.copy_with(data=np.moveaxis(ssd, -1, axis), meta=meta, warnings=warnings,
                             provenance=pkt.provenance + ["fourier_log_ssd"])

    # FiniteCellKK Cauchy PV transform on positive energy axis
    de = float(np.median(np.diff(e_vals)))
    pos_mask = (e_vals - de / 2.0) > 0
    if np.count_nonzero(pos_mask) < 6:
        e_pos = np.arange(1, len(e_vals) + 1, dtype=np.float64) * max(de, 0.1)
        left, right = e_pos - 0.45 * max(de, 0.1), e_pos + 0.45 * max(de, 0.1)
        out, moment = FiniteCellKK.prepare(left, right).apply(spectra, zero_nonfinite=True)
    else:
        sub_e = e_vals[pos_mask]
        left, right = sub_e - 0.49 * de, sub_e + 0.49 * de
        indices = np.flatnonzero(pos_mask)  # affine axis: positive cells form a contiguous slice
        start, stop = indices[0], indices[-1] + 1
        out = empty_output(spectra.shape)
        out[..., :start] = np.nan
        out[..., stop:] = np.nan
        _, moment = FiniteCellKK.prepare(left, right).apply(spectra[..., start:stop], zero_nonfinite=True, out=out[..., start:stop])

    meta = dict(pkt.meta, kk_mode="finite_cell_kk", kk_info={"median_static_moment": round(float(np.nanmedian(moment)), 4)})
    return pkt.copy_with(data=np.moveaxis(out, -1, axis), meta=meta, provenance=pkt.provenance + ["finite_cell_kk"])


def _render_kk_deconv(pkt: DataPacket, _params: dict[str, Any], _ctx: dict[str, Any]):
    if pkt.meta.get("unavailable"):
        return [], {}, "needs_review", "; ".join(pkt.warnings)
    e_vals = pkt.axis_values("E")
    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    curve = reduce_array(pkt.data, sp, 'nanmean') if sp else pkt.data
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


FOURIER_KK_TRANSFORM = BlockDefinition(
    block_id="fourier_kk_transform",
    show_local_eels=False,
    title="Fourier-Log 去卷积 / 有限带 KK",
    category="physics",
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
    native_input=True, compute_fn=_compute_kk_deconv,
    render_fn=_render_kk_deconv,
)
