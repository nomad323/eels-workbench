"""[Category: Advisor] Bounded AI Intuition Advisor Block ('只出参数与置信度，绝不篡改科学数组')."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.large_arrays import reduce_array
from ..packet import DataPacket
from ..plotting import make_spectra_figure


def _analyze_pre_edge_intuition(e_vals: np.ndarray, mean_spec: np.ndarray, target_edge_eV: float | None = None) -> dict[str, Any]:
    """Physics-informed curvature + log-linearity advisor (also acts as zero-latency fallback when offline)."""
    fin = np.isfinite(mean_spec) & (mean_spec > 0)
    if np.count_nonzero(fin) < 16:
        span = float(e_vals[-1] - e_vals[0])
        return {
            "bg_window": [float(e_vals[0] + 0.25 * span), float(e_vals[0] + 0.40 * span)],
            "detected_edge": float(e_vals[0] + 0.45 * span),
            "confidence": 0.52,
            "reasoning": "有效正值通道偏少，置信度较低，建议人工微调窗口",
        }

    # Smooth gently ONLY for onset detection (never alters data!)
    y_safe = np.interp(e_vals, e_vals[fin], mean_spec[fin])
    kernel = np.ones(7) / 7.0
    y_smooth = np.convolve(y_safe, kernel, mode="same")
    de = float(np.median(np.diff(e_vals)))

    if target_edge_eV is not None and e_vals[0] < target_edge_eV < e_vals[-1]:
        onset_e = float(target_edge_eV)
    else:
        # Detect strongest positive edge onset above decaying power-law trend in [20%, 88%] of energy span
        n = len(e_vals)
        i0, i1 = int(0.22 * n), int(0.88 * n)
        ly = np.log(np.maximum(y_smooth, 1e-9))
        d1 = np.gradient(ly, de)
        # On a decaying background d1 < 0; an ionization edge causes a sharp upward jump in d1!
        jump = d1[i0:i1] - np.percentile(d1[i0:i1], 25)
        peak_rel = int(np.argmax(jump))
        onset_idx = max(i0 + 4, i0 + peak_rel - 3)
        onset_e = float(e_vals[onset_idx])

    span = float(e_vals[-1] - e_vals[0])
    win_hi = onset_e - max(2.0 * de, 0.02 * span)
    win_lo = max(float(e_vals[0] + 0.06 * span), win_hi - 0.14 * span)
    if win_hi <= win_lo + 3 * de:
        win_lo = float(e_vals[0] + 0.20 * span)
        win_hi = float(e_vals[0] + 0.35 * span)

    # Evaluate log-log R^2 inside candidate window to compute genuine confidence!
    wmask = (e_vals >= win_lo) & (e_vals <= win_hi) & fin
    if np.count_nonzero(wmask) >= 5:
        e_shift = e_vals[wmask] - min(0.0, float(e_vals[0])) + 1.0
        lx = np.log(e_shift)
        ly_w = np.log(mean_spec[wmask])
        corr_mat = np.corrcoef(lx, ly_w)
        r2 = float(corr_mat[0, 1] ** 2) if np.all(np.isfinite(corr_mat)) else 0.5
        slope = float(np.polyfit(lx, ly_w, 1)[0])
        conf = float(np.clip(0.55 + 0.43 * r2 if slope < -0.05 else 0.45, 0.30, 0.97))
    else:
        r2, conf = 0.0, 0.48

    reason = (
        f"识别到电离边起始约 {onset_e:.1f}，前置区 [{win_lo:.1f}, {win_hi:.1f}] 对数线性拟合 R²={r2:.3f}"
        if conf >= 0.80
        else f"候选前置区 [{win_lo:.1f}, {win_hi:.1f}] 线性度一般 (R²={r2:.2f}) 或存在前序边干扰，请人工复核"
    )
    return {
        "bg_window": [round(win_lo, 3), round(win_hi, 3)],
        "detected_edge": round(onset_e, 3),
        "r2": round(r2, 4),
        "confidence": round(conf, 3),
        "reasoning": reason,
    }


def _compute_ai_advisor(pkt: DataPacket, params: dict[str, Any], ctx: dict[str, Any]) -> DataPacket:
    e_vals = pkt.axis_values("E")
    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    mean_spec = reduce_array(pkt.data, sp, 'nanmean') if sp else pkt.data

    manual_edge = float(params.get("expected_edge_eV", 0.0) or 0.0)
    target_e = manual_edge if manual_edge > 0 else None

    result = _analyze_pre_edge_intuition(e_vals, mean_spec, target_edge_eV=target_e)

    # Optional: if Pi RPC advisor callback is injected and mode == "pi_agent", query Pi on summary stats!
    pi_advisor_fn = ctx.get("pi_advisor_fn")
    if str(params.get("engine_mode", "hybrid_fast")) == "pi_rpc" and callable(pi_advisor_fn):
        pi_override = pi_advisor_fn(pkt.claim_check_summary(), result)
        if isinstance(pi_override, dict) and "bg_window" in pi_override:
            result.update(pi_override)

    # Fine manual nudge slider so human can tweak when yellow light triggers!
    nudge = float(params.get("manual_nudge_eV", 0.0))
    bg_w = [result["bg_window"][0] + nudge, result["bg_window"][1] + nudge]
    result["bg_window"] = bg_w

    hints = dict(pkt.advisor_hints)
    hints["bg_window"] = bg_w
    hints["advisor_confidence"] = result["confidence"]
    hints["advisor_reasoning"] = result["reasoning"]

    meta = dict(pkt.meta)
    meta["advisor_report"] = result
    meta["advisor_mean_spec"] = mean_spec

    # Notice: pkt.data is 100% UNTOUCHED!
    return pkt.copy_with(
        advisor_hints=hints,
        meta=meta,
        provenance=pkt.provenance + ["ai_window_advisor"],
    )


def _render_ai_advisor(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    e_vals = pkt.axis_values("E")
    mean_spec = pkt.meta.get("advisor_mean_spec", pkt.data)
    rep = pkt.meta.get("advisor_report", {})
    bg_w = rep.get("bg_window", [float(e_vals[0]), float(e_vals[-1]) * 0.2])
    conf = float(rep.get("confidence", 0.9))
    min_conf = float(params.get("confidence_gate", 0.82))
    unit = pkt.coords["E"].unit if "E" in pkt.coords else "ch"

    fig = make_spectra_figure(
        e_vals,
        {"待判读代表谱 (科学数组未改动)": mean_spec},
        slot_id="advisor_window_proposal",
        title=f"AI 直觉参谋选窗 [{bg_w[0]:.1f}~{bg_w[1]:.1f} {unit}] (置信度 {conf:.2f})",
        e_label=pkt.axis_label("E"),
        shaded_windows=[(bg_w[0], bg_w[1], "#16A34A" if conf >= min_conf else "#F59E0B")],
    )

    status = "ok" if conf >= min_conf else "needs_review"
    reason = "" if status == "ok" else f"参谋置信度 {conf:.2f} < 门限 {min_conf:.2f}：{rep.get('reasoning', '')}"
    metrics = {
        "推荐背景窗": f"[{bg_w[0]:.2f}, {bg_w[1]:.2f}] {unit}",
        "参谋置信度": conf,
        "判断依据": str(rep.get("reasoning", "")),
    }
    return [fig], metrics, status, reason


register_block(
    BlockDefinition(
        block_id="ai_window_advisor",
        title="AI 直觉背景窗参谋",
        category="advisor",
        summary="只输出结构化推荐窗口与置信度，绝不篡改科学数组；自动线批处理遇到低置信度异常谱时自动亮黄灯提醒人工复核",
        produces_desc="原样透传数据包，向下游注入 advisor_hints.bg_window",
        requires_all_axes=["E"],
        params=[
            ParamSpec(
                name="engine_mode",
                label="参谋推理源",
                kind="select",
                tier="heavy",
                default="hybrid_fast",
                options=[
                    {"value": "hybrid_fast", "label": "曲率导数 + 对数线性度快速诊断 (毫秒级免Token)"},
                    {"value": "pi_rpc", "label": "调用本地 Pi Agent / 多模态 API 深度复核"},
                ],
            ),
            ParamSpec("expected_edge_eV", "指定目标边能量 (0=自动寻边)", kind="slider", tier="heavy", default=0.0, min_val=0.0, max_val=1000.0, step=5.0),
            ParamSpec("manual_nudge_eV", "人工窗口整体微调偏移", kind="slider", tier="heavy", default=0.0, min_val=-40.0, max_val=40.0, step=1.0),
            ParamSpec("confidence_gate", "自动线放行置信度门限 (实时)", kind="slider", tier="light", default=0.82, min_val=0.50, max_val=0.98, step=0.02),
        ],
        compute_fn=_compute_ai_advisor,
        render_fn=_render_ai_advisor,
    )
)
