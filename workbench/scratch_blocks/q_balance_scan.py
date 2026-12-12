"""Diagnostic only: compare one q-window width with the full-q baseline.

Algorithm source, differences and scientific limits: docs/q_balance_scan.md.
"""
from __future__ import annotations

import numpy as np

from workbench.fit_jobs import fit_checkpoint

from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.fit_windows import energy_mev
from workbench.kernels.vacuum_background import strict_interp
from workbench.plotting import make_spectra_figure
from ..kernels.packet_grid import integer

KB_MEV_K = 0.08617333262
NORMAL_MAD = 1.4826
MIN_NOISE_SAMPLES = 3  # two linear trend parameters plus one residual degree of freedom
EDGE_ULPS = 4  # endpoint arithmetic: offset + scale * index, then unit conversion
LABELS = {"T0_K": "过原点 T0 (K)", "intercept": "自由截距 b", "R2_zero": "过原点 R²",
          "RMSE_zero": "过原点 RMSE", "gain_snr": "gain SNR", "shift_delta_K": "零点扰动最大 |ΔT0| (K)",
          "n_valid": "有效配对通道数"}


class QBalanceBlock(BlockDefinition):
    def check_compatibility(self, packet):
        ok, reason = super().check_compatibility(packet)
        if not ok:
            return ok, reason
        if len(packet.axes) != 2:
            return False, "请先用积分显式选择空间/帧聚合，只保留 q 和 E"
        coord = packet.coords.get("E")
        if coord is None or coord.unit not in ("eV", "meV"):
            return False, "需要已校零的 eV/meV 增益和损失双侧能谱"
        return True, reason


def _window(text, label):
    if not isinstance(text, str):
        raise ValueError(f"{label}请按 起点,终点 输入（meV）")
    if not text.strip():
        return None
    try:
        lo, hi = map(float, text.replace("，", ",").split(","))
    except ValueError:
        raise ValueError(f"{label}请按 起点,终点 输入（meV）") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"{label}须是有限且递增的区间")
    return lo, hi


def _log_ratio(energy, spectrum, x, shift):
    loss = strict_interp(energy, spectrum, x + shift)
    gain = strict_interp(energy, spectrum, -x + shift)
    valid = (loss > gain) & (gain > 0)
    y = np.full(x.shape, np.nan)
    y[valid] = np.log(loss[valid]) - np.log(gain[valid])
    return y


def _gain_snr(energy, spectrum, gain_mask, noise_mask, min_noise):
    if noise_mask is None:
        return np.nan
    noise = noise_mask & np.isfinite(spectrum)
    gain = gain_mask & np.isfinite(spectrum)
    if noise.sum() < min_noise or not gain.any():
        return np.nan
    x, y = energy[noise], spectrum[noise]
    x = x - x.mean()
    centered = y - y.mean()
    residual = centered - x * (x @ centered / (x @ x))
    sigma = NORMAL_MAD * np.median(np.abs(residual - np.median(residual)))
    # Do not turn a perfectly linear noise floor's rounding error into huge SNR.
    tol = np.finfo(float).eps * np.max(np.abs(y)) * len(x)
    if sigma <= tol:
        sigma = residual.std(ddof=1)
    return spectrum[gain].mean() / sigma if sigma > tol else np.nan


def _fit(energy, spectrum, x, gain_mask, noise_mask, min_pairs, min_noise, shift):
    y = _log_ratio(energy, spectrum, x, 0.)
    valid = np.isfinite(y)
    n = np.count_nonzero(valid)
    result = dict.fromkeys(LABELS, np.nan)
    result.update(n_valid=n, gain_snr=_gain_snr(energy, spectrum, gain_mask, noise_mask, min_noise))
    model = np.full_like(x, np.nan)
    if n < min_pairs:
        return result, y, model
    e, obs = x[valid], y[valid]
    slope = (e @ obs) / (e @ e)
    if not np.isfinite(slope) or slope <= 0:
        return result, y, model
    model[valid] = e * slope
    residual = obs - model[valid]
    centered = obs - obs.mean()
    sst = centered @ centered
    result.update(T0_K=1 / (KB_MEV_K * slope),
                  intercept=np.linalg.lstsq(np.column_stack((e, np.ones(n))), obs, rcond=None)[0][1],
                  RMSE_zero=np.sqrt(np.mean(residual**2)),
                  R2_zero=1 - residual @ residual / sst if sst > 0 else np.nan)
    if shift > 0:
        # A changed support would confound the energy-zero sensitivity estimate.
        shifted = [_log_ratio(energy, spectrum, e, d) for d in (-shift, shift)]
        if all(np.isfinite(v).all() for v in shifted):
            result["shift_delta_K"] = max(abs((e @ e) / (KB_MEV_K * (e @ v)) - result["T0_K"]) for v in shifted)
    return result, y, model


def compute(pkt, params, ctx):
    ok, reason = BLOCK_SPEC.check_compatibility(pkt)
    if not ok:
        raise ValueError(reason)
    energy, _ = energy_mev(pkt)
    spectra = np.moveaxis(pkt.data, pkt.axes.index("q"), 0)
    if energy[0] > energy[-1]:
        energy, spectra = energy[::-1], spectra[:, ::-1]
    if not energy[0] < 0 < energy[-1]:
        raise ValueError("能轴须同时覆盖负侧 gain 与正侧 loss；不会自动对齐或猜零点")
    nq = spectra.shape[0]
    width = integer(params["q_width"], "q 窗宽", 0) or nq
    step = integer(params["q_step"], "q 步长", 1)
    if not 1 <= width <= nq:
        raise ValueError(f"q 窗宽不能超过当前 {nq} 个通道")
    pairs = integer(params["min_pairs"], "最少配对通道", 2)
    min_noise = integer(params["min_noise"], "最少噪声通道", MIN_NOISE_SAMPLES)
    shift = float(params["shift_mev"])
    if not np.isfinite(shift) or shift < 0:
        raise ValueError("零点扰动须为非负有限数")
    fit = _window(params["loss_window"], "loss 窗")
    noise = _window(params["noise_window"], "噪声窗")
    tol = np.spacing(max(abs(energy[0]), abs(energy[-1]))) * EDGE_ULPS
    if noise and not (energy[0] - tol <= noise[0] < noise[1] < 0):
        raise ValueError("噪声窗须在实测负能区内")
    if fit and not (0 < fit[0] < fit[1] <= min(energy[-1], -energy[0]) + tol):
        raise ValueError("loss 窗须为正，且 ±E 均在实测能区内")
    if fit and noise and not (noise[1] < -fit[1] or noise[0] > -fit[0]):
        raise ValueError("噪声窗不能与镜像 gain 窗交叠")

    def integrate(start, stop):
        with np.errstate(invalid="ignore", over="ignore"):
            s = np.sum(spectra[start:stop], axis=0, dtype=np.float64)
        s[~np.isfinite(s)] = np.nan  # strict common q support, no filling gaps
        return s

    baseline = integrate(0, nq)
    warnings = list(pkt.warnings)
    diagnostic = {}
    if fit is None:
        diagnostic.update(energy=energy, baseline=baseline)
        warnings.append("待配置：请输入正侧 loss 拟合窗（meV）；当前只显示全 q 原谱。")
    else:
        def inside(lo, hi):
            return (energy >= lo - tol) & (energy <= hi + tol)
        x = energy[inside(*fit)]
        if x.size < pairs:
            raise ValueError(f"loss 窗仅含 {x.size} 个实测通道，少于所设下限 {pairs}")
        gain_mask = inside(-fit[1], -fit[0])
        noise_mask = inside(*noise) if noise else None
        starts = list(range(0, nq - width + 1, step))
        if starts[-1] != nq - width:
            starts.append(nq - width)
        # Row zero is always the full-q reference; never count it twice.
        windows = [(0, nq)] + ([(i, i + width) for i in starts] if width < nq else [])
        rows = []
        for idx, (start, stop) in enumerate(windows):
            fit_checkpoint()
            row, y, model = _fit(energy, baseline if idx == 0 else integrate(start, stop), x,
                                 gain_mask, noise_mask, pairs, min_noise, shift)
            rows.append(dict(q_first=start + 1, q_last=stop, **row))  # MATLAB-style inclusive channels
            if idx == 0:
                diagnostic.update(energy=x, log_ratio=y, model=model)
        table = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
        diagnostic["table"] = table
        failed = np.count_nonzero(~np.isfinite(table["T0_K"]))
        if failed:
            warnings.append(f"含基线的 {len(rows)} 个窗口中 {failed} 个无法拟合 T0；保留 NaN。")
        if noise is None:
            warnings.append("未指定独立负侧噪声窗；未估计 gain SNR。")
        elif not np.isfinite(table["gain_snr"]).all():
            warnings.append("部分窗口 gain/噪声通道不足或噪声无可分辨散布，SNR 保留 NaN。")
        if shift and not np.isfinite(table["shift_delta_K"]).all():
            warnings.append("部分窗口无法在相同配对支持域评估 ±零点扰动。")
    return pkt.copy_with(meta={**pkt.meta, "q_balance_scan": diagnostic}, warnings=warnings,
                         provenance=pkt.provenance + ["q_balance_scan (diagnostic only)"])


def render(pkt, params, ctx):
    diag = pkt.meta["q_balance_scan"]
    table = diag.get("table")
    metrics = {}
    if table is None:
        figures = [make_spectra_figure(diag["energy"], {"全 q 求和": diag["baseline"]},
                   slot_id="qscan_baseline", title="全 q 谱 · 等待指定 loss 窗", e_label="能量损失 (meV)")]
    else:
        fig = make_spectra_figure(diag["energy"], {"实测配对": diag["log_ratio"], "Fit · 过原点": diag["model"]},
                                  slot_id="qscan_baseline", title="全 q 基线 · 详细平衡诊断",
                                  e_label="正侧能量 (meV)", y_label_override="ln(I_loss / I_gain)")
        if fig.data_arrays:
            fig.data_arrays.update(table)
            fig.data_description["array_meanings"].update(q_first="q 起始通道（从 1 计，包含）",
                q_last="q 末通道（包含）；表中第一行是全 q 基线，其余行是等宽滑窗", **LABELS)
        figures = [fig]
        n = len(table["q_first"])
        metrics = {"窗口数（含基线）": n, "可拟合 T0": int(np.isfinite(table["T0_K"]).sum()),
                   "全 q T0 (K)": f'{table["T0_K"][0]:.5g}', "判读": "仅作诊断，不自动选窗或确认温度"}
        if n > 1:
            key = params["view_metric"]
            if key not in LABELS:
                raise ValueError("未知的滑窗图指标")
            label = LABELS[key]
            values = table[key]
            figures.append(make_spectra_figure(table["q_first"][1:], {"滑窗": values[1:],
                "全 q 基线": np.full(n - 1, values[0])}, slot_id="qscan_trend", title=f"q 滑窗 · {label}",
                e_label="q 起始通道（从 1 计）", y_label_override=label))
    return figures, metrics, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


BLOCK_SPEC = QBalanceBlock(
    show_local_eels=False,
    block_id="q_balance_scan", title="Q_scan · q 窗详细平衡诊断", category="physics",
    summary="对已校零的 q–E 谱比较全 q 与等宽滑窗。正侧实测通道配对镜像 gain，拟合 ln(loss/gain)=E/(kB·T0)。输入窗由用户指定，输出截距、残差、SNR 等供复核，不选最佳窗、不作温度图。",
    requires_all_axes=["q", "E"], produces_desc="科学谱不变；全 q 基线图的数据导出附逐窗诊断表",
    params=[ParamSpec("loss_window", "loss 窗 起点,终点 (meV)", kind="text", default=""),
            ParamSpec("noise_window", "负侧噪声窗 起点,终点 (meV，可留空)", kind="text", default=""),
            ParamSpec("q_width", "q 窗宽 (通道，0=仅全 q)", kind="number", default=0, min_val=0, step=1),
            ParamSpec("q_step", "滑窗步长 (通道)", kind="number", default=1, min_val=1, step=1),
            ParamSpec("min_pairs", "最少有效配对通道", kind="number", default=10, min_val=2, step=1),
            ParamSpec("min_noise", "最少噪声通道", kind="number", default=5, min_val=MIN_NOISE_SAMPLES, step=1, advanced=True),
            ParamSpec("shift_mev", "零点扰动 ±meV (0=关闭)", kind="number", default=0., min_val=0),
            ParamSpec("view_metric", "滑窗图指标", kind="select", tier="light", default="T0_K",
                      options=[{"value": k, "label": v} for k, v in LABELS.items()])],
    native_input=True, compute_fn=compute, render_fn=render,
)
