"""DataPacket adapters for the six approved toolbox background families.

No project imports or filesystem reads. Only explicit upstream arrays, named E
calibration, fit windows and declared settings enter the fits. Existing Pearson
and core-loss power-law blocks are intentionally not replaced.
"""
import json

import numpy as np

from .block_spec import ParamSpec
from .fit_jobs import fit_checkpoint
from .fit_windows import resolve_windows, window_params
from .kernels.large_arrays import empty_output, full_output, has_finite
from .kernels.power_mixture import PowerMixture
from .kernels.spectral import _spectrum_tiles
from .kernels.toolbox_background import PARAMETERS, SOLVER_DEFAULTS, default_settings, prepare_profile, validate_settings

SOURCE = "AlGaN/scripts/eels_toolbox_background.py::profile (approved pure-array extraction)"
VERSION = "toolbox-background-array-port-v1"
TITLES = {"toolbox-pearson": "Toolbox Pearson", "exppoly2": "C·e^(ax+bx²)", "exppoly3": "C·e^(ax+bx²+cx³)",
          "exppoly4": "C·e^(ax+bx²+cx³+dx⁴)", "power": "C·x^p", "exp2": "双指数 Exp2",
          "power-mixture": "正能侧非负幂律组合", "vacuum-direct": "真空零峰", "vacuum-voigt": "真空零峰 * Voigt"}


def params_for(method):
    defaults = default_settings(method)
    params = window_params()
    for name, label, minimum, maximum, step in [
        ("energy_scale_mev", "能量数值尺度 (meV)", 1e-12, None, None),
        ("min_window_channels", "每窗最少通道", 1, None, 1),
        ("extra_fit_channels", "参数数之外最少通道", 1, None, 1),
    ]:
        params.append(ParamSpec(name, label, kind="number", default=defaults[name], min_val=minimum,
                                max_val=maximum, step=step, advanced=True))
    if method in SOLVER_DEFAULTS:
        params += [
            ParamSpec("max_nfev", "最大函数评估次数", kind="number", default=defaults["max_nfev"], min_val=1, step=1, advanced=True),
            ParamSpec("boundary_fraction", "触边判定比例", kind="number", default=defaults["boundary_fraction"], min_val=1e-12, max_val=.5, advanced=True),
        ]
        labels = {"initial_guess": "归一化参数初值", "lower_bounds": "归一化参数下界", "upper_bounds": "归一化参数上界",
                  "initial_clip_low": "数据初值裁切下限", "initial_clip_high": "数据初值裁切上限"}
        for name, value in SOLVER_DEFAULTS[method].items():
            params.append(ParamSpec(name, labels[name], kind="text", default=json.dumps(value), advanced=True,
                                    description="JSON 数组；振幅以本谱最大值归一化，参数顺序: " + ", ".join(PARAMETERS[method])))
    if method == "toolbox-pearson":
        params.append(ParamSpec("overfit_penalty", "过拟合残差惩罚", kind="number", default=defaults["overfit_penalty"], min_val=1e-12, advanced=True))
    return params


def _reject_json_constant(value):
    raise ValueError(f"非有限 JSON 常量: {value}")


def _json_value(value, name):
    if isinstance(value, str):
        try:
            return json.loads(value, parse_constant=_reject_json_constant)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} 需要有限数值的 JSON 数组") from exc
    return value


def _settings(method, params):
    settings = default_settings(method)
    for name in settings:
        if name in params:
            settings[name] = _json_value(params[name], name) if name in SOLVER_DEFAULTS.get(method, {}) else params[name]
    return validate_settings(method, settings)


def _fit_spectra(spectra, e, primary, method, settings, prepare_fn=None, npars=None, *, excluded=None):
    """Last-axis batch wrapper. No pooling of model shapes between positions."""
    shape, length = spectra.shape[:-1], spectra.shape[-1]
    rows = spectra.size // length
    # Initialize and finalize each tile while its input is still hot. A whole
    # mmap fill followed by separate validity and subtraction passes thrashes
    # when the two float64 outputs exceed RAM.
    bg, residual = empty_output((rows, length)), empty_output((rows, length))
    support, valid = empty_output(bg.shape, bool), empty_output(bg.shape, bool)
    overflow = False
    pars = full_output((rows, npars if npars is not None else len(PARAMETERS[method])), np.nan)
    attempted = np.zeros(rows, bool)
    success = np.zeros(rows, bool); boundary = success.copy()
    r2 = np.full(rows, np.nan); mse = r2.copy()
    channels = np.zeros(rows, int)
    window_counts = full_output((rows, len(primary)), 0, int)
    reasons, numerical_warnings = ["no measured support"] * rows, set()
    prepared = prepare_profile(e, primary, method, settings, excluded=excluded) if prepare_fn is None else None
    fit = prepared.fit if prepared else prepare_fn(primary)
    start = 0
    for tile in _spectrum_tiles(spectra.shape):
        fit_checkpoint()
        flat = np.asarray(spectra[tile], dtype=np.float64).reshape(-1, length)
        sl = slice(start, start + len(flat))
        attempted[sl] = np.isfinite(flat).any(axis=1)
        batch = prepared.common_polynomial(flat) if prepared else None
        if batch is not None:
            ids, backgrounds, parameters, scores, r_squared = batch
            ids = ids + start
            bg[ids], pars[ids], mse[ids], r2[ids] = backgrounds, parameters, scores, r_squared
            success[ids], support[ids] = True, prepared.use
            channels[ids], window_counts[ids] = prepared.use.sum(), prepared.window_counts
            for i in ids:
                reasons[i] = ""
        for j in np.flatnonzero(attempted[sl] & ~success[sl]):
            fit_checkpoint()
            i = start + j
            result = fit(flat[j])
            reasons[i] = result["reason"]
            numerical_warnings.update(result["warnings"])
            window_counts[i] = result["window_channels"]
            support[i] = result["fit_mask"]
            if result["success"]:
                bg[i], pars[i] = result["background"], result["parameters"]
                success[i], boundary[i] = True, result["boundary"]
                r2[i], mse[i], channels[i] = result["r2"], result["mse"], result["fit_channels"]
        bg[sl][~success[sl]] = np.nan
        support[sl][~attempted[sl]] = False
        np.isfinite(bg[sl], out=valid[sl])
        difference = residual[sl]
        with np.errstate(over="ignore", invalid="ignore"):
            np.subtract(flat, bg[sl], out=difference)
        infinite = np.isinf(difference)
        overflow |= bool(infinite.any())
        difference[infinite] = np.nan
        start = sl.stop
    primary_fit = dict(background=bg.reshape(spectra.shape),
                       background_valid=valid.reshape(spectra.shape),
                       parameters=pars.reshape(shape + (pars.shape[-1],)), success=success.reshape(shape),
                       boundary=boundary.reshape(shape), r2=r2.reshape(shape), mse=mse.reshape(shape),
                       fit_channels=channels.reshape(shape), fit_mask=support.reshape(spectra.shape),
                       window_channels=window_counts.reshape(shape + (len(primary),)),
                       failure_reason=np.array(reasons).reshape(shape), numerical_warnings=sorted(numerical_warnings))
    return residual.reshape(spectra.shape), dict(primary=primary_fit, attempted=attempted.reshape(shape), nonfinite_difference=overflow)


def _diagnostic_warnings(info, label):
    warnings = []
    fit = info["primary"]
    failed = int(np.count_nonzero(info["attempted"] & ~fit["success"]))
    bounded = int(np.count_nonzero(fit["boundary"]))
    if failed:
        warnings.append(f"{label}主拟合: {failed} 条谱失败，背景/残差支持域保留 NaN")
    if bounded:
        warnings.append(f"{label}主拟合: {bounded} 条谱参数触边，需复核")
    warnings.extend(f"{label}主拟合数值警告: {w}" for w in fit["numerical_warnings"])
    if info["nonfinite_difference"]:
        warnings.append(f"{label}残差非有限，已标记为 NaN")
    return warnings


def compute_background(pkt, params, _ctx, *, method, selection=None):
    if pkt.meta.get("source_role") == "alignment_reference":
        raise ValueError("零峰绑定仅用于能量对齐，不作为背景拟合输入")
    mixture = method == "power-mixture"
    positive = mixture or method == "power"
    primary, editor, selection_warnings = selection or resolve_windows(pkt, params, positive_only=positive)
    report = dict(version="power-mixture-v1" if mixture else VERSION,
                  source="workbench.kernels.power_mixture" if mixture else SOURCE, method=method, configured=False,
                  parameter_order=list(PowerMixture.names) if mixture else PARAMETERS[method], physical_acceptance=False,
                  primary_windows_mev=primary)
    if primary is None:
        reason = editor.get("reason", "请选取主拟合区间")
        return pkt.copy_with(meta={**pkt.meta, "toolbox_zlp": report, "window_editor": editor, "unavailable": True},
                             series={}, warnings=pkt.warnings + [reason])
    if "E" not in pkt.axes or len(pkt.axes) != pkt.data.ndim:
        raise ValueError("零峰扣除需要与数组对应的命名 E 轴")
    coord = pkt.coords.get("E")
    if coord is None or coord.unit not in ("eV", "meV"):
        raise ValueError("零峰扣除需要明确的 eV/meV 能量标尺；不能把通道或像素当成 meV")
    factor = 1000. if coord.unit == "eV" else 1.
    e = pkt.axis_values("E") * factor
    if len(e) < 2 or not np.isfinite(e).all() or not (np.all(np.diff(e) > 0) or np.all(np.diff(e) < 0)):
        raise ValueError("能轴须有限且严格单调，不能猜测或重置零点")
    if positive and any(lo <= 0 for lo, hi in primary):
        raise ValueError("ZLP Power 的拟合窗必须完全位于 E > 0")
    excluded = editor.get('excluded') if selection is not None else None
    options = dict(excluded=excluded)
    if mixture:
        steps = params["mixture_steps"]
        if not isinstance(steps, (int, float)) or not 2 <= steps <= 100 or int(steps) != steps:
            raise ValueError("组合迭代上限须为 2–100 的整数")
        keys = ("energy_scale_mev", "min_window_channels", "extra_fit_channels")
        checked = validate_settings("power", {k: params[k] for k in keys})
        settings = {k: checked[k] for k in keys}
        settings.update(mixture_steps=int(steps), powers=PowerMixture.powers)
        profile = PowerMixture(e, primary, excluded, settings)
        options.update(prepare_fn=lambda _: profile.fit, npars=len(profile.names))
        if not profile.separated:
            selection_warnings = [*selection_warnings, "非负幂律组合需要两个分开的正能背景窗"]
    else:
        settings = _settings(method, params)
    axis = pkt.axes.index("E")
    moved = np.moveaxis(pkt.data, axis, -1)  # _fit_spectra promotes only the current tile
    residual, main = _fit_spectra(moved, e, primary, method, settings, **options)
    residual = np.moveaxis(residual, -1, axis)
    for key in ("background", "background_valid", "fit_mask"):
        main["primary"][key] = np.moveaxis(main["primary"][key], -1, axis)
    new_series, series_info = {}, {}
    warnings = list(pkt.warnings) + selection_warnings + _diagnostic_warnings(main, "数据 · ")
    for label, curve in pkt.series.items():
        curve = np.asarray(curve, dtype=np.float64)
        if curve.shape != e.shape:
            raise ValueError(f"附带谱 {label} 与 E 轴长度不匹配，不能保留未扣除旧谱")
        new_series[label], series_info[label] = _fit_spectra(curve, e, primary, method, settings, **options)
        warnings += _diagnostic_warnings(series_info[label], f"{label} · ")
    window_support = []
    for lo, hi in primary:
        within = float(e.min()) <= lo < hi <= float(e.max())
        window_support.append(dict(kind="primary", window_mev=[lo, hi], fully_measured=within,
                                   grid_channels=int(np.count_nonzero((e > lo) & (e < hi)))))
        if not within:
            warnings.append(f"主拟合窗 {lo:g}–{hi:g} meV 未被测量能区完整覆盖，需复核")
    available = has_finite(residual) or any(np.isfinite(curve).any() for curve in new_series.values())
    if not available:
        warnings.append("本块没有有效主拟合残差，下游暂停；请检查标尺、窗口与支持域")
    report.update(configured=True, settings=settings, energy_to_mev=factor, arrays_axes=list(pkt.axes),
                  fit_axes=[ax for ax in pkt.axes if ax != "E"], window_support=window_support,
                  main=main, series=series_info,
                  interpretation="Signed candidate residual, not proven phonon-only spectrum")
    return pkt.copy_with(data=residual, background=main["primary"]["background"], series=new_series,
                         meta={**pkt.meta, "toolbox_zlp": report, "window_editor": editor, "unavailable": not available},
                         warnings=list(dict.fromkeys(warnings)), provenance=pkt.provenance + [f"{report['version']}:{method}"])


def render_background(pkt, params, _ctx):
    report = pkt.meta["toolbox_zlp"]
    metrics = {"方法": TITLES[report["method"]], "物理确认": "未验证"}
    reason = "; ".join(pkt.warnings)
    if not report["configured"]:
        return [], metrics, "needs_review", reason
    info = report["main"]
    metrics["主拟合"] = f"{np.count_nonzero(info['primary']['success'])}/{np.count_nonzero(info['attempted'])}"
    if pkt.meta.get("unavailable"):
        return [], metrics, "needs_review", reason
    return [], metrics, "needs_review" if pkt.warnings else "ok", reason
