"""DataPacket adapters for the six approved toolbox background families.

No project imports or filesystem reads. Only explicit upstream arrays, named E
calibration, fit windows and declared settings enter the fits. Existing Pearson
and core-loss power-law blocks are intentionally not replaced.
"""
from copy import deepcopy
import json
import math

import numpy as np

from .block_spec import ParamSpec
from .fit_jobs import fit_checkpoint
from .fit_windows import parse_windows, resolve_windows, window_params
from .fit_display import display_range
from .kernels.large_arrays import copy_output, empty_output, full_output, has_finite
from .kernels.spectral import _spectrum_tiles
from .kernels.toolbox_background import PARAMETERS, SOLVER_DEFAULTS, default_settings, prepare_profile, validate_settings
from .plotting import make_image_figure, make_spectra_figure

SOURCE = "AlGaN/scripts/eels_toolbox_background.py::profile (approved pure-array extraction)"
VERSION = "toolbox-background-array-port-v1"
TITLES = {"toolbox-pearson": "Toolbox Pearson", "exppoly2": "C·e^(ax+bx²)", "exppoly3": "C·e^(ax+bx²+cx³)",
          "exppoly4": "C·e^(ax+bx²+cx³+dx⁴)", "power": "C·x^p", "exp2": "双指数 Exp2",
          "vacuum-direct": "真空零峰", "vacuum-voigt": "真空零峰 * Voigt"}


def params_for(method):
    defaults = default_settings(method)
    params = window_params() + [
        ParamSpec("preview_position", "预览位置索引", kind="number", tier="light", default=0, min_val=0, step=1,
                  description="对除 E 和显示轴(q优先)之外的轴按原顺序展平；只选择预览，不改变拟合范围。"),
        ParamSpec("show_fit", "显示拟合诊断", kind="checkbox", tier="light", default=False),
        ParamSpec("show_sensitivity", "显示窗口敏感性", kind="checkbox", tier="light", default=False),
        ParamSpec("residual_norm", "残差色阶", kind="select", tier="light", default="asinh",
                  options=[{"value": v, "label": v} for v in ("asinh", "linear", "symlog")]),
    ]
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


def _fit_spectra(spectra, e, primary, alternate, method, settings, prepare_fn=None, npars=None):
    """Last-axis batch wrapper. No pooling of model shapes between positions."""
    shape, length = spectra.shape[:-1], spectra.shape[-1]
    rows = spectra.size // length
    attempted = np.zeros(rows, bool)
    fits = []
    for windows in (primary, alternate):
        fit_checkpoint()
        if fits and windows == primary:
            # Same data, model, settings and ordered windows: a second solve is
            # not an independent sensitivity test. Preserve both diagnostic
            # records (including failures) without aliasing writable arrays.
            fits.append({k: copy_output(v, v.dtype) if isinstance(v, np.ndarray) else deepcopy(v)
                         for k, v in fits[0].items()})
            continue
        bg = full_output((rows, length), np.nan)
        support = full_output(bg.shape, False, bool)
        pars = np.full((rows, npars if npars is not None else len(PARAMETERS[method])), np.nan)
        success = np.zeros(rows, bool); boundary = success.copy()
        r2 = np.full(rows, np.nan); mse = r2.copy()
        channels = np.zeros(rows, int)
        window_counts = np.zeros((rows, len(windows)), int)
        reasons, numerical_warnings = ["no measured support"] * rows, set()
        prepared = prepare_profile(e, windows, method, settings) if prepare_fn is None else None
        fit = prepared.fit if prepared else prepare_fn(windows)
        start = 0
        for tile in _spectrum_tiles(spectra.shape):
            flat = np.asarray(spectra[tile], dtype=np.float64).reshape(-1, length)
            sl = slice(start, start + len(flat))
            if not fits:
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
            start = sl.stop
        fits.append(dict(background=bg.reshape(spectra.shape), background_valid=np.isfinite(bg, out=empty_output(bg.shape, bool)).reshape(spectra.shape),
                         parameters=pars.reshape(shape + (pars.shape[-1],)), success=success.reshape(shape),
                         boundary=boundary.reshape(shape), r2=r2.reshape(shape), mse=mse.reshape(shape),
                         fit_channels=channels.reshape(shape), fit_mask=support.reshape(spectra.shape),
                         window_channels=window_counts.reshape(shape + (len(windows),)),
                         failure_reason=np.array(reasons).reshape(shape), numerical_warnings=sorted(numerical_warnings)))
    with np.errstate(over="ignore", invalid="ignore"):
        residual = np.subtract(spectra, fits[0]['background'], out=empty_output(spectra.shape))
        delta = np.subtract(fits[1]['background'], fits[0]['background'], out=empty_output(spectra.shape))
    overflow = False
    for tile in _spectrum_tiles(spectra.shape):
        for difference in (residual[tile], delta[tile]):
            infinite = np.isinf(difference)
            overflow |= bool(infinite.any())
            difference[infinite] = np.nan
    return residual, dict(primary=fits[0], alternate=fits[1], attempted=attempted.reshape(shape),
                          window_delta=delta, nonfinite_difference=overflow)


def _diagnostic_warnings(info, label):
    warnings = []
    for kind, title in (("primary", "主拟合"), ("alternate", "替代拟合")):
        fit = info[kind]
        failed = int(np.count_nonzero(info["attempted"] & ~fit["success"]))
        bounded = int(np.count_nonzero(fit["boundary"]))
        if failed:
            warnings.append(f"{label}{title}: {failed} 条谱失败，背景/残差支持域保留 NaN")
        if bounded:
            warnings.append(f"{label}{title}: {bounded} 条谱参数触边，需复核")
        warnings.extend(f"{label}{title}数值警告: {w}" for w in fit["numerical_warnings"])
    if info["nonfinite_difference"]:
        warnings.append(f"{label}残差或窗口差值非有限，已标记为 NaN")
    return warnings


def compute_background(pkt, params, _ctx, *, method):
    if pkt.meta.get("source_role") == "alignment_reference":
        raise ValueError("零峰绑定仅用于能量对齐，不作为背景拟合输入")
    primary, alternate, editor, selection_warnings = resolve_windows(pkt, params, positive_only=method == "power")
    report = dict(version=VERSION, source=SOURCE, method=method, configured=False,
                  parameter_order=PARAMETERS[method], physical_acceptance=False,
                  primary_windows_mev=primary, alternate_windows_mev=alternate)
    report["independent_alternate"] = alternate is not None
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
    alternate = alternate or primary
    if method == "power" and any(lo <= 0 for lo, hi in primary + alternate):
        raise ValueError("ZLP Power 的拟合窗必须完全位于 E > 0")
    settings = _settings(method, params)
    axis = pkt.axes.index("E")
    moved = np.moveaxis(np.asarray(pkt.data, dtype=np.float64), axis, -1)
    residual, main = _fit_spectra(moved, e, primary, alternate, method, settings)
    residual = np.moveaxis(residual, -1, axis)
    for kind in ("primary", "alternate"):
        for key in ("background", "background_valid", "fit_mask"):
            main[kind][key] = np.moveaxis(main[kind][key], -1, axis)
    main["window_delta"] = np.moveaxis(main["window_delta"], -1, axis)
    new_series, series_info = {}, {}
    warnings = list(pkt.warnings) + selection_warnings + _diagnostic_warnings(main, "数据 · ")
    for label, curve in pkt.series.items():
        curve = np.asarray(curve, dtype=np.float64)
        if curve.shape != e.shape:
            raise ValueError(f"附带谱 {label} 与 E 轴长度不匹配，不能保留未扣除旧谱")
        new_series[label], series_info[label] = _fit_spectra(curve, e, primary, alternate, method, settings)
        warnings += _diagnostic_warnings(series_info[label], f"{label} · ")
    window_support = []
    for kind, windows in (("primary", primary), ("alternate", alternate)):
        for lo, hi in windows:
            within = float(e.min()) <= lo < hi <= float(e.max())
            window_support.append(dict(kind=kind, window_mev=[lo, hi], fully_measured=within,
                                       grid_channels=int(np.count_nonzero((e > lo) & (e < hi)))))
            if not within:
                warnings.append(f"{kind} 窗 {lo:g}–{hi:g} meV 未被测量能区完整覆盖，需复核")
    if not report["independent_alternate"]:
        warnings.append("未指定独立替代窗；当前没有独立窗口敏感性证据")
    elif primary == alternate:
        warnings.append("主/替代窗完全相同；零差值不能作为窗口稳健性的证据")
    available = has_finite(residual) or any(np.isfinite(curve).any() for curve in new_series.values())
    if not available:
        warnings.append("本块没有有效主拟合残差，下游暂停；请检查标尺、窗口与支持域")
    report.update(configured=True, settings=settings, energy_to_mev=factor, arrays_axes=list(pkt.axes),
                  fit_axes=[ax for ax in pkt.axes if ax != "E"], window_support=window_support,
                  main=main, series=series_info, raw_data=pkt.data, raw_series=dict(pkt.series),
                  interpretation="Signed candidate residual, not proven phonon-only spectrum; alternate-window delta is sensitivity, not uncertainty")
    return pkt.copy_with(data=residual, background=main["primary"]["background"], series=new_series,
                         meta={**pkt.meta, "toolbox_zlp": report, "window_editor": editor, "unavailable": not available},
                         warnings=list(dict.fromkeys(warnings)), provenance=pkt.provenance + [f"{VERSION}:{method}"])


def _finite_mean(array, axis):
    valid = np.isfinite(array)
    count = valid.sum(axis=axis)
    total = np.where(valid, array, 0.).sum(axis=axis)
    return np.divide(total, count, out=np.full(np.shape(total), np.nan), where=count > 0)


def _preview(pkt, array, position, *, pretrim=False):
    if array.ndim == 1:
        if position != 0:
            raise ValueError("一维谱的预览位置索引只能为 0")
        return array, None, None, ""
    non_e = [ax for ax in pkt.axes if ax != "E"]
    display_axis = "q" if "q" in non_e else non_e[-1]
    leading = [a for a in non_e if a != display_axis]
    shape = tuple(pkt.data.shape[pkt.axes.index(a)] for a in leading)
    positions = math.prod(shape)
    if position >= positions:
        raise ValueError(f"预览位置索引须在 0–{positions-1}，不自动改选位置")
    where = dict(zip(leading, np.unravel_index(position, shape)))
    if pretrim:
        from .kernels.nan_lines import pretrim_indices
        where = pretrim_indices(pkt, where)
    image = array[tuple(where.get(a, slice(None)) for a in pkt.axes)]
    if pkt.axes.index("E") < pkt.axes.index(display_axis):
        image = image.T
    if pretrim and (kept := pkt.meta.get('nan_line_indices', {}).get(display_axis)) is not None:
        image = image[kept]
    return _finite_mean(image, axis=0), image, display_axis, f" · 位置 {position}"


def render_background(pkt, params, _ctx):
    report = pkt.meta["toolbox_zlp"]
    metrics = {"方法": TITLES[report["method"]], "物理确认": "未验证"}
    reason = "; ".join(pkt.warnings)
    if not report["configured"]:
        return [], metrics, "needs_review", reason
    info = report["main"]
    for kind, label in (("primary", "主拟合"), ("alternate", "替代拟合")):
        metrics[label] = f"{np.count_nonzero(info[kind]['success'])}/{np.count_nonzero(info['attempted'])}"
    if not report.get("independent_alternate", True):
        metrics["替代拟合"] = "未指定独立窗口"
    if pkt.meta.get("unavailable"):
        return [], metrics, "needs_review", reason
    pos = params.get("preview_position", 0)
    if isinstance(pos, bool) or not isinstance(pos, (float, int)) or not np.isfinite(pos) or pos < 0 or int(pos) != pos:
        raise ValueError("预览位置必须是非负整数")
    e = pkt.axis_values("E")
    try:
        curve, image, display_axis, suffix = _preview(pkt, pkt.data, int(pos))
    except ValueError as exc:
        if 'nan_line_indices' not in pkt.meta:
            raise
        return [], metrics, "needs_review", str(exc)
    curves = pkt.series or {"有符号残差" + suffix: curve}
    title = TITLES[report["method"]]
    if not any(np.isfinite(values).any() for values in curves.values()):
        return [], metrics, "needs_review", reason + "; 当前预览位置无有效残差支持，请明确选择其他位置索引"
    figures = [make_spectra_figure(e, curves, slot_id="zlp_toolbox_residual", title=title + " · 净残差" + suffix,
                                   e_label=pkt.axis_label("E"), e_range=display_range(pkt, params))]
    if image is not None and np.isfinite(image).any():
        figures.append(make_image_figure(image, slot_id="zlp_toolbox_residual_map", title=title + " · 残差图" + suffix,
                                         x_vals=e, y_vals=pkt.axis_values(display_axis), x_label=pkt.axis_label("E"),
                                         y_label=pkt.axis_label(display_axis), cmap="RdBu_r", norm_mode=params.get("residual_norm", "asinh")))
    if params.get("show_fit", False):
        raw = _preview(pkt, report["raw_data"], int(pos), pretrim=True)[0]
        bg = _preview(pkt, pkt.background, int(pos))[0]
        alt = _preview(pkt, info["alternate"]["background"], int(pos), pretrim=True)[0]
        windows = [(lo / report["energy_to_mev"], hi / report["energy_to_mev"], "#3B82F6") for lo, hi in report["primary_windows_mev"]]
        figures.append(make_spectra_figure(e, {"原始谱": raw, "主窗背景": bg, **({"替代窗背景": alt} if report.get("independent_alternate", True) else {})},
                                          slot_id="zlp_toolbox_fit", title=title + " · 拟合诊断" + suffix,
                                          e_label=pkt.axis_label("E"), shaded_windows=windows, e_range=display_range(pkt, params)))
    if params.get("show_sensitivity", False) and report.get("independent_alternate", True):
        delta = _preview(pkt, info["window_delta"], int(pos), pretrim=True)[0]
        figures.append(make_spectra_figure(e, {"替代背景 − 主背景 (非误差条)": delta}, slot_id="zlp_toolbox_window_delta",
                                          title=title + " · 窗口敏感性" + suffix, e_label=pkt.axis_label("E"), e_range=display_range(pkt, params)))
    return figures, metrics, "needs_review" if pkt.warnings else "ok", reason
