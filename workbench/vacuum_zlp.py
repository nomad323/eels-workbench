"""DataPacket adapter for measured vacuum and vacuum * true-Voigt subtraction."""
import numpy as np

from .block_spec import ParamSpec
from .fit_windows import energy_mev, resolve_windows, window_params
from .kernels.large_arrays import has_finite
from .kernels.spectral import _spectrum_tiles, align_energy, centers
from .kernels.vacuum_background import VacuumFFT, prepare_vacuum
from .zlp_toolbox import _diagnostic_warnings, _fit_spectra, render_background

SOURCE = "temp/scripts/sico_c16_physics.py::fit_vacuum; sico_upper118_total_kk.py::ReferenceFFT (array-model adaptation, SciPy WLS)"
DEFAULTS = dict(min_window_channels=2, extra_fit_channels=3, max_nfev=1000, boundary_fraction=.01,
                fixed_baseline=0., noise_floor_counts=1., max_model_shift_mev=5.,
                amplitude_upper_normalized=10., padding_factor=.5,
                max_sigma_mev=100., max_gamma_mev=500., initial_sigma_mev=2., initial_gamma_mev=.1)


def params_for_vacuum():
    params = window_params() + [
        ParamSpec("vacuum_dataset_key", "导入真空零峰", kind="dataset", default="",
                  description="选择当前服务会话上传/导入的配对文件；可在此上传真空文件，不保存历史数据。不读取配方中的任意路径。"),
        ParamSpec("ref_node_id", "或用处理后的真空分支", kind="node_ref", default="",
                  description="选择节点时优先于文件；可先在独立导入分支选择区域、q 或积分。不能用只供能量绑定的参考。"),
        ParamSpec("vacuum_mode", "真空模型", kind="select", default="direct", options=[
            {"value": "direct", "label": "直接实测真空模板拟合"},
            {"value": "voigt", "label": "真空模板 × Voigt 卷积"}]),
        ParamSpec("template_align", "先对齐真空零峰", kind="checkbox", default=True,
                  description="在真空数据自身逐谱寻峰，非循环对齐后取有限共同支持的全域均值；不改变测量谱能轴。"),
        ParamSpec("preview_position", "预览位置索引", kind="number", tier="light", default=0, min_val=0, step=1),
        ParamSpec("show_fit", "显示拟合诊断", kind="checkbox", tier="light", default=False),
        ParamSpec("show_sensitivity", "显示窗口敏感性", kind="checkbox", tier="light", default=False),
        ParamSpec("residual_norm", "残差色阶", kind="select", tier="light", default="asinh",
                  options=[{"value": v, "label": v} for v in ("asinh", "linear", "symlog")]),
    ]
    labels = dict(min_window_channels="每窗最少通道", extra_fit_channels="参数数之外最少通道", max_nfev="最大函数评估次数",
                  boundary_fraction="触边判定比例", fixed_baseline="固定额外常数底 (counts)", noise_floor_counts="WLS 噪声计数下限",
                  max_model_shift_mev="模板模型最大位移 (meV)", amplitude_upper_normalized="归一化幅度上界",
                  padding_factor="Voigt FFT 单侧 padding 比例", max_sigma_mev="Voigt σ 上限 (meV)", max_gamma_mev="Voigt γ 上限 (meV)",
                  initial_sigma_mev="Voigt 初始 σ (meV)", initial_gamma_mev="Voigt 初始 γ (meV)")
    for key, value in DEFAULTS.items():
        minimum = None if key == "fixed_baseline" else 0. if key in ("padding_factor", "initial_sigma_mev", "initial_gamma_mev") else 1e-12
        integer = key in ("min_window_channels", "extra_fit_channels", "max_nfev")
        params.append(ParamSpec(key, labels[key], kind="number", default=value, min_val=1 if integer else minimum,
                                max_val=.5 if key == "boundary_fraction" else None, step=1 if integer else None, advanced=True))
    return params


def _settings(params):
    settings = {key: params.get(key, value) for key, value in DEFAULTS.items()}
    for key, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{key} 需要有限数值")
        if key not in ("fixed_baseline", "padding_factor", "initial_sigma_mev", "initial_gamma_mev") and value <= 0:
            raise ValueError(f"{key} 需要正数")
        if key in ("padding_factor", "initial_sigma_mev", "initial_gamma_mev") and value < 0:
            raise ValueError(f"{key} 不得为负")
    for key in ("min_window_channels", "extra_fit_channels", "max_nfev"):
        if int(settings[key]) != settings[key] or settings[key] < 1:
            raise ValueError(f"{key} 需要正整数")
        settings[key] = int(settings[key])
    if settings["boundary_fraction"] > .5:
        raise ValueError("触边比例不得大于 0.5")
    return settings


def prepare_template(pkt, params):
    if pkt.meta.get("source_role") == "alignment_reference":
        raise ValueError("零峰绑定只用于能量对齐，不能当作真空背景模板")
    e, _ = energy_mev(pkt)
    a = np.moveaxis(pkt.data, pkt.axes.index('E'), -1)
    rows = np.empty(a.shape[:-1], dtype=bool)
    for k in _spectrum_tiles(a.shape):
        rows[k] = np.isfinite(a[k]).any(axis=-1)
    if not rows.any():
        raise ValueError("真空输入没有实测支持")
    align = params.get("template_align", True) and not pkt.meta.get("zlp_axis_rezeroed", False)
    failed = 0
    if align:
        if not e.min() <= 0 <= e.max():
            raise ValueError("真空标尺不含零点，不能把高损失峰当真空零峰；请核对文件/标尺")
        c, good = centers(a, 3, len(e) - 3)
        failed = int(np.count_nonzero(rows & ~good))
        if not good.any():
            raise ValueError("真空输入未检测到有效零峰，不能猜测模板零点")
        ref = float(np.median(c[good]))
        rows = good
        e = e - (e[0] + ref * (e[1] - e[0]))
    # Common support and equal weights after the same global median reference.
    # Do not gather or cache a complete aligned vacuum volume to get one curve.
    common = np.ones(len(e), dtype=bool)
    shape = np.zeros(len(e))
    for k in _spectrum_tiles(a.shape):
        select = rows[k]
        if not np.any(select):
            continue
        part = np.asarray(a[k][select], dtype=np.float64)
        if align:
            part = align_energy(part, c[k][select], ref)
        finite = np.isfinite(part)
        common &= finite.all(axis=0)
        shape += np.sum(part, axis=0, where=finite)
    pooled_rows = int(np.count_nonzero(rows))
    shape /= pooled_rows
    shape[~common] = np.nan
    if not np.isfinite(shape).any() or np.nanmax(shape) <= 0:
        raise ValueError("真空输入没有共同正峰支持")
    shape /= np.nanmax(shape)
    if e[-1] < e[0]:
        e, shape = e[::-1], shape[::-1]
    return e, shape, dict(sample_id=pkt.sample_id, axes=list(pkt.axes), pooled_rows=pooled_rows, failed_peak_rows=failed,
                          aggregation="equal-weight mean after optional independent vacuum peak alignment, common measured support",
                          reference_q_matches_sample_verified=False, normalized_to="template peak; fitted A is count scale, not transmission")


def compute_vacuum(pkt, params, ctx):
    if pkt.meta.get("source_role") == "alignment_reference":
        raise ValueError("零峰绑定仅用于能量对齐，不参与背景扣除")
    primary, alternate, editor, notes = resolve_windows(pkt, params)
    mode = params.get("vacuum_mode", "direct")
    if mode not in ("direct", "voigt"):
        raise ValueError("未知真空模型")
    ref_id = params.get("ref_node_id")
    reference = ctx.get("node_packets", {}).get(ref_id) if ref_id else ctx.get("vacuum_packet")
    report = dict(configured=False, method="vacuum-" + mode, source=SOURCE, physical_acceptance=False,
                  primary_windows_mev=primary, alternate_windows_mev=alternate, independent_alternate=alternate is not None)
    if primary is None or reference is None:
        reason = editor.get("reason") if primary is None else "请导入真空零峰，或选择独立真空处理分支；绑定参考不用于拟合"
        reason = reason or "请在积分谱选择主拟合区间"
        return pkt.copy_with(series={}, meta={**pkt.meta, "unavailable": True, "toolbox_zlp": report, "window_editor": editor},
                             warnings=pkt.warnings + [reason])
    settings = _settings(params)
    te, ty, template_info = prepare_template(reference, params)
    fft = VacuumFFT(te, ty, settings["padding_factor"]) if mode == "voigt" else None
    e, factor = energy_mev(pkt)
    prepare = lambda windows: prepare_vacuum(e, windows, template_e=te, template_y=ty, mode=mode, settings=settings, fft=fft)
    npars = 4 if mode == "voigt" else 2
    axis = pkt.axes.index("E")
    moved = np.moveaxis(pkt.data, axis, -1)
    residual, main = _fit_spectra(moved, e, primary, alternate or primary, "vacuum", settings, prepare, npars)
    for kind in ("primary", "alternate"):
        for key in ("background", "background_valid", "fit_mask"):
            main[kind][key] = np.moveaxis(main[kind][key], -1, axis)
    main["window_delta"] = np.moveaxis(main["window_delta"], -1, axis)
    series, series_info = {}, {}
    warnings = list(pkt.warnings) + notes + _diagnostic_warnings(main, "数据 · ")
    for name, curve in pkt.series.items():
        if np.shape(curve) != e.shape:
            raise ValueError("附带谱与能轴不匹配，不能保留未扣除旧谱")
        series[name], series_info[name] = _fit_spectra(curve, e, primary, alternate or primary, "vacuum", settings, prepare, npars)
        warnings += _diagnostic_warnings(series_info[name], name + " · ")
    if fft:
        warnings.append("Voigt 使用端点延伸的 padded 周期 FFT；未知模板外贡献及 padding 敏感性未被物理验证，不当作额外实测真空")
    if template_info["pooled_rows"] > 1:
        warnings.append("真空采用所选输入的全域均值模板，未自动验证与样品相同 q/照明；可先在独立分支裁切/积分")
    if template_info["failed_peak_rows"]:
        warnings.append(f"真空有 {template_info['failed_peak_rows']} 条寻峰失败，已排除并保留诊断")
    if alternate is None:
        warnings.append("未指定独立替代窗；不能以零差值声称窗口稳健")
    warnings.append("真空额外常数底为明确固定值，非拟合自由常数，也不代表已测暗电流；净谱不自动视为声子")
    available = has_finite(residual)
    report.update(configured=True, version="vacuum-template-wls-v1", settings=settings,
                  parameter_order=["A_counts", "shift_meV"] + (["sigma_meV", "gamma_HWHM_meV"] if mode == "voigt" else []),
                  energy_to_mev=factor, arrays_axes=list(pkt.axes), fit_axes=[ax for ax in pkt.axes if ax != "E"],
                  main=main, series=series_info, raw_data=pkt.data, raw_series=dict(pkt.series),
                  template={**template_info, "node_id": ref_id, "dataset_key": params.get("vacuum_dataset_key", ""),
                            "energy_mev": te, "shape": ty, "fft": fft.info if fft else None},
                  interpretation="Signed candidate residual; finite measured-template support, no physical PSF acceptance")
    return pkt.copy_with(data=np.moveaxis(residual, -1, axis), background=main["primary"]["background"], series=series,
                         meta={**pkt.meta, "unavailable": not available, "window_editor": editor, "toolbox_zlp": report},
                         warnings=list(dict.fromkeys(warnings)), provenance=pkt.provenance + ["vacuum_" + mode + "_fixed_floor_wls"])
