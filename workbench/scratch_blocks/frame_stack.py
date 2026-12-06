"""Frame-wise NCC registration and strict, synchronized accumulation along named t."""
from __future__ import annotations

import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..kernels.large_arrays import empty_output, reduce_array, tiles
from ..kernels.spatial import register_2d, register_monotone_x, sample_spatial
from ..packet import ValueStats
from ..plotting import make_image_figure, make_spectra_figure
from .spatial_crop import SPATIAL, companion_axes, integer, transformed_meta


X_DRIFT_LABELS = {"free": "不限", "right": "向右漂移", "left": "向左漂移"}


def _front(array, names, plane, frames):
    """View as t,y,x,payload; a line scan has one synthetic y pixel."""
    order = (["t"] if "t" in names else []) + plane + [a for a in names if a not in plane + ["t"]]
    front = np.transpose(array, [names.index(a) for a in order])
    if "t" not in names:
        front = np.broadcast_to(front, (frames,) + front.shape)
    if len(plane) == 1:
        front = front[:, None]
    return front, [a for a in order if a != "t"]


def _guide(frame):
    # Projection for registration only; q/E never disappear from scientific data.
    return reduce_array(frame, tuple(range(2, frame.ndim)), mode="sum_valid")


def _sample_tile(frame, key, dy, dx, mask=False):
    """Reuse strict bilinear sampling on bounded, NaN-padded source windows.

    Supplying geometric validity keeps E/q channel missingness independent;
    the kernel's default all-channel validity would discard entire spectra.
    """
    shape = tuple(s.stop - s.start for s in key)
    base = [int(np.floor(key[0].start + dy)), int(np.floor(key[1].start + dx))]
    window_shape = (shape[0] + 1, shape[1] + 1) + shape[2:]
    window = np.full(window_shape, np.nan, dtype=np.float64)
    starts = [max(0, b) for b in base]
    stops = [min(frame.shape[i], base[i] + window_shape[i]) for i in range(2)]
    if all(a < b for a, b in zip(starts, stops)):
        src = tuple(slice(a, b) for a, b in zip(starts, stops)) + key[2:]
        dst = tuple(slice(a - origin, b - origin) for a, b, origin in zip(starts, stops, base))
        window[dst] = frame[src]
    if mask:
        window[window == 0] = np.nan  # every contributing mask pixel must be true
    window[~np.isfinite(window)] = np.nan
    fy, fx = dy - np.floor(dy), dx - np.floor(dx)
    if fy == 0 and fx == 0:
        return window[:shape[0], :shape[1]]
    sampled, _ = sample_spatial(window, fy, fx, valid=np.ones(window_shape[:2], dtype=bool))
    return sampled[:shape[0], :shape[1]]


def _stack_array(array, names, plane, shifts, mode, mask=False, stats=None):
    front, order = _front(array, names, plane, len(shifts))
    out = empty_output(front.shape[1:], bool if mask else np.float64)
    # Only the t-collapsed result plus bounded tiles, never a full aligned cube.
    for key in tiles(out.shape):
        target = out[key]
        target.fill(True if mask else 0.)
        for frame, (dy, dx) in zip(front, shifts):
            sampled = _sample_tile(frame, key, dy, dx, mask)
            if mask:
                target &= np.isfinite(sampled)
            else:
                target += sampled  # strict common support, not variable-exposure nansum
        if not mask and mode == "mean":
            target /= len(shifts)
        if stats is not None:
            stats.add(target, int(np.count_nonzero(np.isfinite(target))))
    if len(plane) == 1:
        out = out[0]
    remaining = [a for a in names if a != "t"]
    return np.transpose(out, [order.index(a) for a in remaining])


def _number(params, key):
    spec = next(p for p in BLOCK_SPEC.params if p.name == key)
    lo, hi = spec.min_val, spec.max_val
    value = params[key]
    if isinstance(value, bool):
        raise ValueError(f"{key} 须为有限数值")
    try:
        value = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"{key} 须为有限数值") from None
    if not np.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"{key} 须在 {lo}–{hi} 范围内")
    return value


def _stack_packet(pkt, params, ctx):
    """Accumulate on the reference grid, before trimming the node's output."""
    params = {**BLOCK_SPEC.default_params(), **params}
    plane = [a for a in pkt.axes if a in SPATIAL]
    if "t" not in pkt.axes or len(plane) not in (1, 2) or pkt.data.ndim != len(pkt.axes) or not pkt.data.size:
        raise ValueError("叠谱需要命名 t 帧轴及一或两个空间轴 x/y/z；不把 q/E 当作空间匹配轴")
    from ..kernels.nan_lines import require_contiguous
    require_contiguous(pkt, plane, "叠谱")
    frames = pkt.data.shape[pkt.axes.index("t")]
    reference = integer(params["reference_frame"], "参考帧")
    if reference >= frames:
        raise ValueError(f"参考帧须在 0–{frames - 1} 范围内")
    mode = params["stack_mode"]
    if mode not in ("sum", "mean"):
        raise ValueError("叠谱仅支持 sum/mean")
    drift = params["x_drift_direction"]
    if drift not in ("free", "right", "left"):
        raise ValueError("原图 x 漂移方向须为不限、向右漂移或向左漂移")
    if drift != "free" and "x" not in plane:
        raise ValueError("叠谱的 x 漂移方向约束需要输入有命名 x 轴；无 x 轴时请选择不限")
    limit = integer(params["max_shift"], "最大搜索位移")
    radius = integer(params["highpass_radius"], "高通核半径", 1)
    min_ncc = _number(params, "min_ncc")
    overlap = _number(params, "min_overlap")
    refinement_radius = _number(params, "refinement_radius")
    refinement_step = _number(params, "refinement_step")

    # Resolve every companion before doing expensive work. A static HAADF cannot
    # supply per-frame drift or be fabricated into repeated measured counts.
    haadf_names = None
    if pkt.haadf is not None:
        haadf_names = companion_axes(pkt, pkt.haadf, "HAADF")
        if "t" not in haadf_names or any(a not in haadf_names for a in plane):
            raise ValueError("叠谱要求 HAADF 与 EELS 同网格且逐 t 帧对应；静态 HAADF 不能伪同步叠加")
    mask_names = {}
    for name, mask in pkt.masks.items():
        names = companion_axes(pkt, mask, f"掩膜 {name}")
        if any(a not in names for a in plane):
            raise ValueError(f"掩膜 {name} 与叠谱空间网格不匹配")
        mask_names[name] = names
    if pkt.background is not None and pkt.background.shape != pkt.data.shape:
        raise ValueError("背景与 EELS 网格不匹配，不能同步叠谱")

    guide_source = "HAADF" if pkt.haadf is not None else "EELS intensity" if "E" in pkt.axes else "image"
    guide_array, _ = _front(pkt.haadf if pkt.haadf is not None else pkt.data,
                            haadf_names if haadf_names is not None else pkt.axes, plane, frames)
    ref = _guide(guide_array[reference])
    if np.count_nonzero(np.isfinite(ref)) < 2:
        raise ValueError("参考帧没有足够的有效图像像素，不能进行互相关匹配")
    settings = dict(ry=limit if len(plane) == 2 else 0, rx=limit, highpass_radius=radius,
                    overlap_fraction=overlap, refinement_radius=refinement_radius,
                    refinement_step=refinement_step)
    guides, constrained = None, None
    if drift != "free" and frames > 1:
        guides = guide_array
        if guides.ndim > 3:
            # Reuse only the small 2D projections across the search passes.
            guides = empty_output((frames, *ref.shape))
            for i in range(frames):
                guides[i] = ref if i == reference else _guide(guide_array[i])
        transpose = len(plane) == 2 and plane[0] == "x"
        constrained = register_monotone_x(guides.swapaxes(1, 2) if transpose else guides,
                                          reference, 1 if drift == "right" else -1,
                                          min_ncc=min_ncc, **settings)
        if transpose:
            for report in constrained:
                report["sample_dy"], report["sample_dx"] = report["sample_dx"], report["sample_dy"]

    shifts = np.zeros((frames, 2), dtype=float)
    reports, warnings = [], list(pkt.warnings)
    common = np.isfinite(ref)
    for i in range(frames):
        moving = ref if i == reference else (guides[i] if guides is not None else _guide(guide_array[i]))
        if constrained is not None:
            report = constrained[i]
        elif i == reference:
            report = {"sample_dy": 0., "sample_dx": 0., "highpass_ncc": 1., "search_boundary": False}
        else:
            report = register_2d(ref, moving, **settings)
            if report["highpass_ncc"] <= -1 or report["highpass_ncc"] < min_ncc:
                raise ValueError(f"叠谱：第 {i} 帧互相关匹配失败或相关性不足 (NCC={report['highpass_ncc']:.3f})；未跳帧或直接累加，请检查图像/参考帧/搜索范围")
        if report["search_boundary"]:
            warnings.append(f"叠谱：第 {i} 帧配准触及搜索边界，需复核或增大最大位移。")
        shifts[i] = report["sample_dy"], report["sample_dx"]
        _, valid = sample_spatial(moving, *shifts[i])
        common &= valid
        reports.append({"frame": i, **report})
    if not common.any():
        raise ValueError("叠谱配准后没有所有帧共同的有效图像支持域")
    if frames == 1:
        warnings.append("叠谱：t 轴仅 1 帧，未执行帧间匹配，仅移除单帧 t 轴。")
    stats = ValueStats()
    data = _stack_array(pkt.data, pkt.axes, plane, shifts, mode, stats=stats)
    if not stats.finite:
        raise ValueError("叠谱后没有所有帧共同有效的科学信号；不能以零替代缺测")
    ctx["output_value_stats"] = stats
    haadf = None if pkt.haadf is None else _stack_array(pkt.haadf, haadf_names, plane, shifts, mode)
    masks = {name: _stack_array(mask, mask_names[name], plane, shifts, mode, mask=True)
             for name, mask in pkt.masks.items()}
    background = None if pkt.background is None else _stack_array(pkt.background, pkt.axes, plane, shifts, mode)
    remaining = [a for a in pkt.axes if a != "t"]
    meta = transformed_meta(pkt)
    for key in ("haadf_coordinates", "source_spatial_coordinates"):
        if key in meta:
            meta[key] = {a: value for a, value in meta[key].items() if a != "t"}
    meta["frame_stack"] = {"reference_frame": reference, "frame_values": pkt.axis_values("t"),
        "frame_label": pkt.axis_label("t"), "spatial_axes": plane, "guide_source": guide_source,
        "sample_shifts_px": shifts, "registration": reports, "mode": mode, "x_drift_direction": drift,
        "guide_common_fraction": float(common.mean()), "support_policy": "all_frames_per_channel",
        "sampling_convention": "output[y,x] = input_frame[y+sample_dy,x+sample_dx]"}
    coords = {a: c for a, c in pkt.copy_with().coords.items() if a != "t"}
    return pkt.copy_with(data=data, axes=remaining, coords=coords,
        kind="eels_4d" if "q" in remaining and "E" in remaining else "eels_cube" if "E" in remaining else "image_2d",
        haadf=haadf, masks=masks, background=background, series={}, meta=meta,
        warnings=list(dict.fromkeys(warnings)), provenance=pkt.provenance + [f"frame_stack_t_{mode}_reference_{reference}_strict_support"])

def compute(pkt, params, ctx):
    from ..kernels.nan_lines import trim_nan_lines
    return trim_nan_lines(_stack_packet(pkt, params, ctx), 'frame_stack', ctx)


def render(pkt, params, ctx):
    info = pkt.meta["frame_stack"]
    plane = info["spatial_axes"]
    names = companion_axes(pkt, pkt.haadf, "HAADF") if pkt.haadf is not None else pkt.axes
    front, _ = _front(pkt.haadf if pkt.haadf is not None else pkt.data, names, plane, 1)
    image = _guide(front[0])
    title = "叠谱 · " + ("求和" if info["mode"] == "sum" else "平均") + " · " + info["guide_source"]
    if len(plane) == 2:
        y, x = plane
        result = make_image_figure(image, slot_id="stacked_image", title=title,
            x_vals=pkt.axis_values(x), y_vals=pkt.axis_values(y),
            x_label=pkt.axis_label(x), y_label=pkt.axis_label(y), cmap=params.get("cmap", "magma"),
            local_origin=info['guide_source'] == 'HAADF' or pkt.modality == 'HAADF')
    else:
        result = make_spectra_figure(pkt.axis_values(plane[0]), {title: image[0]},
            slot_id="stacked_image", title=title, e_label=pkt.axis_label(plane[0]))
    shifts = info["sample_shifts_px"]
    curves = {f"采样 Δ{a} (px)": shifts[:, j] for a, j in zip(plane, (0, 1) if len(plane) == 2 else (1,))}
    trace = make_spectra_figure(info["frame_values"], curves, slot_id="frame_shift_trace",
        title="叠谱 · 帧间采样位移", e_label=info["frame_label"], y_label_override="采样位移 (px)")
    scores = [r["highpass_ncc"] for r in info["registration"] if r["frame"] != info["reference_frame"]]
    metrics = {"叠加帧数": len(shifts), "参考帧 (从 0 起)": info["reference_frame"],
        "匹配图像": info["guide_source"], "叠加方式": info["mode"],
        "原图 x 漂移方向": X_DRIFT_LABELS[info["x_drift_direction"]],
        "最大采样位移 (px)": float(np.abs(shifts).max()), "最低帧间 NCC": min(scores) if scores else None,
        "图像共同覆盖率": f"{100 * info['guide_common_fraction']:.1f}%", "输出轴": ", ".join(pkt.axes)}
    return [result, trace], metrics, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(
    block_id="frame_stack", title="叠谱", category="geometry",
    summary="沿命名 t 轴逐帧做归一化互相关平移配准，再同步求和（默认）或平均 HAADF、EELS 与背景，移除 t 轴，保留 E/q。优先使用逐帧同网格 HAADF；无 HAADF 时使用 EELS 强度投影。参考帧从 0 起编号；不循环、不补边，任一帧缺测的通道保留 NaN，掩膜取共同覆盖。低相关/无纹理/网格不匹配拒绝叠加，触及搜索边界提示复核。不校正能量漂移或非刚性畸变；附带旧积分谱/网格诊断需在叠谱后重算。",
    requires_all_axes=["t"], requires_any_axes=list(SPATIAL),
    produces_desc="移除 t 帧轴的已配准叠加数据包；同步 HAADF、背景与共同掩膜，保留 E/q 标尺",
    params=[
        ParamSpec("reference_frame", "参考帧 (从 0 起)", kind="number", default=0, min_val=0, step=1),
        ParamSpec("max_shift", "最大搜索位移 (px)", kind="number", default=10, min_val=0, step=1),
        ParamSpec("x_drift_direction", "原图 x 漂移方向", kind="select", default="free",
            options=[{"value": value, "label": label} for value, label in X_DRIFT_LABELS.items()],
            description="沿 t 帧序限制原图特征的 x 像素漂移，可停顿。向右时采样位移非递减，图像补偿与采样位移符号相反。"),
        ParamSpec("stack_mode", "叠加方式", kind="select", default="sum", options=[
            {"value": "sum", "label": "求和（累加计数）"}, {"value": "mean", "label": "平均（全部帧）"}]),
        ParamSpec("min_ncc", "最低匹配相关系数", kind="number", default=.2, min_val=-1, max_val=1, step=.05, advanced=True),
        ParamSpec("min_overlap", "最低有效重叠比例", kind="number", default=.5, min_val=.01, max_val=1, step=.05, advanced=True),
        ParamSpec("highpass_radius", "高通核半径 (px)", kind="number", default=2, min_val=1, step=1, advanced=True),
        ParamSpec("refinement_radius", "亚像素细搜半径 (px)", kind="number", default=.6, min_val=0, max_val=1, step=.1, advanced=True),
        ParamSpec("refinement_step", "亚像素细搜步长 (px)", kind="number", default=.1, min_val=.01, max_val=1, step=.01, advanced=True),
        ParamSpec("cmap", "色卡", kind="select", tier="light", default="magma", options=[
            {"value": "magma", "label": "Magma"}, {"value": "viridis", "label": "Viridis"}, {"value": "gray", "label": "Gray"}]),
    ], native_input=True, compute_fn=compute, render_fn=render,
)
