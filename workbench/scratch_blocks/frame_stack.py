"""Frame-wise NCC registration and strict, synchronized accumulation along named t."""
from __future__ import annotations

import numpy as np

from ..fit_jobs import fit_checkpoint

from ..block_spec import BlockDefinition, ParamSpec
from ..kernels.large_arrays import empty_output, reduce_array, tile_shape, tiles
from .. import spectral_registration as reg
from ..kernels.spatial import register_2d, register_monotone, sample_spatial
from ..packet import ValueStats
from ..plotting import make_image_figure, make_spectra_figure
from ..kernels.packet_grid import SPATIAL, companion_axes, integer, transformed_meta


X_DRIFT_LABELS = {"free": "不限", "right": "向右漂移", "left": "向左漂移"}
Y_DRIFT_LABELS = {"free": "不限", "up": "向上漂移", "down": "向下漂移"}
_DRIFT_SIGN = {"free": 0, "right": 1, "left": -1, "up": -1, "down": 1}
SPATIAL_ALIGN_LABELS = {
    "both": "双向平移 (x + y)",
    "x": "仅 x 方向平移 (固定 y=0，纵向超晶格/界面)",
    "y": "仅 y 方向平移 (固定 x=0，横向条纹/层状)",
    "none": "不平移空间网格 (固定 dx=0, dy=0)",
}


def _collapse_locked_axis(guide_2d: np.ndarray, collapse_axis: int) -> np.ndarray:
    """Collapse the translation-invariant spatial axis into a high-SNR 1D profile."""
    prof = reduce_array(guide_2d, (collapse_axis,), mode="nanmean")
    return prof[None, :] if collapse_axis == 0 else prof[:, None]


def _front(array, names, plane, frames):
    """View as t,y,x,payload; a line scan has one synthetic y pixel."""
    payload = [a for a in names if a not in plane + ["t", "E"]]
    order = (["t"] if "t" in names else []) + plane + payload + (["E"] if "E" in names else [])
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
    """Constant translation: add contiguous source slices, not a padded cube/gather."""
    shape = tuple(s.stop - s.start for s in key)
    out = np.full(shape, np.nan)
    oy, ox = int(np.floor(dy)), int(np.floor(dx))
    fy, fx = dy-oy, dx-ox
    weighted = [(oy+y, ox+x, wy*wx) for y, wy in enumerate((1-fy, fy))
                for x, wx in enumerate((1-fx, fx)) if wy*wx > 1e-10]
    ys = max(key[0].start, -min(y for y,x,w in weighted))
    ye = min(key[0].stop, frame.shape[0]-max(y for y,x,w in weighted))
    xs = max(key[1].start, -min(x for y,x,w in weighted))
    xe = min(key[1].stop, frame.shape[1]-max(x for y,x,w in weighted))
    if ys >= ye or xs >= xe:
        return out
    target = out[ys-key[0].start:ye-key[0].start, xs-key[1].start:xe-key[1].start]
    for i, (y,x,w) in enumerate(weighted):
        part = frame[(slice(ys+y,ye+y), slice(xs+x,xe+x)) + key[2:]]
        if mask:
            if not i:
                target.fill(1.)
            target[(part == 0) | ~np.isfinite(part)] = np.nan
        elif not i:
            np.multiply(part, w, out=target, dtype=np.float64)
        else:
            target += np.multiply(part, w, dtype=np.float64)
    target[~np.isfinite(target)] = np.nan
    return out


def _stack_array(array, names, plane, shifts, mode, mask=False, stats=None, q_shifts=None):
    front, order = _front(array, names, plane, len(shifts))
    out = empty_output(front.shape[1:], bool if mask else np.float64)
    # Only the t-collapsed result plus bounded tiles, never a full aligned cube.
    steps = tile_shape(out.shape)
    if q_shifts is not None:
        steps = steps[:-1] + (out.shape[-1],)
    for key in tiles(out.shape, steps):
        target = out[key]
        target.fill(True if mask else 0.)
        for i, (dy, dx) in enumerate(shifts):
            fit_checkpoint()
            sampled = _sample_tile(front[i], key, dy, dx, mask)
            if q_shifts is not None:
                sampled = reg.sample_q(sampled[..., None], q_shifts[(i,) + key[:2]])[..., 0]
            if mask:
                target &= np.isfinite(sampled)
            else:
                target += sampled  # strict common support, not variable-exposure nansum
        if not mask and mode == "mean":
            target /= len(shifts)
        if stats is not None:
            stats.add(target, int(np.count_nonzero(np.isfinite(target))))
    return _restore_axes(out, names, plane, order)


def _restore_axes(out, names, plane, order):
    if len(plane) == 1:
        out = out[0]
    return np.transpose(out, [order.index(a) for a in names if a != "t"])


def _stack_zlp(pkt, plane, shifts, common, reference, mode, settings, stats, keep_q_shifts):
    """Stack local spectrum pairs on the reference frame's spatial AND energy grid."""
    ncc = settings['ncc']
    band_lo, band_hi = None, None
    shared = np.zeros(len(shifts), dtype=np.int64)
    track_q = settings['q_status'] == 'bidirectional'
    if track_q and set(pkt.axes) - set(plane + ['t', 'q', 'E']):
        raise ValueError("q 浮动配准仅支持命名空间轴及 t/q/E")
    front, order = _front(pkt.data, pkt.axes, plane, len(shifts))
    bg = None if pkt.background is None else _front(pkt.background, pkt.axes, plane, len(shifts))[0]
    out = empty_output(front.shape[1:])
    bg_out = None if bg is None else empty_output(out.shape)
    # Only full spectra in each tile; no frame-sized spectrum/shift copies.
    whole = 2 if settings['has_q'] else 1
    steps = tile_shape(out.shape)[:-whole] + out.shape[-whole:]
    q_field = empty_output((len(shifts), *common.shape)) if track_q and keep_q_shifts else None
    if q_field is not None:
        q_field[reference] = 0.
    q_min, q_max = np.full(len(shifts), np.nan), np.full(len(shifts), np.nan)
    q_min[reference] = q_max[reference] = 0.
    valid = np.zeros(len(shifts), dtype=np.int64)
    in_q_bounds = np.zeros(len(shifts), dtype=np.int64)
    shift_sums = np.zeros(len(shifts))
    maximum = np.zeros(len(shifts))
    lowest_ncc = np.full(len(shifts), np.nan)
    attempted = 0
    for key in tiles(out.shape, steps):
        ref = front[reference][key]
        overlap = common[key[:2]].reshape(ref.shape[:2] + (1,) * (ref.ndim - 3))
        tile_attempted = int(np.count_nonzero(np.broadcast_to(overlap, ref.shape[:-1])))
        attempted += tile_attempted
        if not overlap.any():
            out[key] = np.nan
            if bg is not None:
                bg_out[key] = np.nan
            if q_field is not None:
                q_field[(slice(None),) + key[:2]] = np.nan
            stats.add(out[key], 0)
            continue
        in_q_bounds[reference] += tile_attempted
        ref_match = reg.reference(ref, settings, overlap)
        for lo, trace, *_ in ref_match.groups.values():
            band_lo = lo if band_lo is None else min(band_lo, lo)
            band_hi = max(band_hi or 0, lo+len(trace))
        valid[reference] += ref_match.use.sum()
        target = out[key]
        target[:] = np.where(np.isfinite(ref), ref, np.nan)
        if bg is not None:
            ref_bg = bg[reference][key]
            bg_out[key] = np.where(np.isfinite(ref_bg), ref_bg, np.nan)
        for i, (dy, dx) in enumerate(shifts):
            fit_checkpoint()
            if i == reference:
                continue
            moving = _sample_tile(front[i], key, dy, dx)
            dq, delta, scores, inherited = reg.match(ref_match, moving, settings)
            shared[i] += inherited
            if dq is not None:
                in_q_bounds[i] += reg.inbounds_q_rows(dq, common[key[:2]], ref.shape[-2])
                if q_field is not None:
                    q_field[(i,) + key[:2]] = dq
                measured = dq[np.isfinite(dq)]
                if measured.size:
                    q_min[i] = np.fmin(q_min[i], measured.min())
                    q_max[i] = np.fmax(q_max[i], measured.max())
            else:
                in_q_bounds[i] += tile_attempted
            good = delta[np.isfinite(delta)]
            if good.size:
                valid[i] += good.size
                shift_sums[i] += good.sum()
                maximum[i] = max(maximum[i], np.abs(good).max())
                lowest_ncc[i] = np.fmin(lowest_ncc[i], scores.min())
            target += reg.apply(moving, dq, delta)
            if bg is not None:
                bg_out[key] += reg.apply(_sample_tile(bg[i], key, dy, dx), dq, delta)
        if mode == "mean":
            target /= len(shifts)
            if bg is not None:
                bg_out[key] /= len(shifts)
        stats.add(target, int(np.count_nonzero(np.isfinite(target))))
    method_id = "voigt_poisson_mle_4d" if settings.get("method", "voigt_mle") == "voigt_mle" else "located_zlp_band_ncc"
    info = {"method": method_id, "zlp_method": settings.get("method", "voigt_mle"),
            "q_mode": settings.get("q_mode", "shared"), "ncc_settings": ncc, "band_settings": settings,
            "reference_band_extent_ch": [band_lo, band_hi], "shared_position_shift_per_frame": shared.tolist(),
            "min_accepted_ncc_per_frame": [float(s) if np.isfinite(s) else None for s in lowest_ncc],
            "q_status": settings['q_status'], "q_limit": settings['q_limit'],
            "q_range_per_frame": [[float(a), float(b)] if np.isfinite(a) else None for a,b in zip(q_min,q_max)] if track_q else [],
            "max_allowed_ch": ncc['limit'], "overlap_spectra_per_frame": int(attempted),
            "in_q_bounds_per_frame": in_q_bounds.tolist(),
            "valid_per_frame": valid.tolist(), "mean_sample_shift_ch": [s / n if n else None for s, n in zip(shift_sums, valid)],
            "max_abs_sample_shift_ch": float(maximum.max())}
    return (_restore_axes(out, pkt.axes, plane, order),
            None if bg_out is None else _restore_axes(bg_out, pkt.axes, plane, order), info, q_field)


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
    if not isinstance(params["align_zlp"], (bool, np.bool_)):
        raise ValueError("帧间 ZLP 匹配开关须为布尔值")
    spatial_align = str(params.get("spatial_align_axes", "both"))
    if spatial_align not in SPATIAL_ALIGN_LABELS:
        raise ValueError("空间配准方向须为双向、仅 x、仅 y 或不平移")
    if spatial_align == "x" and "x" not in plane and not (len(plane) == 1 and plane[0] == "z"):
        raise ValueError("仅 x 方向空间配准需要输入包含命名 x 轴")
    if spatial_align == "y" and "y" not in plane:
        raise ValueError("仅 y 方向空间配准需要输入包含命名 y 轴")
    drift_signs = {}
    for axis, labels in (("x", X_DRIFT_LABELS), ("y", Y_DRIFT_LABELS)):
        drift = params[f"{axis}_drift_direction"]
        if drift not in tuple(labels):
            raise ValueError(f"原图 {axis} 漂移方向须为{'、'.join(labels.values())}")
        if drift != "free" and axis not in plane:
            raise ValueError(f"叠谱的 {axis} 漂移方向约束需要输入有命名 {axis} 轴；无该轴时请选择不限")
        if drift != "free" and spatial_align not in ("both", axis):
            raise ValueError(f"固定 {axis}=0 时不能施加 {axis} 单向漂移搜索；请将原图 {axis} 漂移方向设为不限或启用该轴平移")
        drift_signs[axis] = _DRIFT_SIGN[drift]
    limit = integer(params["max_shift"], "最大搜索位移", -1)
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

    zlp_settings = reg.settings(pkt, params) if frames > 1 and "E" in pkt.axes and params["align_zlp"] else None
    guide_source = "HAADF" if pkt.haadf is not None else "EELS intensity" if "E" in pkt.axes else "image"
    guide_array, _ = _front(pkt.haadf if pkt.haadf is not None else pkt.data,
                            haadf_names if haadf_names is not None else pkt.axes, plane, frames)
    ref = _guide(guide_array[reference])
    if np.count_nonzero(np.isfinite(ref)) < 2:
        raise ValueError("参考帧没有足够的有效图像像素，不能进行互相关匹配")
    # Bound integer and subpixel shifts by half the length of each input axis.
    # The synthetic line-scan axis has length one, so its bound is zero.
    ry, rx = (n // 2 if limit == -1 else min(limit, n // 2) for n in ref.shape)
    collapse_axis = None
    if spatial_align == "none":
        ry = rx = 0
    elif len(plane) == 2 and spatial_align in ("x", "y"):
        if plane[0] == spatial_align:
            rx = 0
            collapse_axis = 1
        else:
            ry = 0
            collapse_axis = 0
    settings = dict(ry=ry, rx=rx, highpass_radius=radius,
                    overlap_fraction=overlap, refinement_radius=refinement_radius,
                    refinement_step=refinement_step)

    ref_reg = _collapse_locked_axis(ref, collapse_axis) if collapse_axis is not None else ref
    use_collapsed = collapse_axis is not None and np.count_nonzero(np.isfinite(ref_reg)) >= 2 and float(np.nanstd(ref_reg)) > 0.0
    if not use_collapsed:
        ref_reg = ref

    grid_axes = plane if len(plane) == 2 else [None, plane[0]]
    directions = tuple(drift_signs.get(a, 0) for a in grid_axes)
    guides, constrained = None, None
    if any(directions) and frames > 1:
        guides = guide_array
        if guides.ndim > 3:
            # Reuse only the small 2D projections across the search passes.
            guides = empty_output((frames, *ref.shape))
            for i in range(frames):
                fit_checkpoint()
                guides[i] = ref if i == reference else _guide(guide_array[i])
        reg_guides = (np.stack([_collapse_locked_axis(guides[i], collapse_axis) for i in range(frames)])
                      if use_collapsed else guides)
        try:
            constrained = register_monotone(reg_guides, reference, directions, min_ncc=min_ncc, **settings)
        except ValueError:
            if not use_collapsed:
                raise
            constrained = register_monotone(guides, reference, directions, min_ncc=min_ncc, **settings)

    shifts = np.zeros((frames, 2), dtype=float)
    reports, warnings = [], list(pkt.warnings)
    common = np.isfinite(ref)
    for i in range(frames):
        fit_checkpoint()
        moving = ref if i == reference else (guides[i] if guides is not None else _guide(guide_array[i]))
        if spatial_align == "none":
            report = {"sample_dy": 0., "sample_dx": 0., "highpass_ncc": 1. if i == reference else np.nan, "search_boundary": False}
        elif constrained is not None:
            report = constrained[i]
        elif i == reference:
            report = {"sample_dy": 0., "sample_dx": 0., "highpass_ncc": 1., "search_boundary": False}
        else:
            mov_reg = _collapse_locked_axis(moving, collapse_axis) if use_collapsed else moving
            report = register_2d(ref_reg, mov_reg, **settings)
            if use_collapsed and (report["highpass_ncc"] <= -1 or report["highpass_ncc"] < min_ncc):
                alt = register_2d(ref, moving, **settings)
                if alt["highpass_ncc"] > report["highpass_ncc"]:
                    report = alt
            if report["highpass_ncc"] <= -1 or report["highpass_ncc"] < min_ncc:
                raise ValueError(f"叠谱：第 {i} 帧互相关匹配失败或相关性不足 (NCC={report['highpass_ncc']:.3f})；未跳帧或直接累加，请检查图像/参考帧/搜索范围")
        if report["search_boundary"]:
            warnings.append(f"叠谱：第 {i} 帧配准触及搜索边界，请复核位移轨迹与搜索范围。")
        shifts[i] = report["sample_dy"], report["sample_dx"]
        _, valid = sample_spatial(moving, *shifts[i])
        common &= valid
        reports.append({"frame": i, **report})
    if not common.any():
        raise ValueError("叠谱配准后没有所有帧共同的有效图像支持域")
    if frames == 1:
        warnings.append("叠谱：t 轴仅 1 帧，未执行帧间匹配，仅移除单帧 t 轴。")
    stats = ValueStats()
    zlp_info = q_field = None
    if zlp_settings is not None:
        keep_q = any('q' in ns for ns in [haadf_names or [], *mask_names.values()])
        data, background, zlp_info, q_field = _stack_zlp(pkt, plane, shifts, common, reference, mode, zlp_settings, stats, keep_q)
        if zlp_info['q_status'] == 'too_short':
            warnings.append("叠谱：q 轴不足 4 个通道，无法辨认双向位移；仅做 E 配准，q 未校正。")
        if not stats.finite:
            raise ValueError("叠谱：ZLP 匹配后没有共同有效的科学信号，请复核 ZLP 配准窗、信噪比、有效重叠或切换备用互相关；未退回未校正叠加。")
        if any(v < b for v, b in zip(zlp_info["valid_per_frame"], zlp_info["in_q_bounds_per_frame"])):
            warnings.append("叠谱：共同空间内部分 ZLP 谱对配准失败（支持不足、低信噪比/低相关、歧义或能移超限），对应位置/q 的叠谱保留 NaN。")
    else:
        data = _stack_array(pkt.data, pkt.axes, plane, shifts, mode, stats=stats)
        background = None if pkt.background is None else _stack_array(pkt.background, pkt.axes, plane, shifts, mode)
        if not stats.finite:
            raise ValueError("叠谱后没有所有帧共同有效的科学信号；不能以零替代缺测")
    ctx["output_value_stats"] = stats
    haadf = None if pkt.haadf is None else _stack_array(pkt.haadf, haadf_names, plane, shifts, mode,
                                                         q_shifts=q_field if 'q' in haadf_names else None)
    masks = {name: _stack_array(mask, mask_names[name], plane, shifts, mode, mask=True,
                                q_shifts=q_field if 'q' in mask_names[name] else None)
             for name, mask in pkt.masks.items()}
    remaining = [a for a in pkt.axes if a != "t"]
    meta = transformed_meta(pkt)
    for key in ("haadf_coordinates", "source_spatial_coordinates"):
        if key in meta:
            meta[key] = {a: value for a, value in meta[key].items() if a != "t"}
    meta["frame_stack"] = {"reference_frame": reference, "frame_values": pkt.axis_values("t"),
        "frame_label": pkt.axis_label("t"), "spatial_axes": plane, "spatial_align_axes": spatial_align,
        "guide_source": guide_source,
        "sample_shifts_px": shifts, "registration": reports, "mode": mode,
        "x_drift_direction": params["x_drift_direction"], "y_drift_direction": params["y_drift_direction"],
        "max_allowed_spatial_px": None if limit == -1 else limit,
        "max_allowed_spatial_px_by_axis": {a: cap for a, cap in zip(grid_axes, (ry, rx)) if a is not None},
        "zlp_alignment": zlp_info, "guide_common_fraction": float(common.mean()), "support_policy": "all_frames_per_channel",
        "sampling_convention": "output[y,x] = input_frame[y+sample_dy,x+sample_dx]"}
    coords = {a: c for a, c in pkt.copy_with().coords.items() if a != "t"}
    zlp_step = ("frame_stack_local_zlp_voigt_mle" if zlp_info and zlp_info["method"] == "voigt_poisson_mle_4d"
                else "frame_stack_local_zlp_ncc")
    steps = ([zlp_step] if zlp_info else []) + [f"frame_stack_t_{mode}_reference_{reference}_strict_support"]
    return pkt.copy_with(data=data, axes=remaining, coords=coords,
        kind="eels_4d" if "q" in remaining and "E" in remaining else "eels_cube" if "E" in remaining else "image_2d",
        haadf=haadf, masks=masks, background=background, series={}, meta=meta,
        warnings=list(dict.fromkeys(warnings)), provenance=pkt.provenance + steps)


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
    export_name = "HAADF_导引图" if info["guide_source"] == "HAADF" else "EELS_投影"
    if len(plane) == 2:
        y, x = plane
        result = make_image_figure(image, slot_id="stacked_image", title=title, export_name=export_name,
            x_vals=pkt.axis_values(x), y_vals=pkt.axis_values(y),
            x_label=pkt.axis_label(x), y_label=pkt.axis_label(y), cmap=params.get("cmap", "magma"),
            local_origin=info['guide_source'] == 'HAADF' or pkt.modality == 'HAADF')
    else:
        result = make_spectra_figure(pkt.axis_values(plane[0]), {title: image[0]},
            slot_id="stacked_image", title=title, export_name=export_name, e_label=pkt.axis_label(plane[0]))
    shifts = info["sample_shifts_px"]
    curves = {f"采样 Δ{a} (px)": shifts[:, j] for a, j in zip(plane, (0, 1) if len(plane) == 2 else (1,))}
    trace = make_spectra_figure(info["frame_values"], curves, slot_id="frame_shift_trace",
        title="叠谱 · 帧间采样位移", export_name="帧间位移", e_label=info["frame_label"], y_label_override="采样位移 (px)")
    scores = [r["highpass_ncc"] for r in info["registration"]
              if r["frame"] != info["reference_frame"] and np.isfinite(r["highpass_ncc"])]
    metrics = {"叠加帧数": len(shifts), "参考帧 (从 0 起)": info["reference_frame"],
        "匹配图像": info["guide_source"], "空间配准方向": SPATIAL_ALIGN_LABELS[info.get("spatial_align_axes", "both")],
        "叠加方式": info["mode"],
        "原图 x 漂移方向": X_DRIFT_LABELS[info["x_drift_direction"]],
        "原图 y 漂移方向": Y_DRIFT_LABELS[info["y_drift_direction"]],
        "各轴搜索上限 (px)": "，".join(f"{axis}: {cap}" for axis, cap in info["max_allowed_spatial_px_by_axis"].items()),
        "最大采样位移 (px)": float(np.abs(shifts).max()), "最低帧间 NCC": min(scores) if scores else None,
        "图像共同覆盖率": f"{100 * info['guide_common_fraction']:.1f}%", "输出轴": ", ".join(pkt.axes)}
    zlp = info["zlp_alignment"]
    if zlp:
        metrics["q 浮动配准"] = zlp["q_status"]
        ranges = [r for r in zlp['q_range_per_frame'] if r is not None]
        if ranges:
            metrics["q 采样位移范围 (ch)"] = f"{min(r[0] for r in ranges):.3g} … {max(r[1] for r in ranges):.3g}"
        is_voigt = zlp.get("method") == "voigt_poisson_mle_4d"
        metrics["ZLP 匹配"] = "Pseudo-Voigt 泊松最大似然 + 4D 解耦" if is_voigt else "自动定位 ZLP 带 + 局部互相关 (备用)"
        qual_vals = [s for s in zlp["min_accepted_ncc_per_frame"] if s is not None]
        if qual_vals:
            metrics["最低有效拟合优度 R²" if is_voigt else "最低有效谱对 NCC"] = min(qual_vals)
        metrics["最大 ZLP 相对能移 (ch)"] = zlp["max_abs_sample_shift_ch"]
        metrics["共用位置能移的弱 q 谱数"] = sum(zlp.get('shared_position_shift_per_frame', []))
        metrics["最低逐帧 ZLP 有效率"] = f"{min(zlp['valid_per_frame']) / zlp['overlap_spectra_per_frame']:.1%}"
    return [result, trace], metrics, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(
    block_id="frame_stack", title="叠谱", category="geometry",
    summary="沿命名 t 轴逐帧刚性空间平移配准后，默认用亮场聚合 + Pseudo-Voigt 泊松最大似然分布定心（自动掩膜过曝平顶）跨动量 q 解耦校准帧间 ZLP 能移并叠加 HAADF、EELS 与背景；保留局部 ZLP 带互相关作为备用方法。移除 t 轴，保留 E/q。任一帧缺测通道保留 NaN，掩膜取共同覆盖；不对能轴归零，不校正非刚性空间畸变。",
    requires_all_axes=["t"], requires_any_axes=list(SPATIAL),
    produces_desc="移除 t 帧轴的已配准叠加数据包；同步 HAADF、背景与共同掩膜，保留 E/q 标尺",
    params=[
        ParamSpec("reference_frame", "参考帧 (从 0 起)", kind="number", default=0, min_val=0, step=1),
        ParamSpec("spatial_align_axes", "空间配准方向", kind="select", default="both",
            options=[{"value": value, "label": label} for value, label in SPATIAL_ALIGN_LABELS.items()],
            description="纵向超晶格/竖直界面（y 方向无明显衬度）请选择“仅 x 方向平移”，将沿 y 求均值轮廓做高信噪比一维配准并锁定 dy=0。"),
        ParamSpec("max_shift", "最大搜索位移 (px；−1 自动)", kind="number", default=-1, min_val=-1, step=1,
            description="自动：各轴分别取输入像素数的一半（向下取整）。非负值只可缩小各轴搜索上限；0 表示固定。"),
        ParamSpec("x_drift_direction", "原图 x 漂移方向", kind="select", default="free",
            options=[{"value": value, "label": label} for value, label in X_DRIFT_LABELS.items()],
            description="沿 t 帧序限制原图特征的 x 像素漂移，可停顿。向右时采样位移非递减，图像补偿与采样位移符号相反。"),
        ParamSpec("y_drift_direction", "原图 y 漂移方向", kind="select", default="free",
            options=[{"value": value, "label": label} for value, label in Y_DRIFT_LABELS.items()],
            description="沿 t 帧序限制原图特征的 y 像素漂移，可与 x 同时限制。向上朝较小行索引，向下朝较大行索引；允许停顿。"),
        ParamSpec("stack_mode", "叠加方式", kind="select", default="sum", options=[
            {"value": "sum", "label": "求和（累加计数）"}, {"value": "mean", "label": "平均（全部帧）"}]),
        ParamSpec("align_zlp", "叠加前匹配帧间 ZLP", kind="checkbox", default=True,
            description="空间配对后校准帧间 ZLP 能移：默认用 Pseudo-Voigt 泊松最大似然 + 4D 亮场解耦，可选互相关备用方法。无零峰谱可关闭。"),
        *reg.registration_params(),
        ParamSpec("min_ncc", "最低匹配相关系数", kind="number", default=.2, min_val=-1, max_val=1, step=.05, advanced=True),
        ParamSpec("min_overlap", "最低有效重叠比例", kind="number", default=.5, min_val=.01, max_val=1, step=.05, advanced=True),
        ParamSpec("highpass_radius", "高通核半径 (px)", kind="number", default=2, min_val=1, step=1, advanced=True),
        ParamSpec("refinement_radius", "亚像素细搜半径 (px)", kind="number", default=.6, min_val=0, max_val=1, step=.1, advanced=True),
        ParamSpec("refinement_step", "亚像素细搜步长 (px)", kind="number", default=.1, min_val=.01, max_val=1, step=.01, advanced=True),
        ParamSpec("cmap", "色卡", kind="select", tier="light", default="magma", options=[
            {"value": "magma", "label": "Magma"}, {"value": "viridis", "label": "Viridis"}, {"value": "gray", "label": "Gray"}]),
    ], native_input=True, compute_fn=compute, render_fn=render,
)
