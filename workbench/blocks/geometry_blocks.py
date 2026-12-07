"""[Category: Geometry] HAADF scanline row alignment, 2D shift, and 7-point ZLP energy alignment."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.large_arrays import alignment_output_dtype, reduce_array
from ..kernels.nan_lines import require_contiguous, trim_nan_lines
from ..kernels.npy_io import AxisCoord
from ..kernels.row_resampling import align_along_axis
from ..kernels.spatial import estimate_row_shifts_1d
from ..scratch_blocks.spatial_crop import companion_axes, transformed_meta
from ..kernels.spectral import align_energy, centers, mean_projection
from ..kernels import zlp_distribution as zdist
from ..packet import DataPacket
from ..plotting import make_image_figure, make_spectra_figure


def haadf_spatial_axes(pkt):
    if "y" in pkt.axes and "x" in pkt.axes:
        return ["y", "x"]
    axes = [ax for ax in pkt.axes if ax not in ("E", "t")]
    return axes[:2]


def haadf_align_axis(pkt: DataPacket, choice: Any) -> int:
    plane = haadf_spatial_axes(pkt)
    value = str(choice)
    legacy = {"dim1_fast": 1, "dim0_slow": 0, "0": 0, "1": 1}
    name = plane[legacy[value]] if value in legacy and len(plane) == 2 else value
    if len(plane) != 2 or name not in plane:
        raise ValueError(f"对齐轴须为两个命名空间轴之一，当前选择: {choice}")
    return pkt.axes.index(name)


def _compute_haadf_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    align_index = haadf_align_axis(pkt, params.get("align_dim", "dim1_fast"))
    plane = haadf_spatial_axes(pkt)
    require_contiguous(pkt, plane, "HAADF Align")
    align_axis = plane.index(pkt.axes[align_index])

    def warp(array, names, *, output_dtype=np.float64):
        indices = tuple(names.index(a) for a in plane)
        front = np.moveaxis(array, indices, (0, 1))
        result = align_along_axis(front, shifts, align_axis=align_axis, output_dtype=output_dtype)
        return np.moveaxis(result, (0, 1), indices)

    def guide_mean(array, names):
        moved = np.moveaxis(array, tuple(names.index(a) for a in plane), (0, 1))
        if moved.ndim == 2:
            return moved
        return reduce_array(moved, tuple(range(2, moved.ndim)))

    haadf_names = None
    if pkt.haadf is not None:
        haadf_names = companion_axes(pkt, pkt.haadf, 'HAADF')
        if not set(plane) <= set(haadf_names):
            raise ValueError('HAADF 与对齐平面网格不匹配')
        guide = guide_mean(pkt.haadf, haadf_names)
    else:
        guide = guide_mean(pkt.data, pkt.axes)
    work_guide = guide if align_axis == 1 else guide.T
    mode = params.get('ref_mode','median_profile')
    radius = int(params.get('max_shift',10))
    warnings = list(pkt.warnings)
    if params.get('retired_edge_mode'):
        warnings.append('旧配方使用的边界对齐已撤回，现按中位轮廓互相关重算；请复核。')
    if mode not in ('median_profile', 'neighbor_chain'):
        raise ValueError('HAADF Align 仅支持中位轮廓或相邻行互相关')
    shifts = estimate_row_shifts_1d(work_guide, max_shift=radius,
        reference_mode=mode, damping=float(params.get('damping', .85)))
    changed = bool(np.any(shifts))
    data = warp(pkt.data, pkt.axes, output_dtype=alignment_output_dtype(pkt.data)) if changed else pkt.data
    haadf = warp(pkt.haadf, haadf_names) if changed and haadf_names else pkt.haadf
    aligned_guide = guide_mean(haadf,haadf_names) if changed and haadf_names else (
        guide_mean(data,pkt.axes) if changed else guide)
    masks = dict(pkt.masks)
    for key, mask in (pkt.masks.items() if changed else ()):
        names = companion_axes(pkt,mask,f'掩膜 {key}')
        if set(plane) <= set(names):
            transformed = warp(mask, names)
            masks[key] = np.isfinite(transformed) & (transformed > .5)
        else:
            warnings.append(f"掩膜 {key} 网格不匹配，未作对齐；请复核。")
    background = pkt.background
    if background is not None:
        if background.shape != pkt.data.shape:
            raise ValueError("背景与 EELS 网格不匹配，不能同步对齐")
        if changed:
            background = warp(background, pkt.axes, output_dtype=alignment_output_dtype(background))
    meta = {**transformed_meta(pkt), "aligned_guide": aligned_guide, "row_shifts_px": shifts,
            "aligned_axis": pkt.axes[align_index], "aligned_axis_index": align_index,
            "aligned_plane_axes": plane, "guide_policy": "valid mean of companion frames; one shared spatial warp"}
    result = pkt.copy_with(data=data, haadf=haadf, series={},
        masks=masks, background=background, meta=meta, warnings=warnings,
        provenance=pkt.provenance + [f"haadf_align_{pkt.axes[align_index]}"])

    return trim_nan_lines(result, 'haadf_row_align', _ctx)


def _render_haadf_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    after = pkt.meta["aligned_guide"]
    shifts = pkt.meta["row_shifts_px"]
    axis = int(pkt.meta["aligned_axis_index"])
    axis_name = pkt.axes[axis]
    plane = pkt.meta.get("aligned_plane_axes", pkt.axes[:2])
    trace_axis = plane[1 - plane.index(axis_name)]
    row = min(max(0, int(params.get("inspect_row", 0))), after.shape[0] - 1)
    figs = [
        make_image_figure(
            after, slot_id="aligned_haadf_clean",
            title=f"HAADF Align · {axis_name}" if pkt.haadf is not None else f"EELS intensity Align · {axis_name}",
            x_vals=pkt.axis_values(plane[1]), y_vals=pkt.axis_values(plane[0]),
            x_label=pkt.axis_label(plane[1]), y_label=pkt.axis_label(plane[0]),
            cmap=str(params.get("cmap", "magma")), highlight_row=row,
            local_origin=pkt.haadf is not None or pkt.modality == 'HAADF',
        ),
        make_spectra_figure(
            pkt.axis_values(trace_axis), {f"Δ{axis_name}": shifts},
            slot_id="haadf_shift_trace", title=f"Shift trace · {axis_name}",
            e_label=pkt.axis_label(trace_axis), y_label_override=f"Δ{axis_name} (px)",
        ),
    ]
    metrics = {
        "对齐维度": axis_name, "最大校正量 (px)": round(float(np.nanmax(np.abs(shifts))), 3),
        "位移标准差 (px)": round(float(np.nanstd(shifts)), 3),
        "有效空间覆盖率": f"{100 * float(np.mean(np.isfinite(after))):.1f}%",
    }
    return figs, metrics, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


register_block(
    BlockDefinition(
        block_id="haadf_row_align",
        title="HAADF 对齐 (指定空间维度)",
        category="geometry",
        summary="利用同谱 HAADF 梯度互相关自动校正逐行扫描漂移/回扫抖动，并严格同步平移 EELS 数据立方体",
        produces_desc="保持原语义轴，同步更新 HAADF 与 EELS 空间对齐",
        requires_min_spatial_dims=2,
        params=[
            ParamSpec(
                name="align_dim",
                label="对齐维度选择",
                kind="select",
                tier="heavy",
                default="dim1_fast",
                options=[
                    {"value": "dim1_fast", "label": "维度 1 (横向快扫轴 x / q)"},
                    {"value": "dim0_slow", "label": "维度 0 (纵向慢扫轴 y / z)"},
                ],
            ),
            ParamSpec(
                name="max_shift",
                label="最大允许搜索位移 (px)",
                kind="slider",
                tier="heavy",
                default=10,
                min_val=1,
                max_val=25,
                step=1,
            ),
            ParamSpec(
                name="ref_mode",
                label="对齐参考策略",
                kind="select",
                tier="heavy",
                default="median_profile",
                options=[
                    {"value": "median_profile", "label": "全局中位轮廓拉直 (适合纵向界面/纳米柱)"},
                    {"value": "neighbor_chain", "label": "相邻行递推消抖 (保留自然斜率)"},
                ],
            ),
            ParamSpec(
                name="damping",
                label="相邻递推阻尼系数",
                kind="slider",
                tier="heavy",
                default=0.85,
                min_val=0.2,
                max_val=1.0,
                step=0.05,
            ),
            ParamSpec(
                name="inspect_row",
                label="检视扫描标尺行号 (实时)",
                kind="slider",
                tier="light",
                default=12,
                min_val=0,
                max_val=63,
                step=1,
            ),
            ParamSpec(
                name="cmap",
                label="预览色卡 (实时)",
                kind="select",
                tier="light",
                default="magma",
                options=[
                    {"value": "magma", "label": "Magma"},
                    {"value": "gray", "label": "Gray"},
                    {"value": "viridis", "label": "Viridis"},
                ],
            ),
        ],
        native_input=True, preserve_float32_output=True, compute_fn=_compute_haadf_align,
        render_fn=_render_haadf_align,
    )
)


# --- Block 2: 7-point Log-Quadratic ZLP / Elastic Peak Energy Alignment ---

def _compute_zlp_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    if params.get("ref_node_id"):
        from ..reference_align import bind_reference
        bound = bind_reference(pkt, params, _ctx)
        bound.meta["zlp_after_mean_spec"] = mean_projection(np.moveaxis(bound.data, bound.axes.index("E"), -1))
        return bound
    coord = pkt.coords.get("E")
    e_vals = pkt.axis_values("E")
    mode = params.get("alignment_mode", "local")
    if mode not in ("auto", "local", "binding"):
        raise ValueError("未知能量校准模式")
    if mode == "binding" or (mode == "auto" and coord is not None and coord.unit in ("eV", "meV") and not e_vals.min() <= 0 <= e_vals.max()):
        reason = "请选择零峰绑定参考；当前测量谱不直接寻零峰。也可明确切换为本谱寻峰。"
        return pkt.copy_with(series={}, meta={**pkt.meta, "unavailable": True}, warnings=pkt.warnings + [reason])
    n_ch = len(e_vals)
    frac_lo = float(params.get("search_lo_pct", 5.0)) / 100.0
    frac_hi = float(params.get("search_hi_pct", 45.0)) / 100.0
    lo_ch = max(3, int(round(frac_lo * n_ch)))
    hi_ch = min(n_ch - 3, max(lo_ch + 4, int(round(frac_hi * n_ch))))

    peak_method = str(params.get("peak_method", "log_quadratic"))
    if peak_method not in ("log_quadratic", "voigt_4d", "voigt_mle", "cross_correlation"):
        raise ValueError(f"未知寻峰算法: {peak_method}")

    e_axis = pkt.axes.index("E")
    spectra = np.moveaxis(pkt.data, e_axis, -1)
    if peak_method == "log_quadratic":
        peak_ch, good = centers(spectra, lo_ch, hi_ch)
    elif peak_method == "voigt_mle":
        flat = spectra.reshape(-1, n_ch)
        p_flat = np.full(len(flat), np.nan, dtype=np.float64)
        g_flat = np.zeros(len(flat), dtype=bool)
        for idx in range(len(flat)):
            fit = zdist.fit_zlp_voigt_1d(flat[idx], lo_ch, hi_ch)
            if fit is not None:
                p_flat[idx], g_flat[idx] = fit.center, True
        peak_ch, good = p_flat.reshape(spectra.shape[:-1]), g_flat.reshape(spectra.shape[:-1])
    elif peak_method == "voigt_4d":
        non_e = [ax for ax in pkt.axes if ax != "E"]
        if "q" in non_e and spectra.shape[non_e.index("q")] >= 4:
            q_pos = non_e.index("q")
            qe_front = np.moveaxis(spectra, q_pos, -2)
            lead_shape = qe_front.shape[:-2]
            nq = qe_front.shape[-2]
            qe_mean = mean_projection(qe_front, keep=2)
            smile_curve, _ = zdist.fit_q_smile_curve(qe_mean, lo_ch, hi_ch, poly_deg=2, bf_fraction=0.08)
            p_qe = np.full(lead_shape + (nq,), np.nan, dtype=np.float64)
            g_qe = np.zeros(lead_shape + (nq,), dtype=bool)
            for pos in np.ndindex(lead_shape):
                sl = qe_front[pos] - 0.0
                # Compensate smile before pooling bright-field q rows at this exposure
                if np.ptp(smile_curve) > 1e-6:
                    sl = align_energy(sl, smile_curve, 0.0)
                bf_tr, _, _ = zdist.pool_elastic_q(sl, lo_ch, hi_ch, bf_fraction=0.15)
                fit = zdist.fit_zlp_voigt_1d(bf_tr, lo_ch, hi_ch)
                if fit is not None:
                    finite_rows = np.isfinite(qe_front[pos][:, lo_ch:hi_ch]).sum(axis=-1) >= 5
                    p_qe[pos] = np.where(finite_rows, fit.center + smile_curve, np.nan)
                    g_qe[pos] = finite_rows
            peak_ch = np.moveaxis(p_qe, -1, q_pos)
            good = np.moveaxis(g_qe, -1, q_pos)
        else:
            flat = spectra.reshape(-1, n_ch)
            p_flat = np.full(len(flat), np.nan, dtype=np.float64)
            g_flat = np.zeros(len(flat), dtype=bool)
            for idx in range(len(flat)):
                fit = zdist.fit_zlp_voigt_1d(flat[idx], lo_ch, hi_ch)
                if fit is not None:
                    p_flat[idx], g_flat[idx] = fit.center, True
            peak_ch, good = p_flat.reshape(spectra.shape[:-1]), g_flat.reshape(spectra.shape[:-1])
    else:
        from ..kernels.spectral_ncc import match_windows
        mean_spec = mean_projection(spectra)
        ref_fit = zdist.fit_zlp_voigt_1d(mean_spec, lo_ch, hi_ch)
        anchor_c = ref_fit.center if ref_fit is not None else float(lo_ch + int(np.nanargmax(mean_spec[lo_ch:hi_ch])))
        flat = spectra.reshape(-1, n_ch)
        win_ref = np.broadcast_to(mean_spec[lo_ch:hi_ch], (len(flat), hi_ch - lo_ch))
        win_mov = flat[:, lo_ch:hi_ch]
        lags, _ = match_windows(win_ref, win_mov, limit=max(1, (hi_ch - lo_ch) // 2), min_channels=5, min_overlap=0.35, min_ncc=0.2, subchannel=True)
        good_f = np.isfinite(lags)
        peak_ch = np.where(good_f, anchor_c + lags, np.nan).reshape(spectra.shape[:-1])
        good = good_f.reshape(spectra.shape[:-1])
    if not np.any(good):
        raise ValueError("在当前搜索区间内未检测到信噪比达标的零损失峰/弹性峰，请调整搜索区间滑块")

    ref_ch = float(np.nanmedian(peak_ch[good]))
    fill_ch = np.where(good, peak_ch, ref_ch)
    aligned = np.moveaxis(align_energy(spectra, fill_ch, ref_ch, output_dtype=alignment_output_dtype(spectra)), -1, e_axis)
    background = pkt.background
    if background is not None:
        if background.shape != pkt.data.shape:
            raise ValueError("背景与 EELS 网格不匹配，不能同步校能")
        moved_bg = np.moveaxis(background, e_axis, -1)
        background = np.moveaxis(align_energy(moved_bg, fill_ch, ref_ch, output_dtype=alignment_output_dtype(moved_bg)), -1, e_axis)

    # Never mutate the upstream calibration (other branches still use it).
    new_coords = pkt.copy_with().coords
    new_coords.setdefault("E", AxisCoord(1.0, 0.0, "ch"))
    if bool(params.get("rezero_axis", True)):
        new_coords["E"].offset = -ref_ch * new_coords["E"].scale

    meta = dict(pkt.meta)
    meta["zlp_shift_eV"] = (peak_ch - ref_ch) * (new_coords["E"].scale if "E" in new_coords else 1.0)
    meta["zlp_good_fraction"] = float(np.mean(good))
    meta["zlp_axis_rezeroed"] = bool(params.get("rezero_axis", True))
    meta["zlp_valid"] = good.copy()
    meta["before_mean_spec"] = mean_projection(spectra)
    meta["zlp_after_mean_spec"] = mean_projection(np.moveaxis(aligned, e_axis, -1))
    warnings = list(pkt.warnings)
    if not np.all(good):
        warnings.append(f"ZLP Align：{int(np.size(good) - np.count_nonzero(good))} 条谱寻峰失败，未作局部位移校正，不能视为已归零；请调整寻峰窗。")

    series = dict(pkt.series)
    if series and np.ndim(peak_ch) > 0 and np.ptp(fill_ch) > 0:
        series = {}
        warnings.append("逐位置校能后原附带积分谱不能直接沿用，已移除；请在对齐后重新积分，原谱保留上游。")
    return pkt.copy_with(
        data=aligned, background=background, series=series,
        coords=new_coords,
        meta=meta,
        warnings=warnings,
        provenance=pkt.provenance + ["zlp_energy_align"],
    )


def _render_zlp_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    if pkt.meta.get("unavailable"):
        return [], {}, "needs_review", "; ".join(pkt.warnings)
    e_vals = pkt.axis_values("E")
    after_spec = pkt.meta["zlp_after_mean_spec"]

    zoom_width = float(params.get("zoom_halfwidth", 15.0))
    center_e = 0.0 if (e_vals[0] <= 0 <= e_vals[-1]) else float(e_vals[int(np.nanargmax(after_spec))])
    figs = []
    if "q" in pkt.axes:
        # Each (position, q) spectrum was aligned independently; average only other axes for display.
        qe = np.moveaxis(pkt.data, (pkt.axes.index("q"), pkt.axes.index("E")), (-2, -1))
        indices = np.flatnonzero(np.abs(e_vals - center_e) <= zoom_width)
        # Calibrated axes are affine: the zoom interval is a contiguous view,
        # including on a descending axis. Crop before reducing over positions.
        display = slice(indices[0], indices[-1] + 1) if len(indices) >= 2 else slice(None)
        eq_map = mean_projection(qe[..., display], keep=2)
        figs.append(make_image_figure(
            eq_map, slot_id="zlp_aligned_eq", export_name="EELS_投影", title=f"ZLP Align · q–E ({pkt.sample_id})",
            x_vals=e_vals[display], y_vals=pkt.axis_values("q"),
            x_label=pkt.axis_label("E"), y_label=pkt.axis_label("q"), norm_mode="asinh",
        ))
    figs.append(
        make_spectra_figure(
            e_vals,
            {"校准后 EELS": after_spec},
            slot_id="zlp_aligned_spectra",
            export_name="EELS_均谱",
            title=f"ZLP Align · EELS ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            e_range=(center_e - zoom_width, center_e + zoom_width),
        )
    )

    shift_map = pkt.meta.get("zlp_shift_eV")
    if isinstance(shift_map, np.ndarray) and shift_map.ndim == 2:
        figs.append(
            make_image_figure(
                shift_map,
                slot_id="zlp_shift_map",
                export_name="能量漂移",
                title="逐像素能量漂移分布 ΔE0",
                cmap="RdBu_r",
                x_vals=pkt.axis_values([axis for axis in pkt.axes if axis != "E"][1]),
                y_vals=pkt.axis_values([axis for axis in pkt.axes if axis != "E"][0]),
                x_label=pkt.axis_label([axis for axis in pkt.axes if axis != "E"][1]),
                y_label=pkt.axis_label([axis for axis in pkt.axes if axis != "E"][0]),
            )
        )

    ptp_shift = float(np.nanmax(shift_map) - np.nanmin(shift_map)) if shift_map is not None and np.any(np.isfinite(shift_map)) else 0.0
    metrics = {
        "有效寻峰像素占比": f"{100.0 * pkt.meta.get('zlp_good_fraction', 1.0):.1f}%",
        "能量漂移峰谷差": f"{ptp_shift:.4g} {pkt.coords['E'].unit if 'E' in pkt.coords else 'ch'}",
    }
    return figs, metrics, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


register_block(
    BlockDefinition(
        block_id="zlp_energy_align",
        title="ZLP Align",
        category="geometry",
        summary="EELS：零峰校准；含 q 轴的色散信号：逐位置、逐动量点独立寻峰并归零。七点对数二次寻峰 + 非循环插值，保持原维度；寻峰窗须包含零峰，失败谱会标记需复核。",
        produces_desc="消除逐位置能量漂移，保持原维度",
        requires_all_axes=["E"],
        params=[
            ParamSpec("alignment_mode", "校能模式", kind="select", default="auto", options=[
                {"value": "auto", "label": "含标尺零点时本谱寻峰，否则等待绑定"},
                {"value": "local", "label": "明确使用本谱寻峰"},
                {"value": "binding", "label": "仅使用绑定参考"}]),
            ParamSpec("peak_method", "寻峰与定心方法", kind="select", default="log_quadratic", options=[
                {"value": "log_quadratic", "label": "七点对数二次寻峰 (默认)"},
                {"value": "voigt_4d", "label": "Pseudo-Voigt 泊松最大似然 + 4D 解耦 (小会聚角推荐)"},
                {"value": "voigt_mle", "label": "逐谱 Pseudo-Voigt 泊松最大似然拟合"},
                {"value": "cross_correlation", "label": "局部谱带互相关 (备用)"}]),
            ParamSpec("ref_node_id", "零峰绑定参考 (可选)", kind="node_ref", default="", description="只借用参考零峰能量位置，不拟合/缩放其背景；默认空值为本谱寻峰。"),
            ParamSpec("binding_max_shift", "绑定空间搜索范围 (px)", kind="number", default=10, min_val=0, step=1, advanced=True),
            ParamSpec("binding_min_ncc", "绑定最低 HAADF 相关性", kind="number", default=.2, min_val=0, max_val=1, advanced=True),
            ParamSpec("reference_search_lo_pct", "参考寻峰起点 (%)", kind="number", default=0., min_val=0, max_val=100, advanced=True),
            ParamSpec("reference_search_hi_pct", "参考寻峰终点 (%)", kind="number", default=100., min_val=0, max_val=100, advanced=True),
            ParamSpec("search_lo_pct", "寻峰起点 (%)", kind="slider", tier="heavy", default=2.0, min_val=0.0, max_val=60.0, step=1.0),
            ParamSpec("search_hi_pct", "寻峰终点 (%)", kind="slider", tier="heavy", default=35.0, min_val=5.0, max_val=95.0, step=1.0),
            ParamSpec("rezero_axis", "零峰归零", kind="checkbox", tier="heavy", default=True),
            ParamSpec("zoom_halfwidth", "显示半宽", kind="slider", tier="light", default=18.0, min_val=1.0, max_val=200.0, step=1.0, description="仅改变显示范围；单位随 E 标尺，缺失标尺时为 ch。"),
        ],
        native_input=True, preserve_float32_output=True, compute_fn=_compute_zlp_align,
        render_fn=_render_zlp_align,
    )
)
