"""[Category: Geometry] HAADF scanline row alignment, 2D shift, and 7-point ZLP energy alignment."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.row_resampling import align_along_axis
from ..kernels.spatial import estimate_row_shifts_1d
from ..kernels.spectral import align_energy, centers
from ..packet import DataPacket
from ..plotting import make_comparison_image_figure, make_image_figure, make_spectra_figure


def _compute_haadf_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    axis_choice = str(params.get("align_dim", "dim1_fast"))
    max_shift = int(params.get("max_shift", 10))
    damping = float(params.get("damping", 0.85))
    ref_mode = str(params.get("ref_mode", "median_profile"))

    # Use paired HAADF if available, otherwise total EELS intensity image
    if pkt.haadf is not None and pkt.haadf.ndim == 2:
        guide = pkt.haadf
    elif pkt.data.ndim >= 3:
        guide = np.nanmean(pkt.data, axis=-1)
    else:
        raise ValueError("HAADF 对齐需要二维空间网格或配对 HAADF 图像")

    align_axis = 1 if axis_choice == "dim1_fast" else 0
    work_guide = guide if align_axis == 1 else guide.T
    shifts = estimate_row_shifts_1d(work_guide, max_shift=max_shift, reference_mode=ref_mode, damping=damping)

    aligned_haadf = align_along_axis(guide, shifts, align_axis=align_axis) if guide is not None else None
    aligned_data = pkt.data
    if pkt.data.ndim == 3 and pkt.data.shape[:2] == guide.shape:
        aligned_data = align_along_axis(pkt.data, shifts, align_axis=align_axis)
    elif pkt.data.ndim == 4 and pkt.data.shape[:2] == guide.shape:
        # 4D cube (y, x, q, E): reshape (y, x, q*E), warp, restore
        ny, nx, nq, ne = pkt.data.shape
        flat3 = pkt.data.reshape(ny, nx, nq * ne)
        aligned_data = align_along_axis(flat3, shifts, align_axis=align_axis).reshape(ny, nx, nq, ne)

    new_masks = {
        k: (align_along_axis(m.astype(float), shifts, align_axis=align_axis) > 0.5)
        for k, m in pkt.masks.items()
        if m.shape == guide.shape
    }
    meta = dict(pkt.meta)
    meta["before_haadf_preview"] = guide
    meta["row_shifts_px"] = shifts
    meta["aligned_axis"] = pkt.axes[align_axis] if align_axis < len(pkt.axes) else str(align_axis)

    return pkt.copy_with(
        data=aligned_data,
        haadf=aligned_haadf,
        masks=new_masks,
        meta=meta,
        provenance=pkt.provenance + [f"haadf_align_{meta['aligned_axis']}"],
    )


def _render_haadf_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    before = pkt.meta.get("before_haadf_preview", pkt.haadf)
    after = pkt.haadf if pkt.haadf is not None else np.nanmean(pkt.data, axis=-1)
    shifts = pkt.meta.get("row_shifts_px")
    cmap = str(params.get("cmap", "magma"))
    inspect_row = int(params.get("inspect_row", 0))

    fig_comp = make_comparison_image_figure(
        before,
        after,
        shifts,
        slot_id="haadf_align_comparison",
        title=f"HAADF 几何对齐 ({pkt.sample_id}, 轴: {pkt.meta.get('aligned_axis', 'x')})",
        x_label=pkt.axis_label(pkt.axes[1]) if len(pkt.axes) > 1 else "X",
        y_label=pkt.axis_label(pkt.axes[0]) if len(pkt.axes) > 0 else "Y",
        cmap=cmap,
    )
    figs = [fig_comp]

    if after is not None and after.ndim == 2:
        r_idx = min(max(0, inspect_row), after.shape[0] - 1)
        figs.append(
            make_image_figure(
                after,
                slot_id="aligned_haadf_clean",
                title=f"对齐后 HAADF 净图 (检视行 y={r_idx})",
                x_vals=pkt.axis_values(pkt.axes[1]) if len(pkt.axes) > 1 and pkt.data.shape[1] == after.shape[1] else None,
                y_vals=pkt.axis_values(pkt.axes[0]) if len(pkt.axes) > 0 and pkt.data.shape[0] == after.shape[0] else None,
                x_label=pkt.axis_label(pkt.axes[1]) if len(pkt.axes) > 1 else "X",
                y_label=pkt.axis_label(pkt.axes[0]) if len(pkt.axes) > 0 else "Y",
                cmap=cmap,
                highlight_row=r_idx,
            )
        )

    max_abs = float(np.nanmax(np.abs(shifts))) if shifts is not None and len(shifts) else 0.0
    std_s = float(np.nanstd(shifts)) if shifts is not None and len(shifts) else 0.0
    metrics = {
        "对齐维度": str(pkt.meta.get("aligned_axis", "x")),
        "最大行校正量 (px)": round(max_abs, 3),
        "行抖动标准差 (px)": round(std_s, 3),
        "有效空间覆盖率": f"{100.0 * float(np.mean(np.isfinite(after))):.1f}%",
    }
    return figs, metrics, "ok", ""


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
        compute_fn=_compute_haadf_align,
        render_fn=_render_haadf_align,
    )
)


# --- Block 2: 7-point Log-Quadratic ZLP / Elastic Peak Energy Alignment ---

def _compute_zlp_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    e_vals = pkt.axis_values("E")
    n_ch = len(e_vals)
    frac_lo = float(params.get("search_lo_pct", 5.0)) / 100.0
    frac_hi = float(params.get("search_hi_pct", 45.0)) / 100.0
    lo_ch = max(3, int(round(frac_lo * n_ch)))
    hi_ch = min(n_ch - 3, max(lo_ch + 4, int(round(frac_hi * n_ch))))

    peak_ch, good = centers(pkt.data, lo_ch, hi_ch)
    if not np.any(good):
        raise ValueError("在当前搜索区间内未检测到信噪比达标的零损失峰/弹性峰，请调整搜索区间滑块")

    ref_ch = float(np.nanmedian(peak_ch[good]))
    fill_ch = np.where(good, peak_ch, ref_ch)
    aligned = align_energy(pkt.data, fill_ch, ref_ch)

    new_coords = dict(pkt.coords)
    if bool(params.get("rezero_axis", True)) and "E" in new_coords:
        de = new_coords["E"].scale
        new_coords["E"].offset = -ref_ch * de

    meta = dict(pkt.meta)
    meta["zlp_shift_eV"] = (peak_ch - ref_ch) * (new_coords["E"].scale if "E" in new_coords else 1.0)
    meta["zlp_good_fraction"] = float(np.mean(good))
    meta["before_mean_spec"] = np.nanmean(pkt.data, axis=tuple(range(pkt.data.ndim - 1))) if pkt.data.ndim > 1 else pkt.data

    return pkt.copy_with(
        data=aligned,
        coords=new_coords,
        meta=meta,
        provenance=pkt.provenance + ["zlp_energy_align"],
    )


def _render_zlp_align(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    e_vals = pkt.axis_values("E")
    sp_axes = tuple(range(pkt.data.ndim - 1))
    after_spec = np.nanmean(pkt.data, axis=sp_axes) if sp_axes else pkt.data
    before_spec = pkt.meta.get("before_mean_spec", after_spec)

    zoom_width = float(params.get("zoom_halfwidth", 15.0))
    center_e = 0.0 if (e_vals[0] <= 0 <= e_vals[-1]) else float(e_vals[int(np.nanargmax(after_spec))])
    figs = [
        make_spectra_figure(
            e_vals,
            {"校准前平均谱": before_spec, "校准后平均谱": after_spec},
            slot_id="zlp_aligned_spectra",
            title=f"零损失峰/弹性峰能量校准 ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            e_range=(center_e - zoom_width, center_e + zoom_width),
        )
    ]

    shift_map = pkt.meta.get("zlp_shift_eV")
    if isinstance(shift_map, np.ndarray) and shift_map.ndim == 2:
        figs.append(
            make_image_figure(
                shift_map,
                slot_id="zlp_shift_map",
                title="逐像素能量漂移分布 ΔE₀",
                cmap="RdBu_r",
                x_label=pkt.axis_label(pkt.axes[1]),
                y_label=pkt.axis_label(pkt.axes[0]),
            )
        )

    ptp_shift = float(np.nanmax(shift_map) - np.nanmin(shift_map)) if shift_map is not None and np.any(np.isfinite(shift_map)) else 0.0
    metrics = {
        "有效寻峰像素占比": f"{100.0 * pkt.meta.get('zlp_good_fraction', 1.0):.1f}%",
        "能量漂移峰谷差": f"{ptp_shift:.4g} {pkt.coords['E'].unit if 'E' in pkt.coords else 'ch'}",
    }
    return figs, metrics, "ok", ""


register_block(
    BlockDefinition(
        block_id="zlp_energy_align",
        title="零损失峰定位与能量校准",
        category="geometry",
        summary="七点对数二次亚通道寻峰 + 非循环能量插值对齐，可选将弹性峰重定为 0 eV",
        produces_desc="消除逐位置能量漂移，保持原维度",
        requires_all_axes=["E"],
        params=[
            ParamSpec("search_lo_pct", "寻峰起点位置 (%)", kind="slider", tier="heavy", default=2.0, min_val=0.0, max_val=60.0, step=1.0),
            ParamSpec("search_hi_pct", "寻峰终点位置 (%)", kind="slider", tier="heavy", default=35.0, min_val=5.0, max_val=95.0, step=1.0),
            ParamSpec("rezero_axis", "将峰位重定为 ΔE = 0", kind="checkbox", tier="heavy", default=True),
            ParamSpec("zoom_halfwidth", "峰区放大预览半宽 (实时)", kind="slider", tier="light", default=18.0, min_val=1.0, max_val=200.0, step=1.0),
        ],
        compute_fn=_compute_zlp_align,
        render_fn=_render_zlp_align,
    )
)
