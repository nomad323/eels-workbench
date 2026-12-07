"""[Category: Integrate] Multi-axis EELS integration and real-time fractional energy-window mapping."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.fitting_kk import WindowIntegral, strict_axis_sum
from ..kernels.large_arrays import float64_input, reduce_array
from ..kernels.npy_io import AxisCoord
from ..packet import DataPacket
from .. import registered_sum
from .. import spectral_registration as reg
from ..kernels import zlp_distribution as zdist
from ..plotting import make_image_figure, make_spectra_figure


def selected_axes(pkt: DataPacket, params: dict[str, Any]) -> list[str]:
    """Named selections; retain v1 axes_mode until explicitly changed."""
    chosen = params.get("axes")
    if chosen is None:
        spatial = [ax for ax in pkt.axes if ax != "E"]
        legacy = params.get("axes_mode", "all_spatial")
        return spatial[:1] if legacy == "dim0_only" else spatial[1:2] if legacy == "dim1_only" and len(spatial) > 1 else spatial
    if not isinstance(chosen, list) or any(ax not in pkt.axes for ax in chosen):
        raise ValueError(f"积分轴必须从当前输入 {pkt.axes} 中多选")
    return list(dict.fromkeys(chosen))


def _compute_spatial_integrate(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    align = registered_sum.enabled(params)
    out = _integrate_axes(pkt, params, align)
    # Keep upstream diagnostics for provenance, but only show work done by
    # this block. copy_with and the reducers preserve untouched meta values.
    local = {key: out.meta[key] for key in ("frame_stack", "registered_sum", "q_smile_correction")
             if key in out.meta and out.meta[key] is not pkt.meta.get(key)}
    stages = {}
    if zlp := local.get("frame_stack", {}).get("zlp_alignment"):
        stages["跨 t（同叠谱）"] = zlp["zlp_method"]
    if groups := local.get("registered_sum"):
        stages["空间组内"] = groups["zlp_method"]
    smile = local.get("q_smile_correction") or local.get("registered_sum", {}).get("q_smile_correction", {})
    out.meta["integration_alignment"] = {
        "enabled": bool(align), "stages": stages,
        "matched": int(groups["matched"]) if groups else None,
        "smile_shift_ch": smile["ptp_shift_ch"] if smile.get("applied") else None,
    }
    return out


def _has_spatial_members(pkt, chosen):
    return any(a in ('x', 'y', 'z') and pkt.data.shape[pkt.axes.index(a)] > 1 for a in chosen)


def _integrate_axes(pkt, params, align):
    chosen = selected_axes(pkt, params)
    agg_mode = str(params.get("agg_mode", "mean_valid"))
    lo, hi = float(params.get("subrange_lo_pct", 0)) / 100, float(params.get("subrange_hi_pct", 100)) / 100
    if not 0 <= lo < hi <= 1:
        raise ValueError("裁切起点须小于终点，且在 0–100% 内")
    non_e = [i for i, ax in enumerate(pkt.axes) if ax != "E"]
    slicer = [slice(None)] * pkt.data.ndim
    coords = pkt.copy_with().coords
    if non_e and (lo > 0 or hi < 1):
        idx = pkt.axes.index("q") if "q" in pkt.axes else non_e[-1]
        length = pkt.data.shape[idx]
        start = min(length - 1, int(round(lo * length)))
        stop = min(length, max(start + 1, int(round(hi * length))))
        slicer[idx] = slice(start, stop)
        if pkt.axes[idx] in coords:
            coords[pkt.axes[idx]] = coords[pkt.axes[idx]].selected(length, slicer[idx])
    if align and ('t' in chosen or _has_spatial_members(pkt, chosen)):
        if agg_mode not in ('mean_valid', 'sum_valid'):
            raise ValueError('配准积分仅支持有效通道求和或平均')
        q_roi = slicer[pkt.axes.index('q')] if 'q' in pkt.axes else slice(None)
        from ..scratch_blocks.spatial_crop import transform_companions
        from ..scratch_blocks.frame_stack import _stack_packet
        # Position/time cuts select members first; q cuts are on the reference
        # grid AFTER matching (the ZLP/q search still sees the original grid).
        pre = [s if a != 'q' else slice(None) for a,s in zip(pkt.axes, slicer)]
        if any(s != slice(None) for s in pre):
            h, masks, bg = transform_companions(pkt, lambda a,names,_mask: a[tuple(pre[pkt.axes.index(n)] for n in names)])
            pkt = pkt.copy_with(data=pkt.data[tuple(pre)], haadf=h, masks=masks, background=bg, coords=coords)
        if 't' in chosen:
            pkt = _stack_packet(pkt, {**params, 'align_zlp': True,
                                      'stack_mode': 'mean' if agg_mode == 'mean_valid' else 'sum'}, {})
            chosen = [a for a in chosen if a != 't']
            if not chosen and q_roi == slice(None):
                return pkt.copy_with(provenance=pkt.provenance + [f'integrate_t_{agg_mode}'])
        if not _has_spatial_members(pkt, chosen):
            follow = {**params, 'axes': chosen}
            if 'q' not in pkt.axes:
                follow.update(subrange_lo_pct=0, subrange_hi_pct=100)
            return _integrate_axes(pkt, follow, align)
        cfg = reg.settings(pkt, params)
        factors = {a:pkt.data.shape[pkt.axes.index(a)] for a in chosen if a in ('x','y','z')}
        smile_q = ('q' in chosen and 'E' not in chosen and cfg['method'] == 'voigt_mle'
                   and cfg['q_smile_deg'] > 0 and pkt.data.shape[pkt.axes.index('q')] >= 4)
        drop_first = set(chosen) - ({'q'} if smile_q else set())
        if smile_q and agg_mode == 'mean_valid':
            # Keep agg_mode='mean_valid' so companion HAADF averages over spatial members,
            # while recovering exact (q, E) totals via per-bin member counts.
            out, member_weights = registered_sum.reduce_groups(
                pkt, factors, drop_first, slice(None), agg_mode, params, coords, return_counts=True,
            )
        else:
            out = registered_sum.reduce_groups(pkt, factors, drop_first, slice(None) if smile_q else q_roi, agg_mode, params, coords)
            member_weights = None
        if smile_q and 'q' in out.axes:
            s_mean, _, smile_info = zdist.straighten_packet_q_smile(
                out.data, None, out.axes, 0, out.data.shape[out.axes.index('E')],
                seed_ch=float(cfg['center']), poly_deg=cfg['q_smile_deg'], bf_fraction=min(cfg['bf_fraction'], .08),
                min_channels=cfg['ncc']['min_channels'], detection_snr=float(cfg['detection_snr']),
                fit_fwhm_factor=cfg['fit_fwhm_factor'], auto_desaturate=cfg['auto_desaturate'],
                sat_threshold=cfg['sat_threshold'], max_shift_ch=float(min(cfg['ncc']['limit'], 50)),
            )
            q_ax = out.axes.index('q')
            q_sl = [slice(None)] * out.data.ndim
            q_sl[q_ax] = q_roi
            weighted_sum = out.data * member_weights if member_weights is not None else out.data
            weighted_bg = (out.background * member_weights if (out.background is not None and member_weights is not None)
                           else out.background)
            if smile_info.get('applied'):
                s_data, s_bg, _ = zdist.straighten_packet_q_smile(
                    weighted_sum, weighted_bg, out.axes, 0, out.data.shape[out.axes.index('E')],
                    seed_ch=float(cfg['center']), poly_deg=cfg['q_smile_deg'], bf_fraction=min(cfg['bf_fraction'], .08),
                    min_channels=cfg['ncc']['min_channels'], detection_snr=float(cfg['detection_snr']),
                    fit_fwhm_factor=cfg['fit_fwhm_factor'], auto_desaturate=cfg['auto_desaturate'],
                    sat_threshold=cfg['sat_threshold'], max_shift_ch=float(min(cfg['ncc']['limit'], 50)),
                )
                if member_weights is not None:
                    s_w, _, _ = zdist.straighten_packet_q_smile(
                        member_weights, None, out.axes, 0, out.data.shape[out.axes.index('E')],
                        seed_ch=float(cfg['center']), poly_deg=cfg['q_smile_deg'], bf_fraction=min(cfg['bf_fraction'], .08),
                        min_channels=cfg['ncc']['min_channels'], detection_snr=float(cfg['detection_snr']),
                        fit_fwhm_factor=cfg['fit_fwhm_factor'], auto_desaturate=cfg['auto_desaturate'],
                        sat_threshold=cfg['sat_threshold'], max_shift_ch=float(min(cfg['ncc']['limit'], 50)),
                    )
                    member_weights = np.where(np.isfinite(s_w) & np.isfinite(s_data), s_w, 0.0)
            else:
                s_data, s_bg = weighted_sum, weighted_bg
            if member_weights is not None:
                sub_d = s_data[tuple(q_sl)]
                sub_w = np.where(np.isfinite(sub_d), member_weights[tuple(q_sl)], 0.0)
                num_d = strict_axis_sum(np.where(sub_w > 0, sub_d, np.nan), (q_ax,), mode='sum_valid')
                den_w = strict_axis_sum(np.where(sub_w > 0, sub_w, np.nan), (q_ax,), mode='sum_valid')
                red_data = np.divide(num_d, den_w, out=np.full_like(num_d, np.nan), where=np.isfinite(den_w) & (den_w > 0))
                if s_bg is not None:
                    sub_b = s_bg[tuple(q_sl)]
                    wb = np.where(np.isfinite(sub_b), member_weights[tuple(q_sl)], 0.0)
                    num_b = strict_axis_sum(np.where(wb > 0, sub_b, np.nan), (q_ax,), mode='sum_valid')
                    den_b = strict_axis_sum(np.where(wb > 0, wb, np.nan), (q_ax,), mode='sum_valid')
                    red_bg = np.divide(num_b, den_b, out=np.full_like(num_b, np.nan), where=np.isfinite(den_b) & (den_b > 0))
                else:
                    red_bg = None
            else:
                red_data = strict_axis_sum(s_data[tuple(q_sl)], (q_ax,), mode=agg_mode)
                red_bg = strict_axis_sum(s_bg[tuple(q_sl)], (q_ax,), mode=agg_mode) if s_bg is not None else None
            from ..scratch_blocks.spatial_crop import companion_axes as _comp_axes
            new_masks = {}
            for m_name, m_arr in out.masks.items():
                m_axes = _comp_axes(out, m_arr, m_name)
                if 'q' in m_axes:
                    mq = m_axes.index('q')
                    msl = [slice(None)] * m_arr.ndim
                    msl[mq] = q_roi
                    new_masks[m_name] = np.asarray(np.any(m_arr[tuple(msl)], axis=mq))
                else:
                    new_masks[m_name] = m_arr
            rem_axes = [ax for ax in out.axes if ax != 'q']
            reg_meta = {**out.meta['registered_sum'], 'q_smile_correction': smile_info}
            out = out.copy_with(
                data=red_data, background=red_bg, axes=rem_axes,
                coords={ax: out.coords[ax] for ax in rem_axes if ax in out.coords},
                masks=new_masks, meta={**out.meta, 'registered_sum': reg_meta},
            )
        out.kind = "spectrum_1d" if out.axes == ["E"] else "image_2d" if "E" not in out.axes else "eels_cube"
        if out.axes == ['E']:
            out.series = {f"积分谱 ({pkt.sample_id})": out.data}
        return out

    q_smile_meta = None
    if (align and chosen == ['q'] and pkt.axes == ['q', 'E']
            and str(params.get('zlp_method', 'voigt_mle')) == 'voigt_mle'
            and pkt.data.shape[pkt.axes.index('q')] >= 4):
        cfg = reg.settings(pkt, params)
        if cfg['q_smile_deg'] > 0:
            s_data, s_bg, smile_info = zdist.straighten_packet_q_smile(
                pkt.data, pkt.background, pkt.axes, 0, pkt.data.shape[pkt.axes.index('E')],
                seed_ch=float(cfg['center']), poly_deg=cfg['q_smile_deg'], bf_fraction=min(cfg['bf_fraction'], .08),
                min_channels=cfg['ncc']['min_channels'], detection_snr=float(cfg['detection_snr']),
                fit_fwhm_factor=cfg['fit_fwhm_factor'], auto_desaturate=cfg['auto_desaturate'],
                sat_threshold=cfg['sat_threshold'], max_shift_ch=float(min(cfg['ncc']['limit'], 50)),
            )
            if smile_info.get('applied'):
                pkt = pkt.copy_with(data=s_data, background=s_bg)
                q_smile_meta = smile_info
    sum_axes = tuple(pkt.axes.index(ax) for ax in chosen)
    work = pkt.data[tuple(slicer)]
    reduced = strict_axis_sum(work, sum_axes, mode=agg_mode)
    remaining = [ax for ax in pkt.axes if ax not in chosen]
    # Project each companion on its own named grid. A scan HAADF has no q
    # dimension; consuming q must neither discard it nor sum it q.size times.
    from ..scratch_blocks.spatial_crop import companion_axes
    warnings = list(pkt.warnings)
    meta = dict(pkt.meta)
    changed = any(pkt.axes[i] in chosen or slicer[i] != slice(None) for i in non_e)

    def project(array, name, *, mask=False):
        if array is None or not changed:
            return array
        try:
            axes = companion_axes(pkt, array, name)
        except ValueError:
            if mask:
                meta["unmapped_masks"] = {**meta.get("unmapped_masks", {}), name: array}
            else:
                meta["unmapped_haadf"] = array
            warnings.append(f"{name} 网格不匹配，原值保留在上游及元数据，未作投影。")
            return None
        view = array[tuple(slicer[pkt.axes.index(a)] for a in axes)]
        reduce = tuple(i for i, a in enumerate(axes) if a in chosen)
        if not reduce:
            return view
        result = np.any(view, axis=reduce) if mask else strict_axis_sum(view, reduce, mode=agg_mode)
        return np.asarray(result)  # preserve even the scalar; it is not a position map

    haadf = project(pkt.haadf, "HAADF")
    if haadf is not None:
        haadf = float64_input(haadf)
    masks = {name: out for name, mask in pkt.masks.items()
             if (out := project(mask, name, mask=True)) is not None}
    background = pkt.background
    if background is not None and background.shape == pkt.data.shape:
        cropped = background[tuple(slicer)]
        background = strict_axis_sum(cropped, sum_axes, mode=agg_mode)
    if q_smile_meta is not None:
        meta["q_smile_correction"] = q_smile_meta
    return pkt.copy_with(
        kind="spectrum_1d" if remaining == ["E"] else "image_2d" if "E" not in remaining else "eels_cube",
        axes=remaining, data=reduced, coords={ax: coords[ax] for ax in remaining if ax in coords},
        haadf=haadf, masks=masks, background=background, meta=meta, warnings=warnings,
        series={f"积分谱 ({pkt.sample_id})": reduced} if remaining == ["E"] else {},
        provenance=pkt.provenance + [f"integrate_axes_{chosen}_{agg_mode}"],
    )


def _render_spatial_integrate(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    if pkt.data.ndim == 1:
        axis = pkt.axes[0]
        values = pkt.axis_values(axis)
        lo, hi = float(params.get("view_e_lo_pct", 0)) / 100, float(params.get("view_e_hi_pct", 100)) / 100
        fig = make_spectra_figure(
            values, pkt.series or {"积分结果": pkt.data},
            slot_id="integrated_eels_1d" if axis == "E" else "integrated_profile_1d",
            title=f"积分 ({pkt.sample_id})", e_label=pkt.axis_label(axis),
            export_name="EELS" if axis == "E" else "剖面",
            e_range=(values[0] + lo * (values[-1] - values[0]), values[0] + hi * (values[-1] - values[0])),
            weight_mode=str(params.get("weight_mode", "none")) if axis == "E" else "none", log_y=bool(params.get("log_y", False)),
        )
        if axis == "E" and fig.data_arrays:
            fig.data_description["signal"] = {"axes": ["E"], "calibrations": [pkt.coords.get("E", AxisCoord()).calibration()]}
    elif pkt.data.ndim == 0:
        fig = make_image_figure(np.asarray(pkt.data).reshape(1, 1), slot_id="integrated_scalar", title="全轴聚合")
    else:
        # Projection is display-only; scientific axes not selected above are retained.
        x_axis = "E" if "E" in pkt.axes else pkt.axes[-1]
        candidates = [ax for ax in pkt.axes if ax != x_axis]
        y_axis = "q" if "q" in candidates else candidates[-1]
        image = np.moveaxis(pkt.data, (pkt.axes.index(y_axis), pkt.axes.index(x_axis)), (-2, -1))
        if image.ndim > 2:
            axes = tuple(range(image.ndim - 2))
            image = reduce_array(image, axes, 'display_mean')
        fig = make_image_figure(image, slot_id="integrated_2d_profile", title=f"积分结果 {y_axis}–{x_axis}",
                                x_vals=pkt.axis_values(x_axis), y_vals=pkt.axis_values(y_axis),
                                x_label=pkt.axis_label(x_axis), y_label=pkt.axis_label(y_axis), cmap="viridis", norm_mode="asinh",
                                local_origin=pkt.modality == 'HAADF' and {x_axis, y_axis} <= {'x', 'y', 'z'})
    metrics = {"输出维度": str(pkt.axes)}
    if alignment := pkt.meta.get("integration_alignment"):
        stages = [f"{stage}：{reg.ZLP_METHODS[method]}" for stage, method in alignment["stages"].items()]
        if alignment["smile_shift_ch"] is not None:
            stages.append("q 非等色弯曲校正")
            metrics["q 非等色弯曲校正 (ch)"] = round(alignment["smile_shift_ch"], 3)
        if alignment["matched"] is not None:
            metrics["已匹配成员谱数"] = alignment["matched"]
        if not alignment["enabled"]:
            metrics["积分前对齐"] = "关闭（直接积分）"
        else:
            metrics["积分前对齐"] = "；".join(stages) if stages else "未应用（没有执行谱对配准或 q 弯曲校正）"
    if pkt.data.ndim > 2:
        metrics["预览"] = "按位置查看局部 EELS；静态图为二维均值投影" if "E" in pkt.axes else "二维均值投影"
    return [fig], metrics, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


register_block(
    BlockDefinition(
        block_id="eels_spatial_integrate",
        title="积分",
        category="integrate",
        summary="沿选定空间/动量轴求平均谱或总和谱；开启配准时默认采用 Pseudo-Voigt 泊松最大似然分布定心 + 4D 亮场解耦（及消 q 前非等色弯曲拉直），保留互相关为备用方法",
        produces_desc="消除勾选轴，保留其他命名维度；支持 E 轴聚合",
        requires_all_axes=["E"],
        requires_min_spatial_dims=0,
        params=[
            ParamSpec("axes", "积分轴", kind="axes", tier="heavy", default=None, description="多选要消除的轴；未选轴保留。E 表示聚合能量通道，空选保持原维度。"),
            ParamSpec(
                name="agg_mode",
                label="有效像素聚合口径",
                kind="select",
                tier="heavy",
                default="mean_valid",
                options=[
                    {"value": "mean_valid", "label": "有效支持像素均值 (Mean)"},
                    {"value": "sum_valid", "label": "有效支持像素总计数 (Sum)"},
                ],
            ),
            *registered_sum.controls(
                temporal=True, label="先对齐 EELS，再积分", default=True,
                description="新块默认开启，与叠谱同用 Pseudo-Voigt 泊松最大似然 + 4D 解耦。没有实测零峰时请关闭。",
            ),
            ParamSpec("subrange_lo_pct", "子区间裁切起点 (%)", kind="slider", tier="heavy", default=0.0, min_val=0.0, max_val=90.0, step=1.0),
            ParamSpec("subrange_hi_pct", "子区间裁切终点 (%)", kind="slider", tier="heavy", default=100.0, min_val=10.0, max_val=100.0, step=1.0),
            ParamSpec("view_e_lo_pct", "显示能区左端 (% 实时)", kind="slider", tier="light", default=0.0, min_val=0.0, max_val=95.0, step=1.0),
            ParamSpec("view_e_hi_pct", "显示能区右端 (% 实时)", kind="slider", tier="light", default=100.0, min_val=5.0, max_val=100.0, step=1.0),
            ParamSpec(
                name="weight_mode",
                label="显示能量权重 (实时)",
                kind="select",
                tier="light",
                default="none",
                options=[
                    {"value": "none", "label": "None (原始强度)"},
                    {"value": "e2", "label": "E² 增强高能特征"},
                    {"value": "bose", "label": "Bose 因子对照 (293K)"},
                ],
            ),
            ParamSpec("log_y", "对数纵坐标 (Log Y 实时)", kind="checkbox", tier="light", default=False),
        ],
        native_input=True, compute_fn=_compute_spatial_integrate,
        render_fn=_render_spatial_integrate,
    )
)


# --- Block 2: Fractional Energy Window Integral Map (Instant Light Slider!) ---

def _compute_window_map(pkt: DataPacket, _params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    # The guide does not depend on display-only window/cmap changes.
    axes = tuple(i for i, ax in enumerate(pkt.axes) if ax != "E")
    guide = reduce_array(pkt.data, axes, 'nanmean')
    return pkt.copy_with(meta={**pkt.meta, "window_map_guide": guide},
                         provenance=pkt.provenance + ["energy_window_mapper"])


def _render_window_map(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    e_vals = pkt.axis_values("E")
    c_pct = float(params.get("center_pct", 60.0)) / 100.0
    w_pct = float(params.get("width_pct", 12.0)) / 100.0
    cmap = str(params.get("cmap", "viridis"))
    norm_mode = str(params.get("norm_mode", "linear"))

    span = float(e_vals[-1] - e_vals[0])
    center_e = float(e_vals[0] + c_pct * span)
    half_w = max(float(np.median(np.diff(e_vals))), 0.5 * w_pct * span)
    lo_e = max(float(e_vals[0]), center_e - half_w)
    hi_e = min(float(e_vals[-1]), center_e + half_w)

    integrator = WindowIntegral.prepare(e_vals, (lo_e, hi_e))
    mapped_2d = integrator.apply(np.moveaxis(pkt.data, pkt.axes.index("E"), -1))
    if mapped_2d.ndim > 2:
        mapped_2d = reduce_array(mapped_2d, tuple(range(mapped_2d.ndim - 2)), 'nanmean')

    sp_axes = [ax for ax in pkt.axes if ax != "E"]
    y_ax = sp_axes[-2] if len(sp_axes) >= 2 else sp_axes[0]
    x_ax = sp_axes[-1]
    unit = pkt.coords["E"].unit if "E" in pkt.coords else "ch"

    fig_map = make_image_figure(
        mapped_2d if mapped_2d.ndim == 2 else mapped_2d[None, :],
        slot_id="energy_window_map",
        title=f"能窗积分衬度图 [{lo_e:.1f} ~ {hi_e:.1f} {unit}]",
        x_vals=pkt.axis_values(x_ax) if mapped_2d.ndim == 2 else None,
        y_vals=pkt.axis_values(y_ax) if mapped_2d.ndim == 2 else None,
        x_label=pkt.axis_label(x_ax),
        y_label=pkt.axis_label(y_ax) if mapped_2d.ndim == 2 else "Row",
        cmap=cmap,
        norm_mode=norm_mode,
    )
    mean_spec = pkt.meta["window_map_guide"]
    fig_win = make_spectra_figure(
        e_vals,
        {"全域平均谱": mean_spec},
        slot_id="window_position_guide",
        title=f"积分窗口位置指示 [{lo_e:.1f} ~ {hi_e:.1f} {unit}]",
        e_label=pkt.axis_label("E"),
        shaded_windows=[(lo_e, hi_e, "#10B981")],
    )
    metrics = {
        "积分区间": f"[{lo_e:.2f}, {hi_e:.2f}] {unit}",
        "有效通道权重和": round(float(np.sum(integrator.weights)), 2),
    }
    return [fig_map, fig_win], metrics, "ok", ""


register_block(
    BlockDefinition(
        block_id="energy_window_map",
        title="能量窗积分衬度图",
        category="integrate",
        summary="精确部分通道覆盖积分 (WindowIntegral)，拖动滑块毫秒级实时查看任意能量窗的空间/动量分布",
        produces_desc="实时输出二维能量窗衬度图 + 选窗位置指示谱",
        requires_all_axes=["E"],
        requires_min_spatial_dims=1,
        params=[
            ParamSpec("center_pct", "能量窗中心位置 (% 实时)", kind="slider", tier="light", default=62.0, min_val=2.0, max_val=98.0, step=0.5),
            ParamSpec("width_pct", "能量窗宽度 (% 实时)", kind="slider", tier="light", default=12.0, min_val=1.0, max_val=50.0, step=0.5),
            ParamSpec(
                name="cmap",
                label="衬度图色卡 (实时)",
                kind="select",
                tier="light",
                default="viridis",
                options=[
                    {"value": "viridis", "label": "Viridis"},
                    {"value": "inferno", "label": "Inferno"},
                    {"value": "RdBu_r", "label": "RdBu_r (双极残差)"},
                    {"value": "magma", "label": "Magma"},
                ],
            ),
            ParamSpec(
                name="norm_mode",
                label="强度映射 (实时)",
                kind="select",
                tier="light",
                default="linear",
                options=[
                    {"value": "linear", "label": "Linear (线性)"},
                    {"value": "asinh", "label": "Asinh (弱特征增强)"},
                    {"value": "symlog", "label": "SymLog"},
                ],
            ),
        ],
        compute_fn=_compute_window_map,
        render_fn=_render_window_map,
    )
)
