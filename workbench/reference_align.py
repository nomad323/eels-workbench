"""Alignment-only transfer of measured reference ZLP centers to another acquisition.

E_target_corrected(j,i) = offset_target + j*scale_target - E0_reference(i).
No reference amplitudes, line-shape fitting, background transfer or intensity
normalization. HAADF registration samples the reference field onto the target;
the target spatial data, HAADF and masks are not spatially moved.
"""
import numpy as np

from .fit_windows import energy_mev
from .kernels.large_arrays import alignment_output_dtype
from .kernels.spatial import register_2d, sample_spatial
from .kernels.spectral import align_energy, centers


def _plane_match(target, reference, zero, base_y, base_x, params):
    moved, _ = sample_spatial(reference, base_y, base_x)
    limit = int(params.get("binding_max_shift", 10))
    if limit < 0:
        raise ValueError("参考空间搜索范围不得为负")
    result = register_2d(target, moved, ry=limit if len(target) > 1 else 0, rx=limit)
    if result["highpass_ncc"] < float(params.get("binding_min_ncc", .2)):
        raise ValueError("参考 HAADF 配准相关性不足；请核对采集/选区，不能当作同位置绑定")
    dy, dx = base_y + result["sample_dy"], base_x + result["sample_dx"]
    mapped, _ = sample_spatial(zero, dy, dx, np.isfinite(zero) & np.isfinite(reference))
    mapped[~np.isfinite(target)] = np.nan
    return mapped, {**result, "calibration_dy": base_y, "calibration_dx": base_x, "total_sample_dy": dy, "total_sample_dx": dx}


def bind_reference(pkt, params, ctx):
    if not params.get("rezero_axis", True):
        raise ValueError("零峰绑定需启用“零峰归零”，不能忽略参考物理零点")
    ref_id = params.get("ref_node_id")
    ref = ctx["node_packets"].get(ref_id)
    if ref is None or ref.meta.get("source_role") != "alignment_reference":
        raise ValueError("请选择“零峰绑定”导入起点或其积分/空间对齐后的分支")
    if ref.meta.get("zlp_axis_rezeroed"):
        raise ValueError("参考已做能量归零，不能丢失原 JSON 绝对零峰位置后再次绑定；请选择该参考的校能前分支")
    re, _ = energy_mev(ref)
    if not re.min() <= 0 <= re.max():
        raise ValueError("参考标尺不含零点，请选择实际含零峰的参考文件；不能把电离边当零峰")
    _, factor = energy_mev(pkt)
    spectra = np.moveaxis(ref.data, ref.axes.index("E"), -1)
    length = spectra.shape[-1]
    lo = max(3, int(length * float(params.get("reference_search_lo_pct", 0)) / 100))
    hi = min(length - 3, int(length * float(params.get("reference_search_hi_pct", 100)) / 100))
    c, good = centers(spectra, lo, hi)
    zero = np.where(good, (re[0] + c * (re[1] - re[0])) / 1000., np.nan)
    raxes = [ax for ax in ref.axes if ax != "E"]
    taxes = [ax for ax in pkt.axes if ax != "E"]
    target_shape = tuple(pkt.data.shape[pkt.axes.index(ax)] for ax in taxes)
    registration = []
    if zero.ndim:
        if any(ax not in taxes for ax in raxes):
            raise ValueError("参考含测量谱没有的轴；请先在参考分支积分这些轴")
        spatial = [ax for ax in raxes if ax != "t"]
        if len(spatial) not in (1, 2) or any(ax == "q" for ax in spatial):
            raise ValueError("局部零峰绑定需要一维/二维 HAADF 空间网格；请先积分参考的 q/额外维度，或积分为全局参考谱")
        if ref.haadf is None or pkt.haadf is None:
            raise ValueError("未积分的参考与测量谱均须有配对 HAADF；否则请明确先积分参考")
        if ref.haadf.shape != zero.shape:
            raise ValueError("参考 HAADF 与零峰中心场网格不一致，不能假装同步")
        expected_target = tuple(pkt.data.shape[pkt.axes.index(ax)] for ax in taxes if ax != "q")
        if pkt.haadf.shape != expected_target:
            raise ValueError("测量 HAADF 与当前命名空间网格不一致")
        if any(ax not in spatial + ["t", "q"] for ax in taxes):
            raise ValueError("未映射的测量空间轴；请先积分或提供对应参考")
        from .kernels.nan_lines import require_contiguous
        require_contiguous(pkt, spatial, "局部零峰绑定")
        require_contiguous(ref, spatial, "局部零峰绑定")
        offsets = []
        for ax in spatial:
            rc, tc = ref.coords.get(ax), pkt.coords.get(ax)
            if rc is None or tc is None or rc.unit != tc.unit or not np.isclose(rc.scale, tc.scale) or rc.scale == 0:
                raise ValueError("参考/测量空间像素尺度或单位不同；需先明确重采样，不能只按数组索引匹配")
            if ref.data.shape[ref.axes.index(ax)] != pkt.data.shape[pkt.axes.index(ax)]:
                raise ValueError("参考/测量空间尺寸不同；当前仅支持相同采样网格上的平移配准")
            offsets.append((tc.offset - rc.offset) / rc.scale)
        # Standard named order: optional t followed by one/two spatial dimensions.
        if raxes != (["t"] if "t" in raxes else []) + spatial or [a for a in taxes if a != "q"] != (["t"] if "t" in taxes else []) + spatial:
            raise ValueError("空间轴顺序无法明确匹配；请使用 t,y,x 或 y,x / 单空间轴")
        frames = pkt.data.shape[pkt.axes.index("t")] if "t" in taxes else 1
        if "t" in raxes and ref.data.shape[ref.axes.index("t")] != frames:
            raise ValueError("参考与测量帧数不一致；请先明确积分参考帧")
        mapped_frames = []
        for i in range(frames):
            rha = ref.haadf[i] if "t" in raxes else ref.haadf
            z = zero[i] if "t" in raxes else zero
            tha = pkt.haadf[i] if "t" in taxes else pkt.haadf
            if len(spatial) == 1:
                z, rha, tha = z[None], rha[None], tha[None]
            dy, dx = offsets if len(spatial) == 2 else (0., offsets[0])
            mapped, report = _plane_match(tha, rha, z, dy, dx, params)
            mapped_frames.append(mapped if len(spatial) == 2 else mapped[0])
            registration.append({"target_frame": i, **report})
        zero = np.stack(mapped_frames) if "t" in taxes else mapped_frames[0]
        raxes = [a for a in taxes if a != "q"]
        zero = zero.reshape(tuple(pkt.data.shape[pkt.axes.index(ax)] if ax in raxes else 1 for ax in taxes))
    zero = np.broadcast_to(zero, target_shape).copy()
    valid = np.isfinite(zero)
    if not valid.any():
        raise ValueError("参考寻峰/空间匹配后没有共同有效零峰位置")
    reference_zero = float(np.median(zero[valid]))
    drift_native = (zero - reference_zero) * 1000. / factor
    scale_native = pkt.coords["E"].scale
    e_axis = pkt.axes.index("E")
    target = np.moveaxis(pkt.data, e_axis, -1)
    shifts = np.where(valid, drift_native / scale_native, np.nan)
    data = np.moveaxis(align_energy(target, shifts, 0., output_dtype=alignment_output_dtype(target)), -1, e_axis)
    coords = pkt.copy_with().coords
    coords["E"].offset -= reference_zero * 1000. / factor
    background = pkt.background
    if background is not None:
        if background.shape != pkt.data.shape:
            raise ValueError("背景与测量谱网格不匹配，不能沿用")
        moved_bg = np.moveaxis(background, e_axis, -1)
        background = np.moveaxis(align_energy(moved_bg, shifts, 0., output_dtype=alignment_output_dtype(moved_bg)), -1, e_axis)
    warnings = list(pkt.warnings) + ["测量谱未直接测到零峰；能轴使用参考采集的零峰及 JSON 相对标尺，跨采集稳定性仍需复核"]
    if not valid.all():
        warnings.append("零峰绑定：部分参考寻峰/空间支持失效，对应测量谱保持 NaN，不补未测边缘")
    if any(r["search_boundary"] for r in registration):
        warnings.append("零峰绑定：HAADF 配准触及搜索边界，需复核或增大搜索范围")
    series = dict(pkt.series)
    if series and not np.allclose(zero[valid], reference_zero):
        series = {}
        warnings.append("局部绑定后原附带积分谱不能逐位置重算，已移除；请在对齐后重新积分，未改变上游")
    return pkt.copy_with(data=data, coords=coords, background=background, series=series,
        masks={**pkt.masks, "zlp_binding_valid": valid},
        meta={**pkt.meta, "zlp_shift_eV": drift_native, "zlp_valid": valid,
              "zlp_axis_rezeroed": True, "zlp_good_fraction": float(valid.mean()),
              "zlp_binding": {"reference_node_id": ref_id, "reference_sample": ref.sample_id,
                 "reference_zero_eV": zero, "reference_zero_median_eV": reference_zero,
                 "registration": registration, "intensity_used_for_background": False,
                 "formula": "E_corrected = offset_target + channel*scale_target - E0_reference(mapped_position)",
                 "physical_acceptance": False}},
        warnings=warnings, provenance=pkt.provenance + [f"zlp_alignment_only_binding:{ref_id}"])
