"""Read-only, named-axis local spectra for the linked HAADF/window viewer.

Only the selected trace or local q–E raster leaves the backend, never an
experimental cube. Selection does not refit, integrate axes or mutate scientific
packets. Unmatched HAADF grids are never presented as linked.
"""
import base64
import io
from weakref import ref

import numpy as np
from matplotlib import colormaps
from matplotlib.image import imsave

from .background_scope import OUTSIDE, RANGES, selected_q
from .kernels.npy_io import AxisCoord, to_jsonable
from .plotting import apply_display_norm, apply_energy_display_weight, energy_display_scale


FIT_BLOCKS = {'pearson_background', 'powerlaw_background', 'zlp_toolbox_pearson', 'zlp_exppoly2',
              'zlp_exppoly3', 'zlp_exppoly4', 'zlp_power', 'zlp_exp2', 'zlp_vacuum'}

# Existing summary/diagnostic blocks deliberately use their authored figures.
# New E-bearing blocks get a position-linked output by default.
SPECIALIZED_VIEWS = {'auto_partition', 'cross_branch_compare', 'energy_window_map', 'q_balance_scan',
                     'fourier_kk_transform', 'ai_window_advisor', 'spectrum_stitch', 'export_sink',
                     'ingest_zlp_reference', 'logratio_thickness'}


def preview_mode(block_id, pkt):
    from .block_spec import BLOCK_REGISTRY
    definition = BLOCK_REGISTRY.get(block_id)
    if 'E' not in pkt.axes or block_id in SPECIALIZED_VIEWS or (definition and not definition.show_local_eels):
        return None
    if block_id in FIT_BLOCKS:
        return 'fit'  # even a paused fit can show measured data
    if pkt.meta.get('unavailable') or (block_id == 'eels_spatial_integrate' and pkt.axes == ['E']):
        return None  # pure integrated spectrum has its own weighted/range-adjustable plot
    return 'output'


def select_indices(pkt, requested):
    axes = [a for a in pkt.axes if a != "E"]
    if not isinstance(requested, dict) or set(requested) - set(axes):
        raise ValueError("预览位置须使用当前命名空间轴")
    indices = {}
    for axis in axes:
        size = pkt.data.shape[pkt.axes.index(axis)]
        value = requested.get(axis, size // 2)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < size:
            raise ValueError(f"{axis} 预览索引须为 0–{size - 1} 的整数")
        indices[axis] = value
    # A bounding box can have a hole at its centre. Start inside the actual
    # area mask, but never move an explicitly requested point to hide missing data.
    mask = pkt.masks.get(f"area {pkt.meta.get('area_index')}")
    if not requested and mask is not None and mask.shape == tuple(pkt.data.shape[pkt.axes.index(a)] for a in axes):
        if not mask[tuple(indices.values())]:
            first = np.unravel_index(mask.argmax(), mask.shape)
            if mask[first]:
                indices.update(zip(axes, map(int, first)))
    return indices


def local_curve(pkt, array, indices, support=None):
    if np.shape(array) != pkt.data.shape:
        raise ValueError("预览数组与命名轴网格不匹配")
    selection = tuple(indices[a] if a in indices else slice(None) for a in pkt.axes)
    values = np.asarray(array)[selection]
    if support is not None:
        values = np.where(np.isfinite(np.asarray(support)[selection]), values, np.nan)
    remaining = [a for a in pkt.axes if a not in indices]
    values = np.moveaxis(values, remaining.index("E"), -1)
    if values.ndim != 1:
        raise ValueError("局部谱预览须显式选择所有非 E 轴，不自动积分")
    return values


def haadf_coordinate(pkt, axis, *, calibration=False):
    def serialize(coord):
        return coord.calibration() if calibration else coord.to_dict()
    current = pkt.coords.get(axis)
    fallback = serialize(current or AxisCoord(unit="px"))
    own = pkt.meta.get("haadf_coordinates", {}).get(axis)
    source = pkt.meta.get("source_spatial_coordinates", {}).get(axis)
    if own is None:
        return fallback
    if current is not None and source and source["unit"] == current.unit and source["scale"]:
        offset = own["offset"] + (current.offset - source["offset"]) / source["scale"] * own["scale"]
        scale = own["scale"] * current.scale / source["scale"]
        return serialize(AxisCoord(scale, offset, own["unit"], current.indices))
    # No calibration relating the two grids; do not present false regular spacing.
    if current is not None and current.indices is not None:
        return fallback
    return serialize(AxisCoord(own["scale"], own["offset"], own["unit"], own.get("indices")))


def raster_view(image, *, cmap, norm_mode="linear", percentile=99.5):
    """Encode display pixels only; missing support remains transparent."""
    display = np.where(image > 0, image, np.nan) if norm_mode == "log" else image
    mapped, lo, hi = apply_display_norm(display, norm_mode=norm_mode, percentile=percentile)
    if norm_mode == "log" and np.isfinite(mapped).any():
        mapped = np.log10(mapped)
        lo, hi = float(np.log10(lo)), float(np.log10(hi))
    if hi <= lo:
        hi = lo + 1.
    rgba = colormaps[cmap](np.clip((mapped - lo) / (hi - lo), 0, 1), bytes=True)
    rgba[~np.isfinite(mapped), 3] = 0
    buffer = io.BytesIO()
    imsave(buffer, rgba, format="png", origin="upper")
    return dict(data_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
                color_limits=[lo, hi], color_stops=[list(color[:3]) for color in colormaps[cmap](np.linspace(0, 1, 9))])


def haadf_display_axes(pkt):
    from .scratch_blocks.spatial_crop import companion_axes
    if pkt.haadf is None:
        return None
    try:
        axes = companion_axes(pkt, pkt.haadf, 'HAADF')
    except ValueError:
        return None
    if 'q' in axes:
        return None  # a q-resolved companion is not a scan-position image
    display = [a for a in axes if a != 't'][-2:]
    return (axes, display) if display else None


def haadf_plane(pkt, indices):
    layout = haadf_display_axes(pkt)
    if layout is None:
        return None
    axes, display = layout
    selection = tuple(indices[a] if a not in display else slice(None) for a in axes)
    image = pkt.haadf[selection]
    if image.ndim == 1:
        image = image[None, :]
    def coordinate(axis):
        return haadf_coordinate(pkt, axis)
    def label(axis):
        original = pkt.axis_label(axis)
        old_unit = pkt.coords[axis].unit if axis in pkt.coords else "px"
        return original.replace(f"({old_unit})", f"({coordinate(axis)['unit']})")
    geometry = dict(x_axis=display[-1], y_axis=display[-2] if len(display) == 2 else None,
                width=image.shape[1], height=image.shape[0],
                x_coord=coordinate(display[-1]), y_coord=coordinate(display[-2]) if len(display) == 2 else dict(offset=0., scale=1., unit="px"),
                x_label=label(display[-1]), y_label=label(display[-2]) if len(display) == 2 else "扫描行 (px)")
    return image, selection, geometry


def haadf_view(pkt, indices, *, cmap="magma", percentile=99.5, cache=None):
    plane = haadf_plane(pkt, indices)
    if plane is None:
        return None
    image, selection, geometry = plane
    if geometry['y_axis'] is None:
        return {**geometry, 'profile': image[0], 'y_label': 'HAADF intensity (a.u.)'}
    key = (selection, cmap, percentile)
    if cache and cache[0][0]() is pkt.haadf and cache[0][1] == key:
        raster = cache[0][2]
    else:
        raster = raster_view(image, cmap=cmap, percentile=percentile)
        if cache is not None:
            cache[:] = [(ref(pkt.haadf), key, raster)]
    return {**raster, **geometry}


def momentum_preview(pkt, requested, *, include_image=True, params=None, haadf_cache=None):
    """Import preview: select position/frame, retain every q and E channel."""
    params = params or {}
    indices = {a: i for a, i in select_indices(pkt, requested).items() if a != "q"}
    selection = tuple(indices[a] if a in indices else slice(None) for a in pkt.axes)
    remaining = [a for a in pkt.axes if a not in indices]
    image = np.moveaxis(pkt.data[selection], (remaining.index("q"), remaining.index("E")), (0, 1))
    energy = pkt.coords.get("E")
    unit = energy.unit if energy else "ch"
    factor, display_unit = energy_display_scale(pkt.axis_values("E"), unit)
    q = pkt.coords.get("q")
    mode = params.get("spectrum_scale", "linear")
    raster = raster_view(image, cmap="viridis", norm_mode=mode, percentile=params.get("percentile", 99.5))
    eq_map = dict(**raster, width=image.shape[1], height=image.shape[0],
                  x_coord=dict(offset=(energy.offset if energy else 0.) * factor,
                               scale=(energy.scale if energy else 1.) * factor, unit=display_unit),
                  y_coord=dict(offset=q.offset if q else 0., scale=q.scale if q else 1., unit=q.unit if q else "px"),
                  x_label=f"能量损失 ΔE ({display_unit})", y_label=pkt.axis_label("q"),
                  color_label="asinh scaled" if mode == "asinh" else "log₁₀ intensity" if mode == "log" else "Intensity (a.u.)",
                  norm_mode=mode)
    result = dict(indices=indices, eq_map=eq_map,
                  axes=[dict(name=a, size=pkt.data.shape[pkt.axes.index(a)], value=i) for a, i in indices.items()])
    notes = ["局部 E–q 图（保留完整 q / E 轴，未做空间或动量积分；强度缩放仅用于显示）"]
    if mode == "log":
        notes.append("log 下非正强度不显示，科学数据保持不变")
    return _finish_preview(result, pkt, params, include_image, haadf_cache, notes,
                           has_signal=np.isfinite(image).any())


def _finish_preview(result, pkt, params, include_image, haadf_cache, notes, *, has_signal, fit_paused=False):
    # Preserve the descriptive API note, but only report actionable diagnostics in the gallery.
    warnings = []
    if not has_signal:
        warnings.append("当前位置无有效 EELS 支持，未补零或改选位置")
    if fit_paused:
        warnings.append("拟合暂停 / 未配置，仅显示原谱")
    if include_image:
        result["haadf"] = haadf_view(pkt, result["indices"], cmap=params.get("haadf_cmap", "magma"),
                                    percentile=params.get("percentile", 99.5), cache=haadf_cache)
        if pkt.haadf is not None and pkt.haadf.ndim and result["haadf"] is None:
            warnings.append("HAADF 与当前命名网格不匹配，未启用伪联动")
    return to_jsonable(dict(result, warnings=warnings, note="；".join(notes + warnings)))


def outside_q_background(pkt, indices):
    ranges = pkt.meta.get(RANGES)
    return bool(ranges and 'q' in indices and selected_q(ranges, indices['q']) is None)


def local_display_curves(pkt, raw, indices, raw_indices, *, background):
    curves = {"原始谱": local_curve(raw, raw.data, indices if raw_indices is None else raw_indices)}
    extrapolated = np.zeros(len(pkt.axis_values("E")), bool)
    if background and pkt.background is not None and not pkt.meta.get("unavailable") and not outside_q_background(pkt, indices):
        from .fit_display import full_background_curve
        scientific_bg = local_curve(pkt, pkt.background, indices)
        view_bg = full_background_curve(pkt, indices)
        curves["拟合谱"] = np.where(np.isfinite(curves["原始谱"]), view_bg, np.nan)
        curves["残差"] = curves["原始谱"] - curves["拟合谱"]
        extrapolated = np.isfinite(curves["拟合谱"]) & ~np.isfinite(scientific_bg)
    return curves, extrapolated


def spectrum_preview(pkt, raw, requested, *, background=True, include_image=True, params=None,
                     momentum_map=False, haadf_cache=None, raw_indices=None):
    if momentum_map and "q" in pkt.axes:
        return momentum_preview(pkt, requested, include_image=include_image, params=params, haadf_cache=haadf_cache)
    params = params or {}
    indices = select_indices(pkt, requested)
    curves, extrapolated = local_display_curves(pkt, raw, indices, raw_indices, background=background)
    coord = pkt.coords.get("E")
    factor = 1000. if coord and coord.unit == "eV" else 1.
    # Match all shared fitting windows, which are explicitly stored in meV.
    unit = "meV" if coord and coord.unit in ("meV", "eV") else coord.unit if coord else "ch"
    native_x = pkt.axis_values("E")
    x = native_x * factor
    native_factor, display_unit = energy_display_scale(native_x, coord.unit if coord else unit)
    display_factor = native_factor / factor
    residual_label = "Counts / Intensity (a.u.)"
    if "残差" in curves:
        curves["残差"], residual_label = apply_energy_display_weight(native_x, curves["残差"], params.get("weight_mode", "none"))
    skipped = background and outside_q_background(pkt, indices)
    windows = [] if skipped else (pkt.meta.get("window_editor") or {}).get("primary", [])
    display_lo = max(float(np.min(x)), min(a for a, _ in windows)) if params.get("display_from_fit_start") and windows else float(np.min(x))
    result = dict(indices=indices, x=x, curves=curves, energy_unit=unit,
                  display=dict(x_factor=display_factor, channel_step=abs(coord.scale * factor) if coord else 1.,
                               energy_unit=display_unit, x_label=f"能量损失 ΔE ({display_unit})",
                               y_label="Counts / Intensity (a.u.)", residual_label=residual_label,
                               scale=params.get("spectrum_scale", "linear"), lo=display_lo, hi=float(np.max(x))),
                  extrapolated=extrapolated,
                  axes=[dict(name=a, size=pkt.data.shape[pkt.axes.index(a)],
                             value=indices[a]) for a in indices])
    notes = ["局部 EELS（位置与 q 均显式选择，未积分）" if "q" in pkt.axes else "局部 EELS（未做空间积分）"]
    if skipped:
        result["background_skipped"] = OUTSIDE
        notes.append(OUTSIDE)
    if np.any(extrapolated):
        notes.append("窗外模型为显示外推，不改变下游科学数组/有效域")
    return _finish_preview(result, pkt, params, include_image, haadf_cache, notes,
                           has_signal=np.isfinite(curves["原始谱"]).any(), fit_paused=bool(pkt.meta.get("unavailable")))
