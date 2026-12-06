"""[Category: Partition] Automatic HAADF/Spectral partitioning & Cross-Branch Spectrum Comparison."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.large_arrays import check_dense_work, reduce_array
from ..kernels.spectral import _spectrum_tiles
from ..packet import DataPacket
from .. import registered_sum
from ..plotting import make_image_figure, make_spectra_figure


def _simple_kmeans(features: np.ndarray, k: int, iters: int = 25) -> np.ndarray:
    """Deterministic quantile-seeded K-Means without external sklearn dependency."""
    n = features.shape[0]
    if n <= k:
        return np.arange(n) % max(k, 1)
    # Seed deterministically along first principal norm quantiles
    norms = np.linalg.norm(features, axis=1)
    qs = np.linspace(10, 90, k)
    centers = np.stack(
        [features[int(np.argmin(np.abs(norms - np.percentile(norms, q))))] for q in qs],
        axis=0,
    )
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        dists = np.sum((features[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cid in range(k):
            members = features[labels == cid]
            if len(members) > 0:
                centers[cid] = np.mean(members, axis=0)
    # Order cluster IDs by mean feature intensity for stable, repeatable naming!
    order = np.argsort([np.mean(norms[labels == cid]) if np.any(labels == cid) else -1e9 for cid in range(k)])
    remap = np.zeros(k, dtype=int)
    for new_id, old_id in enumerate(order):
        remap[old_id] = new_id
    return remap[labels]


def _compute_auto_partition(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]) -> DataPacket:
    from ..scratch_blocks.spatial_crop import companion_axes
    from ..kernels.region_geometry import assign_regions
    k = int(params.get("n_regions", 3))
    method = params.get("method", "contrast")
    if method not in ("manual","spatial_position","haadf_quantile","spectral_kmeans","contrast") or not 2 <= k <= 5:
        raise ValueError("未知分区方法或分区数须为 2–5")
    registered = registered_sum.enabled(params)
    if registered:
        if pkt.haadf is None:
            raise ValueError('配准分区均谱需要配对 HAADF。')
        if 't' in pkt.axes:
            from ..scratch_blocks.frame_stack import _stack_packet
            pkt = _stack_packet(pkt, {**params, 'align_zlp': True, 'stack_mode': 'mean'}, {})
    warnings = list(pkt.warnings)
    axes = [a for a in pkt.axes if a != "E"]
    spectra = np.moveaxis(pkt.data, pkt.axes.index("E"), -1)
    sp_shape = spectra.shape[:-1]
    # Matched z,q images retain their legacy two-dimensional grid; otherwise
    # partition real scan positions, sharing boundaries across q and frames.
    plane = [a for a in axes if a in ("x","y","z")]
    if axes == ["z","q"] and pkt.haadf is not None and pkt.haadf.shape == sp_shape:
        plane = axes
    if not 1 <= len(plane) <= 2:
        raise ValueError("分区需要一或两个空间轴")
    reduce = tuple(i for i,a in enumerate(axes) if a not in plane)
    def lift(array, names):
        order = [a for a in axes if a in names]
        return array.transpose([names.index(a) for a in order]).reshape(
            [sp_shape[i] if a in names else 1 for i,a in enumerate(axes)])
    h = None
    if pkt.haadf is not None:
        try:
            h = np.broadcast_to(lift(pkt.haadf, companion_axes(pkt,pkt.haadf,"HAADF")), sp_shape)
        except ValueError:
            warnings.append("HAADF 网格不匹配，未使用该图。")
    if h is None and method == "haadf_quantile":
        warnings.append("HAADF 缺失或网格不匹配；本次使用谱形聚类分区，需复核。")
        method = "spectral_kmeans"

    valid_grid = np.empty(sp_shape, bool)
    partial = np.zeros(spectra.shape[-1], bool)
    for tile in _spectrum_tiles(spectra.shape):
        finite = np.isfinite(spectra[tile])
        participating = finite.any(axis=-1)
        if h is not None:
            participating &= np.isfinite(h[tile])
        valid_grid[tile] = participating
        if method == "spectral_kmeans":
            partial |= (~finite & participating[...,None]).reshape(-1,spectra.shape[-1]).any(axis=0)
    if not valid_grid.any():
        raise ValueError("HAADF 与 EELS 没有共同有效支持域或没有有效谱")
    valid = valid_grid.any(axis=reduce)
    if h is not None:
        guide = reduce_array(np.where(valid_grid,h,np.nan),reduce)
    else:
        guide = reduce_array(spectra, reduce + (spectra.ndim-1,))
    score = guide
    if method == "spectral_kmeans":
        common = np.flatnonzero(~partial)
        if common.size < 2:
            raise ValueError("各谱没有共同的有效能量通道，无法按谱形分区；请先裁剪或积分")
        m,n = int(valid_grid.sum()),common.size
        rank = min(m,n)
        check_dense_work(8*(2*m*n + (m+n)*rank + 4*rank**2), '谱分区完整 SVD')
        # Gather measured rows only, including non-contiguous common channels.
        sub = np.empty((m,n))
        start = 0
        for tile in _spectrum_tiles(spectra.shape):
            rows = spectra[tile][valid_grid[tile]]
            sub[start:start+len(rows)] = rows[:,common]
            start += len(rows)
        sub -= np.mean(sub,axis=0)
        u,s,_ = np.linalg.svd(sub,full_matrices=False)
        feats = u[:,:4]*s[:4]
        del sub,u,s,_
        classes = np.full(sp_shape,-1)
        classes[valid_grid] = _simple_kmeans(feats,k)
        votes = np.stack([(classes==i).sum(axis=reduce) for i in range(k)])
        base = votes.argmax(axis=0)
        score = base.astype(float)
    else:
        if method == 'spatial_position':
            # Longest occupied dimension, not the size of the padded canvas.
            positions = np.nonzero(valid)
            axis = int(np.argmax([np.ptp(v) for v in positions]))
            pos = np.arange(valid.shape[axis]).reshape([valid.shape[axis] if i == axis else 1 for i in range(valid.ndim)])
            score = np.broadcast_to(pos,valid.shape)
        measured = score[valid]
        edges = (np.linspace(measured.min(), measured.max(), k+1)[1:-1] if method == 'contrast'
                 else np.percentile(measured,np.arange(1,k)*100/k))
        base = np.searchsorted(edges,score,side='right')
        if method == 'haadf_quantile':
            score = base  # geodesic/stripe costs on quantile classes, not raw contrast
    # The editor always receives a 2-D raster (one row for a line scan).
    v = np.atleast_2d(valid)
    cuts = []
    try:
        if params.get('connected', True):
            from ..kernels.nan_lines import require_contiguous
            require_contiguous(pkt, plane, "连通分区（可关闭四邻接）")
        labels,cuts = assign_regions(np.atleast_2d(score),v,np.atleast_2d(base),k,{**params,'method':method})
    except ValueError as exc:
        # Remain editable even when the support geometry cannot satisfy k,
        # or the user hasn't finished drawing yet. No tentative science output.
        warnings.append(str(exc))
        labels = np.full(v.shape,-1)
    label_map = np.where(valid_grid,lift(labels.reshape(valid.shape),plane),-1)
    region_series: dict[str, np.ndarray] = {}
    new_masks = dict(pkt.masks)
    area_masks = {}

    for cid in range(k):
        mask_c = label_map == cid
        area_masks[cid + 1] = mask_c
        if np.any(mask_c):
            tag = f"area {cid + 1}"
            new_masks[tag] = mask_c
            region_series[tag] = np.zeros(spectra.shape[-1])

    meta = dict(pkt.meta)
    background = pkt.background
    if registered and region_series:
        # Each area gets its OWN reference and support. Never average the means
        # of independently registered areas to manufacture the all-region mean.
        loc = [a for a in axes if a != 'q']
        factors = {a:pkt.data.shape[pkt.axes.index(a)] for a in loc}
        diagnostics = {}
        def registered_mean(tag, membership):
            source = pkt.copy_with(background=pkt.background if tag == 'all' else None, masks={})
            out = registered_sum.reduce_groups(source, factors, set(axes), slice(None), 'mean_valid',
                                               params, pkt.coords, membership)
            diagnostics[tag] = out.meta['registered_sum']
            warnings.extend(w for w in out.warnings if w not in warnings)
            return out
        full = registered_mean('all', valid_grid)
        mean_all, background = full.data, full.background
        for cid, mask in area_masks.items():
            tag = f'area {cid}'
            if tag in region_series:
                region_series[tag] = registered_mean(tag, mask).data
        meta['partition_registered_means'] = diagnostics
    else:
        # Only gather tile-sized sets of complete rows. Do not materialize a copy
        # of every valid spectrum just to compute the all-region mean.
        # Per-channel means over the pixels measured at that channel (NaN where none).
        mean_all = np.zeros(spectra.shape[-1])
        counts = {None: np.zeros(spectra.shape[-1], dtype=np.intp),
                  **{tag: np.zeros(spectra.shape[-1], dtype=np.intp) for tag in region_series}}

        def accumulate(total, key, rows):
            use = np.isfinite(rows)
            total += np.sum(rows, axis=0, where=use, dtype=np.float64)
            counts[key] += use.sum(axis=0)

        for tile in _spectrum_tiles(spectra.shape):
            part = spectra[tile]
            accumulate(mean_all, None, part[valid_grid[tile]])
            for cid, mask in area_masks.items():
                tag = f'area {cid}'
                if tag in region_series:
                    accumulate(region_series[tag], tag, part[mask[tile]])
        for key, total in ((None, mean_all), *region_series.items()):
            np.divide(total, counts[key], out=total, where=counts[key] > 0)
            total[counts[key] == 0] = np.nan

    meta.pop('partition_segments', None)
    meta["partition_label_map"] = labels.astype(float)
    meta["partition_guide"] = np.atleast_2d(guide)
    from ..spectrum_preview import haadf_coordinate
    grid = []
    for a in plane:
        c = (haadf_coordinate(pkt, a) if h is not None else
             pkt.coords[a].to_dict() if a in pkt.coords else dict(offset=0., scale=1., unit='px'))
        grid.append(dict(axis=a, size=sp_shape[axes.index(a)], **c))
    if len(grid) == 1:
        grid.insert(0, dict(axis='行', size=1, offset=0., scale=1., unit='px'))
    meta['partition_grid'] = grid
    meta['partition_haadf_guide'] = h is not None
    meta["partition_cuts"] = cuts
    meta["unavailable"] = not (labels >= 0).any()
    meta["partition_count"] = k
    meta["partition_method"] = method
    meta["partition_source"] = pkt
    meta["partition_area_masks"] = area_masks

    # Downstream sees reduced 1D multi-spectra + preserved masks & HAADF!
    return pkt.copy_with(
        kind="multi_spectra",
        axes=["E"],
        data=mean_all, background=background,
        coords={"E": pkt.coords["E"]} if "E" in pkt.coords else {},
        masks=new_masks,
        series=region_series,
        meta=meta,
        warnings=warnings,
        provenance=pkt.provenance + (["registered_area_means"] if registered and region_series else []) + [f"auto_partition_{method}_k{k}"],
    )


def _render_auto_partition(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    label_map = pkt.meta.get("partition_label_map")
    normalize = bool(params.get("normalize", False))
    stack_offset = float(params.get("stack_offset", 0.0))

    figs = []
    if isinstance(label_map, np.ndarray) and label_map.ndim == 2:
        display_map = np.where(label_map >= 0, label_map + 1.0, np.nan)
        base_img = pkt.meta["partition_guide"]
        haadf_guide = pkt.meta['partition_haadf_guide']
        y, x = pkt.meta['partition_grid']
        grid = {f'{dim}_vals': np.asarray(c['values']) if 'values' in c else c['offset'] + np.arange(c['size']) * c['scale']
                for dim,c in [('x',x),('y',y)]}
        grid.update({f'{dim}_label': f"{c['axis']} ({c['unit']})" for dim,c in [('x',x),('y',y)]})
        figs.append(
            make_image_figure(
                base_img,
                slot_id="partition_haadf_overlay",
                title=f"分区空间分布叠加图 ({pkt.sample_id})",
                cmap="magma" if haadf_guide else "viridis",
                overlay_mask=display_map, local_origin=haadf_guide, **grid,
            )
        )
        figs.append(
            make_image_figure(
                display_map,
                slot_id="partition_mask_map", **grid,
                title=f"离散分区编号掩膜 (k={pkt.meta.get('partition_count', 3)})",
                cmap="viridis", local_origin=haadf_guide,
            )
        )

    e_vals = pkt.axis_values("E")
    figs.append(
        make_spectra_figure(
            e_vals,
            pkt.series or {"平均谱": pkt.data},
            slot_id="partition_region_spectra",
            title=f"各分区平均 EELS 谱 ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            normalize=normalize,
            stack_offset=stack_offset,
        )
    )

    counts_summary = {
        f'area {i+1}': f"{100 * (label_map == i).sum() / max(1,(label_map >= 0).sum()):.1f}%"
        for i in range(pkt.meta['partition_count'])
    }
    return figs, counts_summary, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


register_block(
    BlockDefinition(
        block_id="auto_partition",
        title="分区",
        category="partition",
        summary="在共同有效像素上按图像衬度、空间位置或谱形聚类分区；默认四邻接生长。可限定单方向直线，或在原图上拖线/手绘区域。输出独立区域和逐通道有效均谱。",
        produces_desc="输出空间分区图 + 多区域 1D EELS 谱集 [E]",
        requires_all_axes=["E"],
        requires_any_axes=['x','y','z'],
        params=[
            ParamSpec(
                name="method",
                label="分区判据",
                kind="select",
                tier="heavy",
                default="contrast",
                options=[
                    {"value": "manual", "label": "手动分区"},
                    {'value':'contrast','label':'图像衬度（HAADF 优先，缺图用 EELS 均强度）'},
                    {'value':'spatial_position','label':'按空间位置（不按强度）'},
                    {"value": "haadf_quantile", "label": "同谱 HAADF 衬度分位数分区"},
                    {"value": "spectral_kmeans", "label": "EELS 谱形状聚类 (SVD + K-Means)"},
                ],
            ),
            *registered_sum.controls(temporal=True),
            ParamSpec("connected", "每区联通（四邻接）", kind="checkbox", default=True),
            ParamSpec("one_direction", "单方向直线边界", kind="checkbox", default=False),
            ParamSpec("direction", "分区方向", kind="select", default="horizontal", options=[
                {"value":"horizontal","label":"x"},{"value":"vertical","label":"y"}]),
            ParamSpec("cuts","直线边界",kind="hidden",default=[]),
            ParamSpec("polygons","手绘轮廓",kind="hidden",default=[]),
            ParamSpec("n_regions", "分区数量 k", kind="number", tier="heavy", default=3, min_val=2, max_val=5, step=1),
            ParamSpec("normalize", "峰值归一化叠谱 (实时)", kind="checkbox", tier="light", default=False),
            ParamSpec("stack_offset", "纵向瀑布错位间距 (实时)", kind="slider", tier="light", default=0.0, min_val=0.0, max_val=500.0, step=10.0),
        ],
        compute_fn=_compute_auto_partition,
        render_fn=_render_auto_partition,
    )
)


# --- Block 2: Cross-Branch Spectrum Comparison (with Reference Slot!) ---

def _extract_1d_curves(pkt: DataPacket, prefix: str = "") -> dict[str, np.ndarray]:
    if pkt.series:
        return {f"{prefix}{k}": v for k, v in pkt.series.items()}
    if "E" in pkt.axes:
        if pkt.data.ndim == 1:
            return {f"{prefix}EELS 谱": pkt.data}
        sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
        name = f"area {pkt.meta['area_index']}" if "area_index" in pkt.meta else "均值谱"
        return {f"{prefix}{name}": reduce_array(pkt.data, sp, 'nanmean')}
    return {}


def _compute_cross_compare(pkt: DataPacket, params: dict[str, Any], ctx: dict[str, Any]) -> DataPacket:
    ref_ids = params.get("ref_node_ids")
    if ref_ids is None:  # v1 recipes
        ref_ids = [params["ref_node_id"]] if params.get("ref_node_id") else []
    if not isinstance(ref_ids, list):
        raise ValueError("对比输入须为节点列表")
    node_packets: dict[str, DataPacket] = ctx.get("node_packets", {})

    merged = dict(_extract_1d_curves(pkt, prefix=""))
    e_main = pkt.axis_values("E")

    for head, ref_node_id in enumerate(dict.fromkeys(ref_ids), start=2):
        if ref_node_id not in node_packets:
            raise ValueError(f"对比输入不存在或不可用: {ref_node_id}")
        ref_pkt = node_packets[ref_node_id]
        if ref_pkt.meta.get("unavailable"):
            raise ValueError(f"对比输入暂停: {ref_node_id}")
        main_unit = pkt.coords["E"].unit if "E" in pkt.coords else "ch"
        ref_unit = ref_pkt.coords["E"].unit if "E" in ref_pkt.coords else "ch"
        if main_unit != ref_unit:
            raise ValueError("对比输入能量单位不同，请先统一标尺")
        if "E" in ref_pkt.axes:
            e_ref = ref_pkt.axis_values("E")
            for k, curve in _extract_1d_curves(ref_pkt, prefix=f"[输入 {head}] ").items():
                if len(curve) == len(e_main) and np.allclose(e_ref, e_main, atol=1e-4):
                    merged[k] = curve
                else:
                    order = np.argsort(e_ref)
                    if np.any(np.diff(e_ref[order]) <= 0):
                        raise ValueError("对比分支能量标尺须包含不同的有效通道坐标")
                    merged[k] = np.interp(e_main, e_ref[order], curve[order], left=np.nan, right=np.nan)

    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    if pkt.data.ndim == 1:
        base_1d = pkt.data
    elif not pkt.series:
        base_1d = next(iter(merged.values()))  # already reduced the main input
    else:
        base_1d = reduce_array(pkt.data, sp, 'nanmean')
    return pkt.copy_with(
        kind="multi_spectra",
        axes=["E"],
        data=base_1d,
        coords={"E": pkt.coords["E"]} if "E" in pkt.coords else {},
        series=merged,
        provenance=pkt.provenance + [f"cross_compare_{ref_ids or 'self'}"],
    )


def _render_cross_compare(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    normalize = bool(params.get("normalize", True))
    stack_offset = float(params.get("stack_offset", 0.25))
    show_diff = bool(params.get("show_diff", False))
    e_vals = pkt.axis_values("E")

    curves = dict(pkt.series) if pkt.series else {"主分支谱": pkt.data}
    figs = [
        make_spectra_figure(
            e_vals,
            curves,
            slot_id="cross_branch_overlay",
            title=f"跨分支叠谱对比 ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            normalize=normalize,
            stack_offset=stack_offset if normalize else stack_offset * 100.0,
        )
    ]

    keys = list(curves.keys())
    if show_diff and len(keys) >= 2:
        c0, c1 = curves[keys[0]], curves[keys[-1]]
        if normalize:
            c0 = c0 / max(float(np.nanmax(np.abs(c0))), 1e-12)
            c1 = c1 / max(float(np.nanmax(np.abs(c1))), 1e-12)
        figs.append(
            make_spectra_figure(
                e_vals,
                {f"差谱: ({keys[0]}) - ({keys[-1]})": c0 - c1},
                slot_id="cross_branch_diff",
                title=f"跨分支差谱分析 ({pkt.sample_id})",
                e_label=pkt.axis_label("E"),
            )
        )

    return figs, {"合并谱线数": len(curves)}, "ok", ""


register_block(
    BlockDefinition(
        block_id="cross_branch_compare",
        title="跨分支叠谱与差谱对比",
        category="partition",
        summary="多头输入：主分支加上勾选的其他分支，在同一坐标系下叠谱；可选首末谱求差。所有输入参与依赖重算，禁止循环引用。",
        produces_desc="输出合并对比谱集与可选差谱图 [E]",
        requires_all_axes=["E"],
        params=[
            ParamSpec(
                name="ref_node_ids",
                label="对比输入",
                kind="node_refs",
                tier="heavy",
                default=[],
                description="多选其他含 E 轴的分支；主输入为父节点。",
            ),
            ParamSpec("normalize", "峰值归一化对齐 (实时)", kind="checkbox", tier="light", default=True),
            ParamSpec("stack_offset", "纵向瀑布间距 (实时)", kind="slider", tier="light", default=0.25, min_val=0.0, max_val=2.0, step=0.05),
            ParamSpec("show_diff", "同时输出首末两条谱的差谱图 (实时)", kind="checkbox", tier="light", default=True),
        ],
        compute_fn=_compute_cross_compare,
        render_fn=_render_cross_compare,
    )
)
