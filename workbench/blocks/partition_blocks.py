"""[Category: Partition] Automatic HAADF/Spectral partitioning & Cross-Branch Spectrum Comparison."""
from __future__ import annotations

from typing import Any
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec, register_block
from ..kernels.large_arrays import check_dense_work, reduce_array
from ..kernels.spectral import _spectrum_tiles
from ..packet import DataPacket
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
    k = max(2, min(5, int(params.get("n_regions", 3))))
    method = str(params.get("method", "haadf_quantile"))
    if method not in ("haadf_quantile", "spectral_kmeans"):
        raise ValueError("未知分区方法")
    warnings = list(pkt.warnings)

    if pkt.data.ndim < 3:
        raise ValueError("自动分区需要三维谱像数据 (例如 [y, x, E] 或 [z, q, E])")

    spectra = np.moveaxis(pkt.data, pkt.axes.index("E"), -1)
    sp_shape = spectra.shape[:-1]
    # A pixel takes part when it has any measured channel. Requiring every
    # channel would reject all spectra after a non-wrapping energy shift
    # (ZLP Align) or a background fit, which leave NaN at the ends of each spectrum.
    valid_grid = np.empty(sp_shape, dtype=bool)
    partial = np.zeros(spectra.shape[-1], dtype=bool)  # NaN in at least one participating pixel
    for tile in _spectrum_tiles(spectra.shape):
        finite = np.isfinite(spectra[tile])
        valid_grid[tile] = finite.any(axis=-1)
        partial |= (~finite & valid_grid[tile][..., None]).reshape(-1, spectra.shape[-1]).any(axis=0)
    valid_px = valid_grid.ravel()

    if not np.any(valid_px):
        raise ValueError("自动分区没有有效谱，请先检查数据支持域")
    label_flat = np.full(valid_px.shape, -1, dtype=int)
    if method == "haadf_quantile" and pkt.haadf is not None and pkt.haadf.shape == sp_shape:
        h_flat = pkt.haadf.reshape(-1)
        valid_px &= np.isfinite(h_flat)
        vals = h_flat[valid_px]
        if not vals.size:
            raise ValueError("HAADF 与 EELS 没有共同有效支持域")
        edges = np.percentile(vals, np.linspace(0, 100, k + 1))
        edges[0] -= 1e-9
        edges[-1] += 1e-9
        label_flat[valid_px] = np.clip(np.digitize(vals, edges) - 1, 0, k - 1)
    else:
        if method == "haadf_quantile":
            warnings.append("HAADF 缺失或网格不匹配；本次使用谱形聚类分区，需复核。")
            method = "spectral_kmeans"
        # A full deterministic SVD is not streamable in this implementation.
        # Account for the gather, LAPACK copy, reduced U/V and gesdd workspace.
        # Cluster only on channels measured in every participating pixel.
        common = np.flatnonzero(~partial)
        if common.size < 2:
            raise ValueError("各谱没有共同的有效能量通道，无法按谱形分区；请先裁剪或积分")
        channels = slice(common[0], common[-1] + 1) if common[-1] - common[0] + 1 == common.size else common
        m, n = int(valid_px.sum()), common.size
        rank = min(m, n)
        check_dense_work(8 * (2*m*n + (m+n)*rank + 4*rank**2), '谱分区完整 SVD')
        sub = spectra[..., channels][valid_grid]  # owned gather, not a reshaped copy of the full input
        sub -= np.mean(sub, axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(sub, full_matrices=False)
        n_comp = min(4, u.shape[1])
        feats = u[:, :n_comp] * s[:n_comp]
        del sub, u, s, _  # no longer needed by k-means or the region reductions
        label_flat[valid_px] = _simple_kmeans(feats, k=k)

    label_map = label_flat.reshape(sp_shape)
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

    meta = dict(pkt.meta)
    meta["partition_label_map"] = label_map.astype(float)
    meta["partition_count"] = k
    meta["partition_method"] = method
    meta["partition_source"] = pkt
    meta["partition_area_masks"] = area_masks

    # Downstream sees reduced 1D multi-spectra + preserved masks & HAADF!
    return pkt.copy_with(
        kind="multi_spectra",
        axes=["E"],
        data=mean_all,
        coords={"E": pkt.coords["E"]} if "E" in pkt.coords else {},
        masks=new_masks,
        series=region_series,
        meta=meta,
        warnings=warnings,
        provenance=pkt.provenance + [f"auto_partition_{method}_k{k}"],
    )


def _render_auto_partition(pkt: DataPacket, params: dict[str, Any], _ctx: dict[str, Any]):
    label_map = pkt.meta.get("partition_label_map")
    normalize = bool(params.get("normalize", False))
    stack_offset = float(params.get("stack_offset", 0.0))

    figs = []
    if isinstance(label_map, np.ndarray) and label_map.ndim == 2:
        display_map = np.where(label_map >= 0, label_map + 1.0, np.nan)
        base_img = pkt.haadf if (pkt.haadf is not None and pkt.haadf.shape == label_map.shape) else display_map
        figs.append(
            make_image_figure(
                base_img,
                slot_id="partition_haadf_overlay",
                title=f"自动分区空间分布叠加图 ({pkt.sample_id})",
                cmap="magma" if pkt.haadf is not None else "viridis",
                overlay_mask=display_map,
            )
        )
        figs.append(
            make_image_figure(
                display_map,
                slot_id="partition_mask_map",
                title=f"离散分区编号掩膜 (k={pkt.meta.get('partition_count', 3)})",
                cmap="viridis",
            )
        )

    e_vals = pkt.axis_values("E")
    figs.append(
        make_spectra_figure(
            e_vals,
            pkt.series or {"平均谱": pkt.data},
            slot_id="partition_region_spectra",
            title=f"各自动分区平均 EELS 谱 ({pkt.sample_id})",
            e_label=pkt.axis_label("E"),
            normalize=normalize,
            stack_offset=stack_offset,
        )
    )

    counts_summary = {
        name: f"{100.0 * float(np.mean(m)):.1f}%"
        for name, m in pkt.masks.items()
    }
    return figs, counts_summary, "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)


register_block(
    BlockDefinition(
        block_id="auto_partition",
        title="自动分区并提取区域谱",
        category="partition",
        summary="按同谱 HAADF 强度分位数或三维 EELS 谱特征 (SVD+KMeans) 自动划分空间区域，同时输出分区掩膜与各区代表性谱",
        produces_desc="输出空间分区图 + 多区域 1D EELS 谱集 [E]",
        requires_all_axes=["E"],
        requires_min_spatial_dims=2,
        params=[
            ParamSpec(
                name="method",
                label="分区判据",
                kind="select",
                tier="heavy",
                default="haadf_quantile",
                options=[
                    {"value": "haadf_quantile", "label": "同谱 HAADF 衬度分位数分区"},
                    {"value": "spectral_kmeans", "label": "EELS 谱形状聚类 (SVD + K-Means)"},
                ],
            ),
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
