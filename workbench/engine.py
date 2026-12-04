"""Cached workflow DAG with independent region ports, multi-input blocks and recipe replay."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import uuid
import numpy as np
from threading import RLock

from .block_spec import BLOCK_REGISTRY, BlockResult
from .fit_jobs import fit_checkpoint
from .kernels.large_arrays import float64_input
from .kernels.nan_lines import SpatialGridGap, pretrim_indices, trim_nan_lines
from .kernels.npy_io import AxisCoord, PairedAcquisitionItem, to_jsonable
from .packet import DataPacket
from .plotting import energy_display_scale
from .spectrum_preview import OUTPUT_VIEWERS, supports_preview
from . import recipe_files, linked_output
from .figure_data_export import DATA_FORMATS, figure_context


def _science_packet(packet):
    """Retain the float64 data/HAADF contract without anonymous multi-GiB casts."""
    data = float64_input(packet.data)
    haadf = float64_input(packet.haadf) if packet.haadf is not None else None
    return packet if data is packet.data and haadf is packet.haadf else packet.copy_with(data=data, haadf=haadf)


@dataclass
class GraphNode:
    node_id: str
    block_id: str
    parent_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    checked_figures: dict[str, int] = field(default_factory=dict)  # PPT pages (legacy field)
    checked_exports: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self):
        return {"node_id": self.node_id, "block_id": self.block_id, "parent_id": self.parent_id,
                "params": to_jsonable(self.params), "checked_figures": dict(self.checked_figures),
                "checked_exports": deepcopy(self.checked_exports)}


RETIRED_FIT_VIEW_PARAMS = {'preview_position', 'show_fit', 'residual_norm'}


class WorkbenchEngine:
    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.recipes_dir = self.workspace_dir / "recipes"
        self.recipes_dir.mkdir(parents=True, exist_ok=True)
        self.nodes: dict[str, GraphNode] = {}
        self.node_order: list[str] = []
        self.cached_packets: dict[str, DataPacket] = {}
        self.cached_results: dict[str, BlockResult] = {}
        self.dirty_nodes: set[str] = set()
        self._claim_checks: dict[str, tuple[DataPacket, dict]] = {}
        self._haadf_preview_cache = []
        self.active_dataset: PairedAcquisitionItem | None = None
        self.datasets: dict[str, PairedAcquisitionItem] = {}  # trusted service-side acquisition catalog
        self.export_settings = {"image_format": "png", "data_format": "npy"}
        self.recipe_filename = None
        self._lock = RLock()
        self._graph_revision = 0

    @contextmanager
    def _transaction(self):
        with self._lock:
            # Cache arrays are immutable-by-convention; do not copy experimental cubes.
            snapshot = (deepcopy(self.nodes), list(self.node_order), dict(self.cached_packets),
                        dict(self.cached_results), set(self.dirty_nodes), self.active_dataset, dict(self._claim_checks), dict(self.datasets), dict(self.export_settings), self.recipe_filename)
            try:
                yield
                self._graph_revision += 1
            except Exception:
                (self.nodes, self.node_order, self.cached_packets, self.cached_results,
                 self.dirty_nodes, self.active_dataset, self._claim_checks, self.datasets, self.export_settings, self.recipe_filename) = snapshot
                raise

    def snapshot(self):
        """Freeze graph/configuration for Play while retaining immutable cached arrays."""
        with self._lock:
            frozen = copy(self)
            frozen.nodes = deepcopy(self.nodes)
            frozen.node_order = list(self.node_order)
            frozen.cached_packets = dict(self.cached_packets)
            frozen.cached_results = dict(self.cached_results)
            frozen.dirty_nodes = set(self.dirty_nodes)
            frozen._claim_checks = dict(self._claim_checks)
            frozen._haadf_preview_cache = []
            frozen.datasets = dict(self.datasets)
            frozen.export_settings = dict(self.export_settings)
            frozen._lock = RLock()
            return frozen

    def _dependencies(self, node):
        if node.block_id == "export_sink":
            producers = [nid for nid in self.node_order if self.nodes[nid].block_id != "export_sink"]
            upstream = {dep for nid in producers for dep in self._dependencies(self.nodes[nid])}
            return [nid for nid in producers if nid not in upstream]
        refs = node.params.get("ref_node_ids", [])
        if not isinstance(refs, list):
            raise ValueError("对比输入必须是节点列表")
        legacy = node.params.get("ref_node_id")
        return list(dict.fromkeys(([node.parent_id] if node.parent_id else []) + refs + ([legacy] if legacy else [])))

    @staticmethod
    def _title(node):
        return f"area {int(node.params['area_index'])}" if node.block_id == "partition_area" else BLOCK_REGISTRY[node.block_id].title

    def _clear(self):
        self.recipe_filename = None
        self.nodes.clear()
        self.node_order.clear()
        self.cached_packets.clear()
        self.cached_results.clear()
        self.dirty_nodes.clear()
        self._claim_checks.clear()
        self._haadf_preview_cache.clear()

    def clear_workflow(self):
        """Explicit UI clear: remove graph/caches, never source files or saved recipes."""
        with self._transaction():
            self._clear()

    def clear_session(self):
        """Release all session arrays/source references before temporary files are removed."""
        with self._transaction():
            self._clear()
            self.active_dataset = None
            self.datasets.clear()

    def set_dataset(self, item: PairedAcquisitionItem):
        with self._transaction():
            self.active_dataset = item
            self.register_datasets([item])
            self.cached_packets.clear()
            self.cached_results.clear()
            self._claim_checks.clear()
            self.dirty_nodes = set(self.nodes)
            if not self.nodes:
                self.reset_to_default_seed()
            else:
                self.execute_dirty()

    def register_datasets(self, items):
        """Only acquisitions discovered by the service; recipe keys never open arbitrary paths."""
        with self._lock:
            incoming = dict(self.datasets)
            for item in items:
                previous = incoming.get(item.group_key)
                if previous and previous.eels_path.resolve() != item.eels_path.resolve():
                    raise ValueError(f"数据键冲突: {item.group_key}；请使用不同采集前缀后再导入，不能静默替换固定来源")
                incoming[item.group_key] = item
            self.datasets = incoming
            self._graph_revision += 1

    def _dataset_for(self, node, fallback):
        key = node.params.get("dataset_key") if BLOCK_REGISTRY[node.block_id].is_root else None
        if not key:
            return fallback
        if key not in self.datasets:
            raise ValueError(f"固定起点数据源尚未导入: {key}；请先在导入中载入对应文件")
        return self.datasets[key]

    def add_root_block(self, block_id="ingest_synchronized", item=None, override_params=None):
        with self._transaction():
            if block_id not in BLOCK_REGISTRY or not BLOCK_REGISTRY[block_id].is_root:
                raise ValueError("起点必须使用导入积木")
            item = item or self.active_dataset
            if item is None:
                raise ValueError("请先上传或选择数据")
            self.register_datasets([item])
            params = dict(override_params or {})
            params["dataset_key"] = item.group_key if self.nodes else ""
            if self.active_dataset is None or not self.nodes:
                self.active_dataset = item
            node = self._create_node(block_id, None, params)
            self.execute_dirty()
            result = self.cached_results.get(node.node_id)
            if result and result.figures:
                node.checked_figures[result.figures[0].slot_id] = 1
            return node

    def add_endpoint(self, override_params=None):
        with self._transaction():
            parent = next((nid for nid in self.node_order if BLOCK_REGISTRY[self.nodes[nid].block_id].is_root), None)
            if parent is None:
                raise ValueError("请先添加导入起点")
            node = self._create_node("export_sink", parent, override_params)
            self.execute_dirty()
            return node

    def set_root_dataset(self, node_id, item):
        with self._transaction():
            node = self.nodes[node_id]
            if not BLOCK_REGISTRY[node.block_id].is_root or node.parent_id is not None:
                raise ValueError("只能为导入起点选择数据")
            self.register_datasets([item])
            # Legacy primary root remains batch-replayable. Extra roots stay pinned.
            if not node.params.get("dataset_key"):
                self.active_dataset = item
                for nid, source in self.nodes.items():
                    if BLOCK_REGISTRY[source.block_id].is_root and not source.params.get("dataset_key"):
                        self.dirty_nodes |= {nid} | self._descendants_of(nid)
                self.execute_dirty(soft_incompatible=True)
            else:
                node.params["dataset_key"] = item.group_key
                self.dirty_nodes |= {node_id} | self._descendants_of(node_id)
                self.execute_dirty(soft_incompatible=True)

    def _protected_root(self, node_id):
        return next((nid for nid in self.node_order if self.nodes[nid].parent_id is None), None) == node_id

    def reset_to_default_seed(self):
        with self._transaction():
            self._clear()
            root = self._create_node("ingest_synchronized", None)
            root.checked_figures = {"raw_haadf": 1}
            align = self._create_node("haadf_row_align", root.node_id)
            align.checked_figures = {"aligned_haadf_clean": 1, "haadf_shift_trace": 1}
            integral = self._create_node("eels_spatial_integrate", align.node_id)
            integral.checked_figures = {"integrated_eels_1d": 2}
            part = self._create_node("auto_partition", align.node_id)
            part.checked_figures = {"partition_haadf_overlay": 1, "partition_region_spectra": 2}
            compare = self._create_node("cross_branch_compare", part.node_id,
                                        {"ref_node_ids": [integral.node_id], "normalize": True, "stack_offset": 0.28})
            compare.checked_figures = {"cross_branch_overlay": 2}
            self.execute_dirty()

    def _create_node(self, block_id, parent_id, override_params=None, explicit_id=None):
        if block_id not in BLOCK_REGISTRY:
            raise KeyError(f"未找到积木定义: {block_id}")
        if BLOCK_REGISTRY[block_id].is_root and parent_id is not None:
            raise ValueError("导入积木只能作为独立起点，不能接在处理中间")
        params = BLOCK_REGISTRY[block_id].default_params()
        if block_id == "export_sink" and override_params and "formats" in override_params and "selection_mode" not in override_params:
            params["selection_mode"] = "legacy"  # explicit old delivery configurations remain readable
        if override_params:
            params.update(deepcopy(override_params))
            if block_id in linked_output.FIT_BLOCKS:
                for key in RETIRED_FIT_VIEW_PARAMS:
                    params.pop(key, None)
            if block_id in linked_output.FIT_BLOCKS and "window_mode" not in override_params:
                if "primary_windows" in override_params:
                    params["window_mode"] = "manual"
                elif block_id in ("pearson_background", "powerlaw_background") and any("win_" in k or k == "use_advisor_hint" for k in override_params):
                    params["window_mode"] = "legacy"
            if block_id == "zlp_energy_align" and "alignment_mode" not in override_params and not override_params.get("ref_node_id"):
                params["alignment_mode"] = "local"  # old authored search parameters remain authoritative
            if block_id == "cross_branch_compare" and "ref_node_id" in override_params and "ref_node_ids" not in override_params:
                params["ref_node_ids"] = [override_params["ref_node_id"]] if override_params["ref_node_id"] else []
                params.pop("ref_node_id", None)
        if block_id in ("haadf_row_align", "frame_stack"):
            params.pop("trim_empty", None)  # retired; auto-trim is part of producing the node's grid
        nid = explicit_id or f"n_{uuid.uuid4().hex[:6]}"
        if nid in self.nodes:
            raise ValueError(f"重复节点 ID: {nid}")
        node = GraphNode(nid, block_id, parent_id, params)
        self.nodes[nid] = node
        self.node_order.append(nid)
        self.dirty_nodes.add(nid)
        self.dirty_nodes.update(other for other in self.node_order if self.nodes[other].block_id == "export_sink")
        return node

    def _check_default_figure(self, node):
        result = self.cached_results.get(node.node_id)
        if not result:
            return
        if node.block_id in linked_output.FIT_BLOCKS:
            if linked_output.RESIDUAL in linked_output.slots(node.block_id, result.packet):
                node.checked_figures[linked_output.RESIDUAL] = 1
        elif result.figures:
            node.checked_figures[result.figures[0].slot_id] = 1

    def add_child_block(self, parent_id, block_id, override_params=None):
        with self._transaction():
            if parent_id not in self.nodes:
                raise KeyError(f"父节点不存在: {parent_id}")
            if self.nodes[parent_id].block_id == "export_sink":
                raise ValueError("终点是终结块，不能追加下游")
            if block_id == "spatial_crop":
                raise ValueError("空间裁剪块已停用；处理结果的全 NaN 行列自动裁剪")
            ok, reason = BLOCK_REGISTRY[block_id].check_compatibility(self.cached_packets.get(parent_id))
            if not ok:
                raise ValueError(f"积木拼接防呆拦截: {reason}")
            node = self._create_node(block_id, parent_id, override_params)
            self.execute_dirty()
            self._check_default_figure(node)
            return node

    def insert_on_edge(self, parent_id, child_id, block_id, override_params=None, edge_kind="parent"):
        """Insert on one explicit parent/reference edge; rollback all graph/cache changes on failure."""
        with self._transaction():
            if parent_id not in self.nodes or child_id not in self.nodes:
                raise ValueError("插入连线已失效，请刷新积木树")
            parent, child = self.nodes[parent_id], self.nodes[child_id]
            if child.block_id == "export_sink":
                raise ValueError("终点连线仅用于收集图件；请在源块后追加处理，而非在收集线中插入")
            if parent.block_id == "export_sink" or child.block_id == "partition_area":
                raise ValueError("区域输出端口不能在分区与 area 之间插入；请在 area 的下游连线插入")
            if block_id == "spatial_crop":
                raise ValueError("空间裁剪块已停用；处理结果的全 NaN 行列自动裁剪")
            if BLOCK_REGISTRY[block_id].is_root or block_id in ("partition_area", "export_sink"):
                raise ValueError("连线中只能插入处理积木，导入/区域端口/终点不能作为中间步骤")
            if edge_kind == "parent":
                valid = child.parent_id == parent_id
            elif edge_kind == "reference":
                valid = parent_id in child.params.get("ref_node_ids", []) or child.params.get("ref_node_id") == parent_id
            else:
                raise ValueError("未知连线类型")
            if not valid:
                raise ValueError("所选连线已改变，请重新选择")
            affected = {child_id} | self._descendants_of(child_id)
            ok, reason = BLOCK_REGISTRY[block_id].check_compatibility(self.cached_packets.get(parent_id))
            if not ok:
                raise ValueError(f"插入积木不兼容: {reason}")
            node = self._create_node(block_id, parent_id, override_params)
            if edge_kind == "parent":
                child.parent_id = node.node_id
            else:
                if parent_id in child.params.get("ref_node_ids", []):
                    child.params["ref_node_ids"] = [node.node_id if ref == parent_id else ref for ref in child.params["ref_node_ids"]]
                if child.params.get("ref_node_id") == parent_id:
                    child.params["ref_node_id"] = node.node_id
            self._topological_order()
            self.dirty_nodes |= affected
            self.execute_dirty()
            self._check_default_figure(node)
            return node

    def _extra_area(self, node):
        if node.block_id != "partition_area" or node.parent_id not in self.nodes:
            return False
        parent = self.nodes[node.parent_id]
        return parent.block_id == "auto_partition" and int(node.params["area_index"]) > int(parent.params["n_regions"])

    def _descendants_of(self, node_id):
        dependents = {}
        for nid, node in self.nodes.items():
            for dep in self._dependencies(node):
                dependents.setdefault(dep, []).append(nid)
        descendants, frontier = set(), [node_id]
        while frontier:
            for nid in dependents.get(frontier.pop(), []):
                if nid not in descendants:
                    descendants.add(nid)
                    frontier.append(nid)
        return descendants

    def delete_subtree(self, node_id):
        with self._transaction():
            self._delete_subtree(node_id)

    def _delete_subtree(self, node_id):
        if node_id not in self.nodes:
            return
        node = self.nodes[node_id]
        if node.block_id == "partition_area" and not self._extra_area(node):
            raise ValueError("当前有效 area 不可单独删除，请删除其分区父块或整个分支")
        # A global endpoint survives deletion of any producer. Its settings/figure refs stay authored.
        removed = {nid for nid in self._descendants_of(node_id) if self.nodes[nid].block_id != "export_sink"} | {node_id}
        if not any(nid not in removed and n.block_id != "export_sink" for nid, n in self.nodes.items()):
            removed.update(self.nodes)  # confirmed final-source deletion also removes orphan terminals
        self._haadf_preview_cache.clear()
        for nid in removed:
            self.nodes.pop(nid, None)
            self.cached_packets.pop(nid, None)
            self.cached_results.pop(nid, None)
            self._claim_checks.pop(nid, None)
            self.dirty_nodes.discard(nid)
        self.node_order = [nid for nid in self.node_order if nid not in removed]
        anchor = next((nid for nid in self.node_order if BLOCK_REGISTRY[self.nodes[nid].block_id].is_root), None)
        if anchor is not None:
            self.active_dataset = self._dataset_for(self.nodes[anchor], self.active_dataset)
        for terminal in self.nodes.values():
            if terminal.block_id == "export_sink" and terminal.parent_id not in self.nodes:
                terminal.parent_id = anchor
        self.dirty_nodes.update(nid for nid in self.node_order if self.nodes[nid].block_id == "export_sink")
        self.execute_dirty()

    def interactive_fit(self, node_id, params, job):
        """Stage a complete subtree off-lock. Readers always see a complete published graph."""
        with self._lock:
            if (set(params) != {'primary_windows', 'window_mode'} or params['window_mode'] != 'manual' or
                    not any(p.name == 'primary_windows' for p in BLOCK_REGISTRY[self.nodes[node_id].block_id].params)):
                raise ValueError('交互拟合仅接受当前块的手动主拟合窗')
            revision = self._graph_revision
            staged = self.snapshot()  # shallow science arrays, private graph and result maps
        info = staged.update_node_params(node_id, params)
        # Validate / build the UI response before publishing, also outside the live graph lock.
        fit_checkpoint()
        state = staged.serialize_state()
        with job.changed:
            job.checkpoint()
            with self._lock:
                if revision != self._graph_revision:
                    raise ValueError('计算期间工作流已改变，未应用过期结果；请重试')
                self.nodes, self.node_order = staged.nodes, staged.node_order
                self.cached_packets, self.cached_results = staged.cached_packets, staged.cached_results
                self.dirty_nodes, self._claim_checks = staged.dirty_nodes, staged._claim_checks
                self._graph_revision += 1
                state['recipe_filename'] = self.recipe_filename
        return {'update': info, 'state': state}

    def update_node_params(self, node_id, new_params):
        with self._transaction():
            node = self.nodes[node_id]
            if node.block_id == "cross_branch_compare" and "ref_node_id" in new_params:
                new_params = {**new_params, "ref_node_ids": [new_params["ref_node_id"]] if new_params["ref_node_id"] else []}
                new_params.pop("ref_node_id")
            if node.block_id in ("haadf_row_align", "frame_stack") and "trim_empty" in new_params:
                new_params = {k: v for k, v in new_params.items() if k != "trim_empty"}
            if node.block_id == 'auto_partition' and ('n_regions' in new_params or 'direction' in new_params):
                new_params = {'cuts': [], **new_params}
            if node.block_id == 'haadf_row_align' and 'ref_mode' in new_params and node.params.get('retired_edge_mode'):
                new_params = {**new_params, 'retired_edge_mode': False}
            if node.block_id in linked_output.FIT_BLOCKS:
                new_params = {k: v for k, v in new_params.items() if k not in RETIRED_FIT_VIEW_PARAMS}
            specs = {p.name: p for p in BLOCK_REGISTRY[node.block_id].params}
            heavy, changed = False, False
            for key, value in new_params.items():
                if key not in node.params or node.params[key] != value:
                    changed = True
                    node.params[key] = deepcopy(value)
                    heavy |= key not in specs or specs[key].tier == "heavy"
            self._topological_order()
            pkt = self.cached_packets.get(node_id)
            if not changed and node_id in self.cached_results and node_id not in self.dirty_nodes:
                return {"mode": "cached_noop", "recomputed_nodes": []}
            if not heavy and pkt is not None:
                if pkt.meta.get("unavailable"):
                    # View-only changes cannot repair scientific unavailability.
                    # Keep the paused result; never propagate a display toggle downstream.
                    return {"mode": "light_unavailable", "recomputed_nodes": []}
                display = self._display_packet(node, pkt, self.cached_packets)
                figures, metrics, status, reason = BLOCK_REGISTRY[node.block_id].render_fn(display, node.params, self._build_context(node=node))
                self.cached_results[node_id] = BlockResult(pkt, figures, metrics, status, reason)
                return {"mode": "light_fast", "recomputed_nodes": [node_id]}
            self.dirty_nodes |= {node_id} | self._descendants_of(node_id)
            return {"mode": "heavy_subtree", "recomputed_nodes": self.execute_dirty()}

    def geometry_editor(self, node_id):
        from .spectrum_preview import raster_view
        with self._lock:
            node = self.nodes[node_id]
            if node.block_id != 'auto_partition':
                raise ValueError('此节点没有分区编辑器')
            meta = self.cached_packets[node_id].meta
            image = meta['partition_guide']
            return {'cuts':meta['partition_cuts'], 'grid':meta['partition_grid'], 'haadf_guide':meta['partition_haadf_guide'],
                    'image':raster_view(image,cmap='magma')['data_url'],'shape':list(image.shape)}

    def figure_curve_preview(self, node_id, slot_id):
        with self._lock:
            fig = next((f for f in self.cached_results[node_id].figures if f.slot_id == slot_id), None)
            if not fig or not fig.curve_view:
                raise KeyError(slot_id)
        # Cached figures are replaced, not edited, on recompute. Only send the
        # plotted 1D series, never the parent field or rounded HTML-report trace.
        view = dict(fig.curve_view)
        styles = view.pop("styles")
        return to_jsonable({**view, "x": fig.data_arrays["display_x"],
                            "series": [{**style, "label": c["label"], "y": fig.data_arrays[c["display"]]}
                                       for c, style in zip(fig.data_description["curves"], styles)]})

    def spectrum_preview(self, node_id, indices=None, primary_windows=None):
        from .spectrum_preview import local_curve, select_indices, spectrum_preview, supports_preview
        with self._lock:
            node = self.nodes[node_id]
            definition = BLOCK_REGISTRY[node.block_id]
            if not supports_preview(definition):
                raise ValueError("此积木不支持局部谱预览")
            packet = self.cached_packets[node_id]
            output_view = node.block_id in OUTPUT_VIEWERS
            raw = self.cached_packets[node.parent_id] if node.parent_id and not output_view else packet
            selected = select_indices(packet, indices or {})
            raw_selected = pretrim_indices(packet, selected) if raw is not packet and not packet.meta.get('unavailable') else selected
            params = deepcopy(node.params)
            params.setdefault('haadf_cmap',params.get('cmap','magma'))
            base = spectrum_preview(packet, raw, selected, background=bool(node.parent_id) and not output_view, params=params,
                                    raw_indices=raw_selected, momentum_map=output_view or definition.block_id == 'ingest_synchronized',
                                    haadf_cache=self._haadf_preview_cache)
            pooled_pearson = definition.block_id == "pearson_background" and raw.data.ndim > 1
            scope_note = "；Pearson 使用上游均谱拟合形状，再按当前位置缩放（与正式计算一致）" if pooled_pearson else ""
            base["fit_scope"] = "local_qe_map" if "eq_map" in base else "pooled_shape_local_scale" if pooled_pearson else "local_trace"
            base["note"] += scope_note
            # Only a successfully computed current packet owns this pooled input.
            # A paused packet may merely inherit another upstream fit's metadata.
            pooled = packet.meta.get("pearson_raw_1d") if pooled_pearson and not packet.meta.get("unavailable") else None
            if primary_windows is None:
                return base
            if not node.parent_id or not any(p.name == "primary_windows" for p in definition.params):
                raise ValueError("此积木不支持临时拟合窗")
            if not isinstance(primary_windows, list):
                raise ValueError("临时拟合区间须为起点/终点列表")
            trace = raw.copy_with(data=local_curve(raw, raw.data, raw_selected), axes=["E"],
                                  haadf=None, masks={}, series={}, background=None,
                                  meta={key: raw.meta[key] for key in ("source_role",) if key in raw.meta})
            ctx = {"paired_item": self._dataset_for(node, self.active_dataset),
                   "node_packets": dict(self.cached_packets), "input_ids": self._dependencies(node)}
            # Reuse the already reviewed/prepared vacuum template, not a new
            # full-cube alignment/aggregation on every pointer event.
            if node.block_id == "zlp_vacuum":
                template = packet.meta.get("toolbox_zlp", {}).get("template", {})
                if "energy_mev" in template and "shape" in template:
                    e = np.asarray(template["energy_mev"])
                    ctx["vacuum_packet"] = DataPacket(sample_id=template.get("sample_id", "vacuum-preview"), axes=["E"],
                        data=np.asarray(template["shape"]), coords={"E": AxisCoord(float(e[1]-e[0]), float(e[0]), "meV")},
                        meta={"zlp_axis_rezeroed": True})
                    params.update(ref_node_id="", template_align=False)
        # Fit only the necessary 1D inputs outside the graph lock. Pooled Pearson
        # must use the same pooled shape/local scale as its formal full-packet fit.
        # No official params, caches, science arrays or descendants are changed.
        params.update(primary_windows=primary_windows or "", window_mode="manual")
        try:
            if pooled_pearson:
                from .blocks.spectral_blocks import _preview_pearson_bg
                output = _preview_pearson_bg(raw, trace, params, pooled=pooled)
            else:
                output = definition.compute_fn(trace, params, ctx)
            preview = spectrum_preview(output, trace, {}, params=params)
            for key in ("curves", "display", "extrapolated"):
                base[key] = preview[key]
            base["note"] = preview["note"] + scope_note + "；局部临时预拟合，尚未更新科学节点和下游"
            base["warnings"] = list(dict.fromkeys(base["warnings"] + preview["warnings"]))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            base["curves"] = {"原始谱": base["curves"]["原始谱"]}
            base["note"] = "局部临时预拟合失败（正式节点未变）：" + str(exc)
            base["warnings"].append(base["note"])
        base["preview_only"] = True
        return base

    def update_export_settings(self, settings):
        with self._lock:
            allowed = {"image_format": {"png", "svg"}, "data_format": DATA_FORMATS}
            if set(settings) - set(allowed) or any(value not in allowed[key] for key, value in settings.items()):
                raise ValueError("不支持的全局导出格式")
            self._graph_revision += 1
            self.export_settings.update(settings)
            for node in self.nodes.values():
                if node.block_id == "export_sink":
                    node.params["selection_mode"] = "per_figure"

    def toggle_figure_check(self, node_id, slot_id, checked, slide_page=1, target=None):
        with self._lock:
            node = self.nodes[node_id]
            if target not in (None, "ppt", "image", "data"):
                raise ValueError("导出类型必须为 ppt / image / data")
            if target in (None, "ppt"):
                if checked:
                    node.checked_figures[slot_id] = max(1, int(slide_page))
                else:
                    node.checked_figures.pop(slot_id, None)
            else:
                kinds = set(node.checked_exports.get(slot_id, []))
                kinds.add(target) if checked else kinds.discard(target)
                if kinds:
                    node.checked_exports[slot_id] = sorted(kinds)
                else:
                    node.checked_exports.pop(slot_id, None)
            self._graph_revision += 1
            # Explicit use of the new controls opts terminals into the global,
            # independent image/data/PPT contract; old API clients stay legacy.
            if target is not None:
                for terminal in self.nodes.values():
                    if terminal.block_id == "export_sink":
                        terminal.params["selection_mode"] = "per_figure"

    def _topological_order(self):
        visited, visiting, ordered = set(), set(), []

        def visit(nid):
            if nid in visiting:
                raise ValueError("积木输入形成循环引用")
            if nid not in self.nodes:
                raise ValueError(f"引用节点不存在: {nid}")
            if nid in visited:
                return
            visiting.add(nid)
            for dep in self._dependencies(self.nodes[nid]):
                if dep in self.nodes and self.nodes[dep].block_id == "export_sink":
                    raise ValueError("终点是终结块，不能用作其他积木输入")
                visit(dep)
            visiting.remove(nid)
            visited.add(nid)
            ordered.append(nid)

        for nid in self.node_order:
            visit(nid)
        return ordered

    def _build_context(self, dataset_override=None, node=None):
        return {"paired_item": dataset_override or self.active_dataset, "node_packets": self.cached_packets,
                "input_ids": self._dependencies(node) if node is not None else []}

    def _display_packet(self, node, packet, packets):
        """Show warnings at their origin; keep full history in the scientific packet."""
        inherited = Counter()
        for dep in self._dependencies(node):
            source = packets.get(dep)
            if source is not None:
                inherited |= Counter(source.warnings)
        local = []
        for warning in packet.warnings:
            if inherited[warning]:
                inherited[warning] -= 1
            else:
                local.append(warning)
        return packet if local == packet.warnings else packet.copy_with(warnings=local)

    def _evaluate(self, node, packets, dataset, soft_incompatible=False, *, export_slots=None):
        defn = BLOCK_REGISTRY[node.block_id]
        parent = packets.get(node.parent_id) if node.parent_id else None
        if node.block_id == "export_sink":
            parent = next((packets[nid] for nid in self._dependencies(node) if nid in packets and not packets[nid].meta.get("unavailable")), parent)
        unavailable = [dep for dep in self._dependencies(node) if packets.get(dep) is not None and packets[dep].meta.get("unavailable")]
        own_area = node.block_id == 'partition_area' and 'partition_area_masks' in parent.meta
        if unavailable and node.block_id != 'export_sink' and not own_area:
            reason = "上游节点暂停或待配置: " + ", ".join(unavailable)
            output = parent.copy_with(meta={**parent.meta, "unavailable": True}, warnings=parent.warnings + [reason])
            return BlockResult(output, [], {}, "needs_review", reason)
        ok, reason = defn.check_compatibility(parent)
        if not ok:
            if soft_incompatible and parent is not None:
                reason = f"数据源变化后此块不兼容，已暂停（未删除设置）: {reason}"
                output = parent.copy_with(meta={**parent.meta, "unavailable": True}, warnings=parent.warnings + [reason])
                return BlockResult(output, [], {}, "needs_review", reason)
            raise ValueError(f"{defn.title}: {reason}")
        ctx = {"paired_item": self._dataset_for(node, dataset), "node_packets": packets, "input_ids": self._dependencies(node)}
        if node.block_id == "ingest_zlp_reference":
            from .blocks.ingest_blocks import _compute_ingest
            ctx["source_packet"] = _compute_ingest(None, node.params, ctx)
        if node.block_id == "zlp_vacuum" and not node.params.get("ref_node_id") and node.params.get("vacuum_dataset_key"):
            from .blocks.ingest_blocks import _compute_ingest
            key = node.params["vacuum_dataset_key"]
            if key not in self.datasets:
                raise ValueError(f"真空数据源尚未导入: {key}")
            ctx["vacuum_packet"] = _compute_ingest(None, BLOCK_REGISTRY["ingest_synchronized"].default_params(),
                                                   {"paired_item": self.datasets[key]})
        # Only reviewed numerical paths opt in to tile-local promotion. For
        # wider-than-double floats the original finite domain is that of the cast.
        if parent is not None and not defn.is_root and node.block_id != 'export_sink':
            if not defn.native_input or any(a is not None and a.dtype.kind == 'f' and a.dtype.itemsize > 8
                                            for a in (parent.data, parent.haadf)):
                parent = _science_packet(parent)
        fit_checkpoint()
        try:
            output = defn.compute_fn(parent, node.params, ctx)
        except SpatialGridGap as exc:
            reason = str(exc)
            output = parent.copy_with(meta={**parent.meta, "unavailable": True}, warnings=parent.warnings + [reason])
            return BlockResult(output, [], {}, "needs_review", reason)
        fit_checkpoint()
        if defn.native_input:
            output = _science_packet(output)  # includes unchanged companions and paused/pass-through results
        if parent is not None and 'nan_line_indices' in output.meta and output.meta['nan_line_indices'] is parent.meta.get('nan_line_indices'):
            output = output.copy_with(meta={k: v for k, v in output.meta.items() if k != 'nan_line_indices'})
        # Align/stack finalize their own grids before returning from compute.
        # Ingest and display-only steps do not change scientific support.
        if (not output.meta.get('unavailable') and not defn.is_root and defn.category not in ('advisor', 'output')
                and node.block_id not in ('spatial_crop', 'energy_window_map', 'haadf_row_align', 'frame_stack')):
            output = trim_nan_lines(output, node.block_id, ctx)
        display = self._display_packet(node, output, packets)
        if output.meta.get('nan_line_all_missing'):
            return BlockResult(output, [], {}, "needs_review", "; ".join(display.warnings), value_stats=ctx.get('output_value_stats'))
        if export_slots is None or defn.is_temporary:
            figures, metrics, status, reason = defn.render_fn(display, node.params, ctx)
        else:
            from .plotting import export_figure_slots
            with export_figure_slots(export_slots):
                figures, metrics, status, reason = defn.render_fn(display, node.params, ctx)
        return BlockResult(output, figures, metrics, status, reason, value_stats=ctx.get('output_value_stats'))

    def _sync_partition_areas(self, nid, packet):
        for index in range(1, int(packet.meta.get("partition_count", 0)) + 1):
            if not any(n.parent_id == nid and n.block_id == "partition_area" and n.params.get("area_index") == index for n in self.nodes.values()):
                self._create_node("partition_area", nid, {"area_index": index}, explicit_id=f"{nid}_area_{index}")

    def execute_dirty(self, soft_incompatible=False):
        if self.active_dataset is None:
            return []
        recomputed = []
        while True:
            pending = [nid for nid in self._topological_order() if nid in self.dirty_nodes or nid not in self.cached_results]
            if not pending:
                return recomputed
            for nid in pending:
                fit_checkpoint()
                node = self.nodes[nid]
                result = self._evaluate(node, self.cached_packets, self.active_dataset, soft_incompatible=soft_incompatible)
                self._claim_checks.pop(nid, None)
                self.cached_packets[nid] = result.packet
                self.cached_results[nid] = result
                self.dirty_nodes.discard(nid)
                recomputed.append(nid)
                if node.block_id == "auto_partition":
                    count_before = len(self.nodes)
                    self._sync_partition_areas(nid, result.packet)
                    if len(self.nodes) != count_before:
                        break  # re-topologize before global endpoints consume newly-created ports

    def serialize_state(self):
        with self._lock:
            return self._serialize_state()

    def _serialize_state(self):
        nodes_ui, export_items, ref_candidates = [], [], []
        order = self._topological_order()
        for nid in order:
            result = self.cached_results.get(nid)
            if result and "E" in result.packet.axes and self.nodes[nid].block_id != "export_sink":
                ref_candidates.append({"value": nid, "label": f"{self._title(self.nodes[nid])} ({nid})"})
        for nid in order:
            node = self.nodes[nid]
            defn = BLOCK_REGISTRY[node.block_id]
            result = self.cached_results.get(nid)
            cat = defn.to_catalog_item()
            figures = []
            if result:
                for fig in result.figures:
                    obj = {"slot_id": fig.slot_id, "title": fig.title, "data_url": fig.png_data_url,
                           "checked": fig.slot_id in node.checked_figures, "slide_page": node.checked_figures.get(fig.slot_id, 1),
                           "data_export_available": bool(fig.data_arrays),
                           "image_checked": "image" in node.checked_exports.get(fig.slot_id, []),
                           "data_checked": "data" in node.checked_exports.get(fig.slot_id, [])}
                    if fig.curve_view:
                        obj['has_curve_view'] = True
                        obj['curve_layout'] = fig.curve_view['layout']
                        obj['curve_xlim'] = fig.curve_view['xlim']
                        obj['curve_xlabel'] = fig.curve_view['x_label']
                        if fig.curve_view['bands'] and any(p.name == 'primary_windows' for p in defn.params):
                            lo, hi = fig.curve_view['xlim']
                            obj['fit_bands'] = [[(a-lo)/(hi-lo), (b-lo)/(hi-lo)] for a,b,_ in fig.curve_view['bands']]
                    figures.append(obj)
                    if obj["checked"] or obj["image_checked"] or obj["data_checked"]:
                        export_items.append({**obj, "node_id": nid, "node_title": self._title(node)})
            linked = []
            if result:
                for slot,title in linked_output.slots(node.block_id,result.packet).items():
                    obj = dict(slot_id=slot, title=title, checked=slot in node.checked_figures,
                               slide_page=node.checked_figures.get(slot,1), data_export_available=True,
                               image_checked='image' in node.checked_exports.get(slot,()),
                               data_checked='data' in node.checked_exports.get(slot,()))
                    linked.append(obj)
                    if obj['checked'] or obj['image_checked'] or obj['data_checked']:
                        export_items.append({**obj,'node_id':nid,'node_title':self._title(node)})
            parent = self.cached_packets.get(node.parent_id)
            # Parameter values stay in recipe units; the UI converts only at its boundary.
            source = parent if parent is not None else result.packet if result else None
            energy_axis = None
            if source is not None and 'E' in source.axes and (coord := source.coords.get('E')):
                ends = (coord.indices[0], coord.indices[-1]) if coord.indices else (0, source.data.shape[source.axes.index('E')] - 1)
                _, unit = energy_display_scale(coord.offset + coord.scale * np.asarray(ends), coord.unit)
                energy_axis = dict(native=coord.unit, display=unit, channel_step=float(abs(coord.scale)))
            values = dict(node.params)
            blocked = (self._descendants_of(nid) | {nid, node.parent_id}
                       if any(p["kind"] in ("node_ref", "node_refs") for p in cat["params"]) else set())
            schema = []
            for spec in cat["params"]:
                spec = dict(spec)
                if defn.is_root and result:
                    if "E" not in result.packet.axes and spec["name"] in ("spectrum_scale", "override_dispersion"):
                        spec["kind"] = "hidden"
                    source_format = {"dm4_dataset": "source_format", "haadf_dm4_dataset": "haadf_source_format"}.get(spec["name"])
                    if source_format and (result.packet.meta.get(source_format) != "dm4" or
                                          spec["name"] == "haadf_dm4_dataset" and result.packet.modality == "HAADF"):
                        spec["kind"] = "hidden"
                if node.block_id == "frame_stack" and spec["name"] == "reference_frame" and parent is not None and "t" in parent.axes:
                    spec["max_val"] = parent.data.shape[parent.axes.index("t")] - 1
                if node.block_id in ("spatial_crop", "spatial_pooling") and parent is not None:
                    axis, _, control = spec["name"].partition("_")
                    if axis in ("x", "y", "z"):
                        if axis not in parent.axes:
                            spec["kind"] = "hidden"
                        else:
                            length = parent.data.shape[parent.axes.index(axis)]
                            spec["max_val"] = length - 1 if control == "start" else length
                            if axis == "z" and "x" not in parent.axes:
                                spec["label"] = spec["label"].replace("z", "x", 1)
                if node.block_id == 'auto_partition' and spec['name']=='direction' and not values.get('one_direction'):
                    spec['kind']='hidden'
                if node.block_id == "spectrum_stitch":
                    manual = values.get("stitch_mode") == "manual"
                    if (manual and spec['name'] in ('search_ev', 'shift_trials', 'min_pairs')) or (not manual and spec['name'] in ('gain', 'shift_ev', 'join_pct')):
                        spec['kind'] = 'hidden'
                if spec["kind"] in ("node_ref", "node_refs"):
                    spec["options"] = [c for c in ref_candidates if c["value"] not in blocked and
                        (node.block_id != "spectrum_stitch" or self.cached_packets[c['value']].meta.get('source_role') != 'alignment_reference') and
                        (node.block_id != "zlp_energy_align" or
                         (self.cached_packets[c["value"]].meta.get("source_role") == "alignment_reference" and
                          not self.cached_packets[c["value"]].meta.get("zlp_axis_rezeroed"))) and
                        (node.block_id != "zlp_vacuum" or self.cached_packets[c["value"]].meta.get("source_role") != "alignment_reference")]
                    if spec["kind"] == "node_ref":
                        spec["options"].insert(0, {"value": "", "label": "不引用"})
                elif spec["name"] == "window_mode" and values.get("window_mode") == "legacy":
                    spec["options"] = spec["options"] + [{"value": "legacy", "label": "旧配方百分比窗口（保留）"}]
                elif spec["kind"] == "dataset":
                    spec["options"] = [{"value": "", "label": "选择当前会话的真空文件"}] + [
                        {"value": key, "label": item.eels_path.name} for key, item in self.datasets.items()]
                elif spec["kind"] == "axes" and parent is not None:
                    from .blocks.integrate_blocks import selected_axes
                    spec["options"] = [{"value": ax, "label": "x" if ax == "z" and "x" not in parent.axes else ax} for ax in parent.axes]
                    values[spec["name"]] = selected_axes(parent, node.params)
                elif spec["kind"] == "figure_refs":
                    spec["options"] = [{"value": f"{other}::{fig.slot_id}", "label": f"{self._title(self.nodes[other])} · {fig.title}"}
                                       for other, res in self.cached_results.items() for fig in res.figures]
                    spec['options'] += [dict(value=f'{other}::{slot}', label=f'{self._title(self.nodes[other])} · {title}')
                                        for other,res in self.cached_results.items()
                                        for slot,title in linked_output.slots(self.nodes[other].block_id,res.packet).items()]
                    available = {option["value"] for option in spec["options"]}
                    spec["options"] += [{"value": key, "label": f"失效图件: {key}"} for key in node.params.get("figure_keys", []) if key not in available]
                elif spec["name"] == "align_dim" and parent is not None:
                    from .blocks.geometry_blocks import haadf_align_axis, haadf_spatial_axes
                    spec["options"] = [{"value": ax, "label": "x" if ax == "z" and "x" not in parent.axes else ax}
                                       for ax in haadf_spatial_axes(parent)]
                    values["align_dim"] = parent.axes[haadf_align_axis(parent, node.params["align_dim"])]
                schema.append(spec)
            nodes_ui.append({
                "node_id": nid, "parent_id": node.parent_id, "block_id": node.block_id,
                "title": self._title(node), "summary": defn.summary, "input_ids": self._dependencies(node),
                "category": defn.category, "category_label": cat["category_label"], "color": cat["color"], "tint": cat["tint"],
                "category_group": cat["category_group"], "category_section": cat["category_section"],
                "is_endpoint": node.block_id == "export_sink",
                "is_root": defn.is_root, "is_temporary": defn.is_temporary,
                "dataset": self._dataset_for(node, self.active_dataset).to_summary()
                           if defn.is_root and self.active_dataset else None,
                "params_schema": schema, "params_values": to_jsonable(values), "energy_axis": energy_axis,
                "spectrum_preview": bool(result and "E" in result.packet.axes and
                                         supports_preview(defn) and (node.block_id not in OUTPUT_VIEWERS or not result.packet.meta.get('unavailable'))),
                'linked_figures': linked,
                'geometry_editor': bool(result and node.block_id=='auto_partition' and values['method']=='manual' and 'partition_guide' in result.packet.meta),
                "stitch_editor": result.packet.meta.get("stitch_editor") if result and result.figures and node.block_id == "spectrum_stitch" else None,
                "window_editor": to_jsonable(result.packet.meta.get("window_editor"))
                                 if result and any(p.name == "primary_windows" for p in defn.params) else None,
                "axes": result.packet.axes if result else [], "shape": list(result.packet.data.shape) if result else [],
                "status": result.status if result else "pending", "status_reason": result.status_reason if result else "",
                "unavailable": bool(result and result.packet.meta.get("unavailable")),
                "can_delete": node.block_id != "partition_area" or self._extra_area(node),
                "delete_count": sum(self.nodes[other].block_id != "export_sink" for other in self._descendants_of(nid)) + 1 if self._extra_area(node) else 0,
                "metrics": to_jsonable(result.metrics) if result else {}, "figures": figures,
                "claim_check": self._claim_check(nid, result.packet) if result else {},
            })
        return {"recipe_filename":self.recipe_filename, "active_dataset": self.active_dataset.to_summary() if self.active_dataset else None,
                "nodes": nodes_ui, "export_settings": dict(self.export_settings),
                "export_cart": sorted(export_items, key=lambda x: (x["slide_page"], x["node_id"]))}

    def claim_check(self, nid):
        with self._lock:
            packet = self.cached_packets.get(nid)
            return self._claim_check(nid, packet) if packet is not None else {}

    def _claim_check(self, nid, packet):
        # Same immutable packet on light/view-only changes: do not rescan a 4D cube.
        cached = self._claim_checks.get(nid)
        if cached is None or cached[0] is not packet:
            result = self.cached_results.get(nid)
            stats = result.value_stats if result and result.packet is packet else None
            cached = (packet, packet.claim_check_summary(stats=stats) if stats is not None else packet.claim_check_summary())
            self._claim_checks[nid] = cached
        return deepcopy(cached[1])  # callers cannot mutate the cached summary

    def export_recipe_dict(self, name="未命名自动线", description=""):
        with self._lock:
            return {"schema": "eels-scratch-workflow-v1", "name": name, "description": description,
                    "export_settings": dict(self.export_settings), "nodes": [self.nodes[nid].to_dict() for nid in self._topological_order()]}

    def save_recipe(self, name, description='', overwrite=None):
        with self._lock:
            if overwrite:
                if overwrite != self.recipe_filename:
                    raise ValueError('仅允许明确覆盖当前载入的自动线')
                target = recipe_files.checked(self.recipes_dir, overwrite)
                original = json.loads(target.read_text(encoding='utf-8'))
                name,description = original.get('name',name),original.get('description',description)
            else:
                target = self.recipes_dir / recipe_files.filename(name)
            recipe_files.write_json(target,self.export_recipe_dict(name,description),replace=bool(overwrite))
            self.recipe_filename = target.name
            return target

    def manage_recipe(self, filename, new_name=None):
        with self._lock:
            old = recipe_files.checked(self.recipes_dir,filename)
            if new_name is None:
                old.unlink()
                target = None
            else:
                target = self.recipes_dir / recipe_files.filename(new_name)
                data = json.loads(old.read_text(encoding='utf-8'))
                recipe_files.write_json(target,{**data,'name':new_name},replace=target==old)
                if target != old: old.unlink()
            if self.recipe_filename == filename:
                self.recipe_filename = target.name if target else None
            return self.recipe_filename

    def load_recipe_file(self, filename):
        with self._lock:
            path = recipe_files.checked(self.recipes_dir,filename)
            self.load_recipe_dict(json.loads(path.read_text(encoding='utf-8')))
            self.recipe_filename = filename

    def list_recipes(self):
        out = []
        for path in sorted(self.recipes_dir.glob("*.workflow.json")):
            try:
                if path.is_symlink(): continue
                data = json.loads(path.read_text(encoding="utf-8"))
                out.append({"filename": path.name, "name": data.get("name", path.stem), "description": data.get("description", ""),
                            "node_count": len(data.get("nodes", []))})
            except (ValueError, OSError):
                continue
        return out

    def load_recipe_dict(self, recipe):
        with self._transaction():
            raw_nodes = recipe.get("nodes", [])
            if not raw_nodes:
                raise ValueError("自动线配置中没有节点")
            self._clear()
            self.export_settings = {"image_format": "png", "data_format": "npy"}
            self.update_export_settings(recipe.get("export_settings", {}))
            for raw in raw_nodes:
                params = dict(raw.get('params',{}))
                if raw['block_id']=='haadf_row_align':
                    if params.get('ref_mode') in ('boundary','manual'):
                        params['ref_mode'] = 'median_profile'
                        params['retired_edge_mode'] = True
                    params.pop('edge_points',None)
                    params.pop('edge_index',None)
                if raw['block_id']=='auto_partition':
                    params.setdefault('connected',False)
                    params.setdefault('method','haadf_quantile')
                node = self._create_node(raw['block_id'],raw.get('parent_id'),params,raw['node_id'])
                node.checked_figures = {str(k): int(v) for k, v in raw.get("checked_figures", {}).items()}
                for slot, kinds in raw.get("checked_exports", {}).items():
                    if not isinstance(kinds, list) or set(kinds) - {"image", "data"}:
                        raise ValueError("无效的图件导出勾选")
                    node.checked_exports[str(slot)] = sorted(set(kinds))
            # Keep old HAADF selections, but replace the removed triptych with its two outputs.
            for node in self.nodes.values():
                if node.block_id == "haadf_row_align" and "haadf_align_comparison" in node.checked_figures:
                    page = node.checked_figures.pop("haadf_align_comparison")
                    node.checked_figures.setdefault("aligned_haadf_clean", page)
                    node.checked_figures.setdefault("haadf_shift_trace", page)
                if node.block_id == "ingest_synchronized" and "raw_mean_eels" in node.checked_figures:
                    page = node.checked_figures.pop("raw_mean_eels")
                    node.checked_figures.setdefault("raw_local_eels", page)
                if node.block_id == "export_sink":
                    keys = []
                    for key in node.params.get("figure_keys", []):
                        source, _, slot = key.partition("::")
                        if source in self.nodes and self.nodes[source].block_id == "haadf_row_align" and slot == "haadf_align_comparison":
                            keys += [f"{source}::aligned_haadf_clean", f"{source}::haadf_shift_trace"]
                        elif source in self.nodes and self.nodes[source].block_id == "ingest_synchronized" and slot == "raw_mean_eels":
                            keys.append(f"{source}::raw_local_eels")
                        else:
                            keys.append(key)
                    node.params["figure_keys"] = list(dict.fromkeys(keys))
            self._topological_order()
            if any(n.parent_id and self.nodes[n.parent_id].block_id == "export_sink" for n in self.nodes.values()):
                raise ValueError("终点必须是终结块")
            self.execute_dirty()

    def run_recipe_on_dataset(self, item: PairedAcquisitionItem, figure_keys: set[str] | None = None,
                              *, retain_results=True, figure_formats=None):
        packets, results, warnings, slides = {}, {}, [], {}
        slots_by_node = {}
        for key, formats in (figure_formats or {}).items():
            nid, _, slot = key.partition("::")
            slots_by_node.setdefault(nid, {})[slot] = formats
        if figure_formats is not None:
            figure_keys = figure_formats.keys()
        order = self._topological_order()
        for nid in order:
            node = self.nodes[nid]
            slots = slots_by_node.get(nid, {}) if figure_formats is not None else None
            result = self._evaluate(node, packets, item, export_slots=slots)
            packets[nid] = result.packet
            if retain_results:
                results[nid] = result
            if result.status == "needs_review" and result.status_reason:
                warnings.append(f"[{self._title(node)}] {result.status_reason}")
            export_figures = list(result.figures)
            for slot in linked_output.slots(node.block_id,result.packet):
                selected = slot in node.checked_figures if figure_keys is None else f'{nid}::{slot}' in figure_keys
                if selected:
                    export_figures.append(linked_output.make_export(node.block_id,result.packet,node.params,slot,
                        (slots or {}).get(slot,{'png','svg','pptx','html'}), raw=packets.get(node.parent_id)))
            for fig in export_figures:
                selected = fig.slot_id in node.checked_figures if figure_keys is None else f"{nid}::{fig.slot_id}" in figure_keys
                if selected:
                    page = node.checked_figures.get(fig.slot_id, 1)
                    entry = {"node_id": nid, "block_title": self._title(node), "figure": fig,
                             "metrics": result.metrics, "status": result.status}
                    if DATA_FORMATS.intersection((slots or {}).get(fig.slot_id, ())):
                        entry["data_context"] = figure_context(self, nid, result, dataset=item)
                    slides.setdefault(page, []).append(entry)
        root = packets[order[0]]
        return {"dataset": item, "sample_id": root.sample_id, "modality": root.modality, "slides_map": dict(sorted(slides.items())),
                "warnings": warnings, "results": results,
                "root_datasets": {nid: self._dataset_for(self.nodes[nid], item).to_summary() for nid in order
                                  if BLOCK_REGISTRY[self.nodes[nid].block_id].is_root}}
