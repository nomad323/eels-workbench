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
from types import SimpleNamespace
import numpy as np
from threading import RLock

from .background_scope import MODE, OUTSIDE, RANGES, SEGMENTED, q_size, scoped_input, scoped_ranges, selected_q
from .block_spec import BLOCK_REGISTRY, BlockResult
from .forward import ForwardExecution
from .fit_jobs import fit_checkpoint
from .kernels.large_arrays import float64_input
from .kernels.nan_lines import SpatialGridGap, pretrim_indices, trim_nan_lines
from .kernels.npy_io import AxisCoord, PairedAcquisitionItem, to_jsonable
from .packet import DataPacket
from .plotting import energy_display_scale
from .spectrum_preview import preview_mode
from .image_lines import LINE_BLOCKS, PARTITION_BLOCKS, PARTITION, fit_residual_guide, selected_axis, source_guides, zlp_search_guide
from . import recipe_files, linked_output
from .figure_data_export import DATA_FORMATS, figure_context


def _science_packet(packet, *, preserve_float32_output=False):
    """Use double unless a reviewed block opts in to a compact float32 result."""
    data = packet.data if preserve_float32_output and packet.data.dtype.type is np.float32 else float64_input(packet.data)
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

    checkpoint: bool = False  # authored flag; pin/edges/slots are session-only
    pinned: bool = False
    released: bool = False
    consumed: set = field(default_factory=set)
    slot_info: list = field(default_factory=list)
    view_grid: Any = None  # axes/shape/calibration only, never passed to operators
    upload_after: int = 0

    # Session-only provenance for the last published result (never part of a recipe).
    published_params: dict | None = None
    published_parent: str | None = None
    has_executed: bool = False  # Survives cache invalidation, not loading a different recipe.
    execution_error: str = ""
    select_first_output: bool = False
    fit_edited: bool = False  # session-only: merely opening a new fit does not start a whole-data fit

    def to_dict(self):
        return {"node_id": self.node_id, "block_id": self.block_id, "parent_id": self.parent_id,
                "params": to_jsonable(self.params), "checked_figures": dict(self.checked_figures),
                "checked_exports": deepcopy(self.checked_exports), **({"checkpoint": True} if self.checkpoint else {})}


RETIRED_FIT_VIEW_PARAMS = {'preview_position', 'show_fit', 'residual_norm'}


class WorkbenchEngine(ForwardExecution):
    def __init__(self, workspace_dir: str | Path, *, manual_execution=False):
        # Scripted/offline callers retain synchronous evaluation; the UI stages edits.
        self.manual_execution = manual_execution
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
        self.export_node = None
        self.progress = None
        self.source_barriers = {}  # session upload receipts remain required across recipe reloads

    @contextmanager
    def _transaction(self):
        with self._lock:
            # Cache arrays are immutable-by-convention; do not copy experimental cubes.
            snapshot = (deepcopy(self.nodes), list(self.node_order), dict(self.cached_packets),
                        dict(self.cached_results), set(self.dirty_nodes), self.active_dataset, dict(self._claim_checks), dict(self.datasets), dict(self.export_settings), self.recipe_filename, self.export_node, dict(self.source_barriers))
            try:
                yield
                if self.manual_execution:
                    self._release_consumed()
                self._graph_revision += 1
            except Exception:
                (self.nodes, self.node_order, self.cached_packets, self.cached_results,
                 self.dirty_nodes, self.active_dataset, self._claim_checks, self.datasets, self.export_settings, self.recipe_filename, self.export_node, self.source_barriers) = snapshot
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
            frozen.source_barriers = dict(self.source_barriers)
            frozen.export_settings = dict(self.export_settings)
            frozen._lock = RLock()
            return frozen

    def _dependencies(self, node):
        return self._graph_dependencies(node, self.nodes, self.node_order)

    @classmethod
    def _graph_dependencies(cls, node, nodes, order):
        if node.block_id == "export_sink":
            producers = [nid for nid in order if nodes[nid].block_id != "export_sink"]
            upstream = {dep for nid in producers for dep in cls._graph_dependencies(nodes[nid], nodes, order)}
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
        self.export_node = None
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
            self.source_barriers.clear()

    def set_dataset(self, item: PairedAcquisitionItem):
        with self._transaction():
            self._require_editable(self.nodes)
            if self.source_barriers and (item.eels_path in self.source_barriers or any(n.upload_after for n in self.nodes.values())):
                raise ValueError("请重新上传并应用导入")
            self.active_dataset = item
            self.register_datasets([item])
            self.cached_packets.clear()
            self.cached_results.clear()
            self._claim_checks.clear()
            self.dirty_nodes = set(self.nodes)
            if not self.nodes:
                self.reset_to_default_seed()
            elif not self.manual_execution:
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
        if BLOCK_REGISTRY[node.block_id].is_root and node.params.get('awaiting_source'):
            raise ValueError('请先为此独立起点应用导入数据')
        key = node.params.get("dataset_key") if BLOCK_REGISTRY[node.block_id].is_root else None
        if not key:
            return fallback
        if key not in self.datasets:
            raise ValueError(f"固定起点数据源尚未导入: {key}；请先在导入中载入对应文件")
        return self.datasets[key]

    def add_root_block(self, block_id="ingest_synchronized", item=None, override_params=None, *, apply_import=False, uploaded_at=0):
        with self._transaction():
            if block_id not in BLOCK_REGISTRY or not BLOCK_REGISTRY[block_id].is_root:
                raise ValueError("起点必须使用导入积木")
            item = item or self.active_dataset
            if item is None and (not self.manual_execution or apply_import):
                raise ValueError("请先上传或选择数据")
            if item is not None:
                self.register_datasets([item])
            params = dict(override_params or {})
            params["dataset_key"] = item.group_key if self.nodes and item is not None else ""
            if self.nodes and item is None:
                params['awaiting_source'] = True  # Never substitute another root's data during Play.
            if self.active_dataset is None or not self.nodes:
                self.active_dataset = item
            node = self._create_node(block_id, None, params)
            if self.manual_execution:
                node.select_first_output = True
                if apply_import:
                    if item.eels_path in self.source_barriers and uploaded_at <= self.source_barriers[item.eels_path]:
                        raise ValueError('此来源已封存，请重新上传并应用导入')
                    self.source_barriers.pop(item.eels_path, None)
                    self._publish_node(node)
            else:
                self.execute_dirty()
                self._check_default_figure(node)
            return node

    def add_endpoint(self, override_params=None):
        with self._transaction():
            parent = next((nid for nid in self.node_order if BLOCK_REGISTRY[self.nodes[nid].block_id].is_root), None)
            if parent is None:
                raise ValueError("请先添加导入起点")
            node = self._create_node("export_sink", parent, override_params)
            if not self.manual_execution:
                self.execute_dirty()
            return node

    def set_root_dataset(self, node_id, item, *, uploaded_at=0):
        with self._transaction():
            node = self.nodes[node_id]
            if not BLOCK_REGISTRY[node.block_id].is_root or node.parent_id is not None:
                raise ValueError("只能为导入起点选择数据")
            affected_roots = [node] if node.params.get('dataset_key') or node.params.get('awaiting_source') else [
                n for n in self.nodes.values() if not n.parent_id and not n.params.get('dataset_key') and not n.params.get('awaiting_source')]
            self._require_editable(n.node_id for n in affected_roots)
            barrier = max(self.source_barriers.get(item.eels_path, 0), *(n.upload_after for n in affected_roots))
            if barrier and uploaded_at <= barrier:
                raise ValueError('此起点已释放，请重新上传数据文件后再应用导入')
            self.source_barriers.pop(item.eels_path, None)
            for source in affected_roots:
                source.upload_after = 0
            self.register_datasets([item])
            # Legacy primary root remains batch-replayable. Extra roots stay pinned.
            if not node.params.pop('awaiting_source', False) and not node.params.get("dataset_key"):
                self.active_dataset = item
                for nid, source in self.nodes.items():
                    if BLOCK_REGISTRY[source.block_id].is_root and not source.params.get("dataset_key"):
                        self.dirty_nodes |= {nid} | self._descendants_of(nid)
            else:
                node.params["dataset_key"] = item.group_key
                self.dirty_nodes |= {node_id} | self._descendants_of(node_id)
            if self.manual_execution:
                if self.active_dataset is None:
                    self.active_dataset = item
                # Applying a source is explicit. Never display an old sample as the new one.
                affected = [node_id] if node.params.get('dataset_key') else [nid for nid, n in self.nodes.items()
                    if BLOCK_REGISTRY[n.block_id].is_root and not n.params.get('dataset_key')]
                for source in affected:
                    for nid in {source} | self._descendants_of(source):
                        self._discard_result(nid)
                self._publish_node(node)
                node.pinned = node.checkpoint and not self.cached_packets[node_id].meta.get('unavailable')
            else:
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
            # The existing core-loss demo preset intentionally integrates without a ZLP.
            integral = self._create_node("eels_spatial_integrate", align.node_id, {"register_members": False})
            integral.checked_figures = {"integrated_eels_1d": 2}
            part = self._create_node("auto_partition", align.node_id)
            part.checked_figures = {"partition_haadf_overlay": 1, "partition_region_spectra": 2}
            compare = self._create_node("cross_branch_compare", part.node_id,
                                        {"ref_node_ids": [integral.node_id], "normalize": True, "stack_offset": 0.28})
            compare.checked_figures = {"cross_branch_overlay": 2}
            if not self.manual_execution:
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
            if block_id == "cross_branch_compare" and "ref_node_id" in override_params and "ref_node_ids" not in override_params:
                params["ref_node_ids"] = [override_params["ref_node_id"]] if override_params["ref_node_id"] else []
                params.pop("ref_node_id", None)
        if block_id in ("haadf_row_align", "frame_stack"):
            params.pop("trim_empty", None)  # retired; auto-trim is part of producing the node's grid
        if block_id == "zlp_energy_align":
            params.pop("rezero_axis", None)
            if params.get("alignment_mode") == "auto":
                params["alignment_mode"] = "local"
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
        elif node.block_id in LINE_BLOCKS | {'eels_spatial_integrate'} and linked_output.EELS in linked_output.slots(node.block_id, result.packet):
            node.checked_figures[linked_output.EELS] = 1
        elif result.figures:
            node.checked_figures[result.figures[0].slot_id] = 1
        elif linked_output.EELS in linked_output.slots(node.block_id, result.packet):
            node.checked_figures[linked_output.EELS] = 1

    def add_child_block(self, parent_id, block_id, override_params=None):
        with self._transaction():
            if parent_id not in self.nodes:
                raise KeyError(f"父节点不存在: {parent_id}")
            if self.nodes[parent_id].block_id == "export_sink":
                raise ValueError("终点是终结块，不能追加下游")
            if block_id == "spatial_crop":
                raise ValueError("空间裁剪块已停用；处理结果的全 NaN 行列自动裁剪")
            if block_id == 'partition_area':
                raise ValueError('area 输出端口由分区管理')
            if not self.manual_execution:
                ok, reason = BLOCK_REGISTRY[block_id].check_compatibility(self.cached_packets.get(parent_id))
                if not ok:
                    raise ValueError(f"积木拼接防呆拦截: {reason}")
            node = self._create_node(block_id, parent_id, override_params)
            self._topological_order()
            if self.manual_execution:
                node.select_first_output = True
                return node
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
            self._require_editable([child_id])
            affected = {child_id} | self._descendants_of(child_id)
            if not self.manual_execution:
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
            if self.manual_execution:
                for nid in affected:
                    self.nodes[nid].execution_error = ''  # The failed input path has changed.
                node.select_first_output = True
                return node
            self.execute_dirty()
            self._check_default_figure(node)
            return node

    def _extra_area(self, node):
        if node.block_id != "partition_area" or node.parent_id not in self.nodes:
            return False
        parent = self.nodes[node.parent_id]
        return parent.block_id in PARTITION_BLOCKS and int(node.params["area_index"]) > int(parent.params["n_regions"])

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

    def _can_replace(self, nid):
        node = self.nodes[nid]
        return (node.parent_id in self.nodes and not BLOCK_REGISTRY[node.block_id].is_root
                and node.block_id not in PARTITION_BLOCKS | {"partition_area", "export_sink"})

    def replace_block(self, node_id, block_id):
        """Keep the authored position and outgoing references, never reuse another operator's results."""
        with self._transaction():
            if node_id not in self.nodes:
                raise ValueError("所选块已不存在，请重新选择")
            self._require_editable([node_id])
            if not self._can_replace(node_id):
                raise ValueError("起点、分区及区域端口、终点不能直接替换")
            if block_id not in BLOCK_REGISTRY:
                raise ValueError(f"未找到积木定义: {block_id}")
            defn = BLOCK_REGISTRY[block_id]
            if defn.is_root or block_id in ("spatial_crop", "partition_area", "export_sink"):
                raise ValueError("只能替换为可新增的处理积木")
            old = self.nodes[node_id]
            if old.block_id == block_id:
                raise ValueError("请选择另一种积木")
            if not self.manual_execution:
                ok, reason = defn.check_compatibility(self.cached_packets.get(old.parent_id))
                if not ok:
                    raise ValueError(f"替换积木不兼容: {reason}")
            affected = {node_id} | self._descendants_of(node_id)
            node = GraphNode(node_id, block_id, old.parent_id, defn.default_params(), select_first_output=True)
            self.nodes[node_id] = node
            self._topological_order()
            for nid in affected:
                self._discard_result(nid)
            self._haadf_preview_cache.clear()
            if not self.manual_execution:
                self.execute_dirty()
            return node

    def _can_bypass(self, nid):
        node = self.nodes[nid]
        # Do not guess which input replaces a multi-input operation or an area port.
        return (self.manual_execution and node.parent_id is not None and node.block_id not in PARTITION_BLOCKS | {'partition_area', 'export_sink'}
                and self._dependencies(node) == [node.parent_id]
                and any(n.parent_id == nid and n.block_id != 'export_sink' for n in self.nodes.values())
                and not any(n.params.get('ref_node_id') == nid or nid in n.params.get('ref_node_ids', []) for n in self.nodes.values()))

    def delete_subtree(self, node_id, *, keep_children=False):
        with self._transaction():
            self._require_editable([node_id])
            if keep_children:
                if not self._can_bypass(node_id):
                    raise ValueError('此块无法安全直连上下游，请检查分区端口和引用输入')
                for nid in self._descendants_of(node_id):
                    self._discard_result(nid)
                for n in self.nodes.values():
                    if n.parent_id == node_id:
                        n.parent_id = self.nodes[node_id].parent_id
                self._topological_order()
            self._delete_subtree(node_id)

    def _delete_subtree(self, node_id):
        if node_id not in self.nodes:
            return
        node = self.nodes[node_id]
        if node.block_id == "partition_area":
            self._require_editable([node.parent_id])
            parent = self.nodes[node.parent_id]
            if not self._extra_area(node):
                parent.params["omitted_areas"] = sorted(set(parent.params.get("omitted_areas", [])) | {node.params["area_index"]})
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
            key = self.nodes[anchor].params.get('dataset_key')
            if not self.manual_execution or (BLOCK_REGISTRY[node.block_id].is_root and key in self.datasets):
                self.active_dataset = self._dataset_for(self.nodes[anchor], self.active_dataset)
        for terminal in self.nodes.values():
            if terminal.block_id == "export_sink" and terminal.parent_id not in self.nodes:
                terminal.parent_id = anchor
        self.dirty_nodes.update(nid for nid in self.node_order if self.nodes[nid].block_id == "export_sink")
        if not self.manual_execution:
            self.execute_dirty()

    def live_execute(self, node_id, job):
        """Recompute only a background fit on its already-published inputs, off-lock."""
        with self._lock:
            node = self.nodes[node_id]
            if not self.manual_execution or node.block_id not in linked_output.FIT_BLOCKS:
                raise ValueError('只有背底拟合块支持实时计算，其他块请点 ▶ 执行')
            reason = self._live_fit_blocker(node, self._sealed())
            if reason:
                raise ValueError(reason)
            revision = self._graph_revision
            staged = self.snapshot()
        if node_id not in staged.dirty_nodes and node_id in staged.cached_results:
            info = {'recomputed_nodes': [], 'skipped': {}}
        else:
            info = staged._forward_run(node_id, fit_only=True)
        return self._publish_interactive(staged, revision, info, job)

    def _publish_interactive(self, staged, revision, info, job):
        job.checkpoint()
        state = staged.serialize_state()
        # Don't wait on a paused job with the live graph lock held.
        with job.changed:
            job.checkpoint()
            with self._lock:
                if revision != self._graph_revision:
                    return {'superseded': True}
                self.nodes, self.node_order = staged.nodes, staged.node_order
                self.cached_packets, self.cached_results = staged.cached_packets, staged.cached_results
                self.dirty_nodes, self._claim_checks = staged.dirty_nodes, staged._claim_checks
                self.export_node, self.source_barriers = staged.export_node, staged.source_barriers
                self._graph_revision += 1
                state['recipe_filename'] = self.recipe_filename
        return {'update': info, 'state': state}

    def interactive_fit(self, node_id, params, job):
        """Stage a complete subtree off-lock. Readers always see a complete published graph."""
        with self._lock:
            if self.manual_execution:
                raise ValueError('请先更新拟合参数，再调度当前块的自动计算')
            if (set(params) != {'primary_windows', 'window_mode'} or params['window_mode'] != 'manual' or
                    not any(p.name == 'primary_windows' for p in BLOCK_REGISTRY[self.nodes[node_id].block_id].params)):
                raise ValueError('交互拟合仅接受当前块的手动主拟合窗')
            revision = self._graph_revision
            staged = self.snapshot()  # shallow science arrays, private graph and result maps
        info = staged.update_node_params(node_id, params)
        result = self._publish_interactive(staged, revision, info, job)
        if result.get('superseded'):
            raise ValueError('计算期间工作流已改变，未应用过期结果；请重试')
        return result

    def update_node_params(self, node_id, new_params):
        with self._transaction():
            node = self.nodes[node_id]
            self._require_editable([node_id])
            if node.block_id == "cross_branch_compare" and "ref_node_id" in new_params:
                new_params = {**new_params, "ref_node_ids": [new_params["ref_node_id"]] if new_params["ref_node_id"] else []}
                new_params.pop("ref_node_id")
            if node.block_id in ("haadf_row_align", "frame_stack") and "trim_empty" in new_params:
                new_params = {k: v for k, v in new_params.items() if k != "trim_empty"}
            if node.block_id == "zlp_energy_align":
                new_params = {k: v for k, v in new_params.items() if k != "rezero_axis"}
                if new_params.get("alignment_mode") == "auto":
                    new_params["alignment_mode"] = "local"
            if node.block_id in PARTITION_BLOCKS and {'n_regions', 'direction', 'line_axis'} & new_params.keys():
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
            if self.manual_execution:
                if changed:
                    if node.block_id in linked_output.FIT_BLOCKS:
                        node.fit_edited = True
                    affected = {node_id} | self._descendants_of(node_id)
                    self.dirty_nodes.update(affected)
                    for nid in affected:
                        self.nodes[nid].execution_error = ''
                return {'mode': 'staged', 'recomputed_nodes': []}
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

    def _background_guide_source(self, node):
        result = self.cached_results.get(node.node_id)
        return self.cached_packets.get(node.parent_id) or (result and result.raw_input)

    @staticmethod
    def _zlp_search_input(node):
        ref_id = node.params.get('ref_node_id')
        return ref_id or (node.parent_id if node.params.get('alignment_mode') != 'binding' else None)

    def geometry_editor(self, node_id):
        from .spectrum_preview import raster_view
        with self._lock:
            node = self.nodes[node_id]
            if node.block_id == 'zlp_energy_align':
                source_id = self._zlp_search_input(node)
                reference = bool(node.params.get('ref_node_id'))
                source = self.cached_packets.get(source_id)
                guide = None
                if source_id is not None and source_id not in self.dirty_nodes:
                    if (source is not None and 'E' in source.axes and not source.meta.get('unavailable')
                            and (not reference or (source.meta.get('source_role') == 'alignment_reference'
                                                   and not source.meta.get('zlp_axis_rezeroed')))):
                        guide = zlp_search_guide(source)
                    elif source is None:
                        result = self.cached_results.get(node_id)
                        detached = (result.line_guides or {}).get('E') if result else None
                        if detached and detached['source_id'] == source_id:
                            guide = detached['guide']
                if guide is None:
                    raise ValueError('请先执行含 E 轴的上游或参考，获取寻峰输入谱')
                return {**guide, 'search_reference': reference, 'search_window': True}
            if node.block_id in LINE_BLOCKS:
                source = self.cached_packets.get(node.parent_id)
                result = self.cached_results.get(node_id)
                if source is not None:
                    axis = selected_axis(source.axes, node.params)
                    guides = source_guides(source, axis)
                elif result and result.line_guides:
                    guides = result.line_guides
                    axis = selected_axis(guides, node.params)
                else:
                    raise ValueError('请先执行上游，获取输入网格')
                return {**guides[axis], 'axis': axis}
            if node.block_id in linked_output.FIT_BLOCKS:
                published = self.cached_packets.get(node_id)
                source = published if published is not None else self._background_guide_source(node)
                if not q_size(source) or 'E' not in source.axes:
                    raise ValueError('请先执行上游，获取含 q 和 E 轴的输入网格')
            elif node.block_id == 'auto_partition':
                meta = self.cached_packets[node_id].meta
                image = meta['partition_guide']
                return {'cuts':meta['partition_cuts'], 'grid':meta['partition_grid'], 'haadf_guide':meta['partition_haadf_guide'],
                        'image':raster_view(image,cmap='magma')['data_url'],'shape':list(image.shape)}
            else:
                raise ValueError('此节点没有分区编辑器')
        # The snapshot is read-only. Rasterize the local plane outside the graph lock.
        return fit_residual_guide(source, published=published is not None)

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

    def _initial_fit_source(self, node):
        if (not self.manual_execution or node.block_id not in linked_output.FIT_BLOCKS
                or node.parent_id in self.dirty_nodes):
            return None
        source = self.cached_packets.get(node.parent_id)
        return source if source is not None and 'E' in source.axes and not source.meta.get('unavailable') else None

    def initial_fit_windows(self, node_id):
        """Discover candidates without running a fit or holding the graph lock."""
        from .fit_windows import energy_mev, parse_windows, resolve_windows
        with self._lock:
            node = self.nodes[node_id]
            raw = self._initial_fit_source(node)
            if raw is None:
                raise ValueError('请先执行含 E 轴的上游')
            params, block_id = deepcopy(node.params), node.block_id
        ranges = scoped_ranges(raw, params)
        if ranges == []:
            return {'primary': [], 'reason': '请先添加 q 选区'}
        primary = parse_windows(params.get('primary_windows'))
        mode = params.get('window_mode')
        if primary is not None:
            energy_mev(raw)  # Verify candidate units before plotting them on this input.
            return {'primary': primary}
        if mode == 'legacy':
            return {'primary': []}  # don't reinterpret old percentage windows as calibrated candidates
        if block_id == 'powerlaw_background':
            from .blocks.spectral_blocks import powerlaw_absolute_windows
            e, _ = energy_mev(raw)
            return {'primary': powerlaw_absolute_windows(e, params, primary) or []}
        source = scoped_input(raw, ranges) if mode == 'auto' else raw
        _, editor, _ = resolve_windows(source, params, positive_only=block_id == 'zlp_power', diagnostics=False)
        return {'primary': editor['primary'], 'reason': editor.get('reason')}

    def spectrum_preview(self, node_id, indices=None, primary_windows=None, *, overview_key=False):
        overview = {} if overview_key is not False else None
        base = self._spectrum_preview(node_id, indices, primary_windows, overview)
        if overview:
            key = overview['key']
            base['overview_key'] = key
            if key != overview_key:
                # Render the accepted output position outside the graph lock.
                base['eq_overview'] = fit_residual_guide(overview['packet'], overview['position'],
                                                        published=overview['published'], include_contrast=True)
        return base

    def _spectrum_preview(self, node_id, indices, primary_windows, overview):
        from .spectrum_preview import local_curve, select_indices, spectrum_preview
        with self._lock:
            node = self.nodes[node_id]
            definition = BLOCK_REGISTRY[node.block_id]
            packet = self.cached_packets.get(node_id)
            input_only = packet is None
            if input_only:
                packet = self._initial_fit_source(node)
                if packet is None:
                    raise KeyError(node_id)
            mode = preview_mode(node.block_id, packet)
            if not mode:
                raise ValueError("此积木不支持局部谱预览")
            output_view = mode == 'output'
            parent_id = node.published_parent if self.manual_execution else node.parent_id
            raw = packet
            if parent_id and not output_view and not input_only:
                published = self.cached_results.get(node_id)
                raw = (published and published.raw_input) or self.cached_packets.get(parent_id)
                if raw is None:
                    raise ValueError('原始拟合输入不可用，请重新执行该块')
            selected = select_indices(packet, indices or {})
            raw_selected = pretrim_indices(packet, selected) if raw is not packet and not packet.meta.get('unavailable') else selected
            if overview is not None and mode == 'fit' and 'q' in packet.axes:
                fixed = tuple((a,i) for a,i in selected.items() if a not in ('q', 'E'))
                key = str(hash((self._graph_revision,id(packet),input_only,fixed)))
                overview.update(packet=packet, position=selected, published=not input_only, key=key)
            params = deepcopy(node.published_params if self.manual_execution and not input_only else node.params)
            params.setdefault('haadf_cmap',params.get('cmap','magma'))
            base = spectrum_preview(packet, raw, selected, background=bool(node.parent_id) and not output_view and not input_only,
                                    params={**params, 'display_from_fit_start': False} if input_only else params,
                                    raw_indices=raw_selected, momentum_map=output_view or definition.block_id == 'ingest_synchronized',
                                    haadf_cache=self._haadf_preview_cache)
            if input_only:
                base['fit_input_only'] = True
            ranges = scoped_ranges(packet, params) if input_only and primary_windows is not None else None
            if ranges and selected_q(ranges, selected['q']) is None:
                base['background_skipped'] = OUTSIDE
            pooled_pearson = definition.block_id == "pearson_background" and raw.data.ndim > 1
            pool_label = 'q 选区内' if (ranges if input_only else packet.meta.get(RANGES)) else '上游'
            scope_note = f'；Pearson 使用{pool_label}均谱拟合形状，再按当前位置缩放（与正式计算一致）' if pooled_pearson else ''
            base["fit_scope"] = "local_qe_map" if "eq_map" in base else "pooled_shape_local_scale" if pooled_pearson else "local_trace"
            base["note"] += scope_note
            # A paused full-grid packet may merely inherit another upstream fit's metadata.
            pooled = None
            if pooled_pearson and not input_only and not packet.meta.get("unavailable"):
                pooled = packet.meta.get("pearson_raw_1d")
            elif pooled_pearson and not input_only and packet.meta.get(RANGES):
                pooled = packet.meta.get("pearson_raw_1d")
                if pooled is None:
                    pooled = (packet.meta.get("window_editor") or {}).get("y")
            if primary_windows is None:
                return base
            if not node.parent_id or not any(p.name == "primary_windows" for p in definition.params):
                raise ValueError("此积木不支持临时拟合窗")
            if not isinstance(primary_windows, list):
                raise ValueError("临时拟合区间须为起点/终点列表")
            if base.get('background_skipped') or ranges == [] or (not input_only and packet.meta.get(RANGES) == []):
                return {**base, 'preview_only': True}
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
        # The local trace already represents one selected q; it has no q axis.
        params.update(primary_windows=primary_windows or "", window_mode="manual", **{MODE: 'all'})
        try:
            if pooled_pearson:
                from .blocks.spectral_blocks import _preview_pearson_bg
                output = _preview_pearson_bg(scoped_input(raw, ranges), trace, params, pooled=pooled)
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
        return self._graph_order(self.nodes, self.node_order)

    @classmethod
    def _graph_order(cls, nodes, order):
        visited, visiting, ordered = set(), set(), []

        def visit(nid):
            if nid in visiting:
                raise ValueError("积木输入形成循环引用")
            if nid not in nodes:
                raise ValueError(f"引用节点不存在: {nid}")
            if nid in visited:
                return
            visiting.add(nid)
            for dep in cls._graph_dependencies(nodes[nid], nodes, order):
                if dep in nodes and nodes[dep].block_id == "export_sink":
                    raise ValueError("终点是终结块，不能用作其他积木输入")
                visit(dep)
            visiting.remove(nid)
            visited.add(nid)
            ordered.append(nid)

        for nid in order:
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
        fit_checkpoint()
        defn = BLOCK_REGISTRY[node.block_id]
        parent = packets.get(node.parent_id) if node.parent_id else None
        if node.block_id == 'export_sink' and self.manual_execution:
            # A forward collector validates configuration, not scientific arrays. Its
            # dependencies may already have been delivered and freed by this step.
            parent = DataPacket(sample_id=dataset.group_key, axes=[], data=np.empty(0))
        elif node.block_id == "export_sink":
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
            output = _science_packet(output, preserve_float32_output=defn.preserve_float32_output)
        if parent is not None and 'nan_line_indices' in output.meta and output.meta['nan_line_indices'] is parent.meta.get('nan_line_indices'):
            output = output.copy_with(meta={k: v for k, v in output.meta.items() if k != 'nan_line_indices'})
        # Align/stack finalize their own grids before returning from compute.
        # Ingest and display-only steps do not change scientific support.
        if (not output.meta.get('unavailable') and not defn.is_root and defn.category not in ('advisor', 'output')
                and node.block_id not in (PARTITION, 'spatial_crop', 'energy_window_map', 'haadf_row_align', 'frame_stack')
                and not (node.block_id in linked_output.FIT_BLOCKS and node.params.get(MODE) == SEGMENTED)):
            output = trim_nan_lines(output, node.block_id, ctx)
        display = self._display_packet(node, output, packets)
        guides = source_guides(parent) if self.manual_execution and node.block_id in LINE_BLOCKS else None
        if self.manual_execution and node.block_id == 'zlp_energy_align' and not output.meta.get('unavailable'):
            source_id = self._zlp_search_input(node)
            if source_id is not None:
                guides = {'E': {'guide': zlp_search_guide(packets[source_id]), 'source_id': source_id}}
        if output.meta.get('nan_line_all_missing'):
            return BlockResult(output, [], {}, "needs_review", "; ".join(display.warnings),
                               value_stats=ctx.get('output_value_stats'), line_guides=guides)
        fit_checkpoint()
        if export_slots is None or defn.is_temporary:
            figures, metrics, status, reason = defn.render_fn(display, node.params, ctx)
        else:
            from .plotting import export_figure_slots
            with export_figure_slots(export_slots):
                figures, metrics, status, reason = defn.render_fn(display, node.params, ctx)
        return BlockResult(output, figures, metrics, status, reason, value_stats=ctx.get('output_value_stats'),
                           line_guides=guides)

    def _sync_partition_areas(self, nid, packet):
        for index in range(1, int(packet.meta.get("partition_count", 0)) + 1):
            if index in self.nodes[nid].params.get("omitted_areas", []):
                continue
            if not any(n.parent_id == nid and n.block_id == "partition_area" and n.params.get("area_index") == index for n in self.nodes.values()):
                self._create_node("partition_area", nid, {"area_index": index}, explicit_id=f"{nid}_area_{index}")

    def _discard_result(self, nid):
        self.cached_packets.pop(nid, None)
        self.cached_results.pop(nid, None)
        self._claim_checks.pop(nid, None)
        self.nodes[nid].view_grid = None
        self.nodes[nid].released = False
        self.nodes[nid].consumed.clear()
        self.nodes[nid].published_params = None
        self.nodes[nid].execution_error = ''
        self.dirty_nodes.add(nid)

    def _execution_blocker(self, node, *, planned_inputs=None):
        """Strict at compute time; for the button, allow resolvable pending inputs."""
        item = self.datasets.get(node.params.get('dataset_key')) if node.params.get('dataset_key') else self.active_dataset
        if self._upload_barrier(node, item):
            return '请先解除存档并重新上传数据' if node.node_id in self._sealed() else '请重新上传并应用导入数据'
        if self.active_dataset is None:
            return '请先应用导入数据'
        result = self.cached_results.get(node.node_id)
        if result and node.node_id not in self.dirty_nodes and result.packet.meta.get('unavailable'):
            return result.status_reason or '当前配置未产生可用结果，请调整参数或更新上游'
        if BLOCK_REGISTRY[node.block_id].is_root:
            if node.params.get('awaiting_source'):
                return '请先为此独立起点应用导入数据'
            key = node.params.get('dataset_key')
            return f'固定起点数据源尚未导入: {key}' if key and key not in self.datasets else ''
        if node.block_id == 'zlp_vacuum' and not node.params.get('ref_node_id'):
            key = node.params.get('vacuum_dataset_key')
            if key and key not in self.datasets:
                return f'真空数据源尚未导入: {key}'
        if self._extra_area(node):
            return '此区域不在当前分区范围内'
        for dep in self._dependencies(node):
            pkt = self.cached_packets.get(dep)
            if node.block_id == 'export_sink' and self.manual_execution and dep in node.consumed and dep not in self.dirty_nodes:
                continue
            if dep in self.dirty_nodes or pkt is None:
                if planned_inputs is None:
                    return f'上游待执行：{self._title(self.nodes[dep])} ({dep})'
                if node.block_id == 'export_sink':
                    return '终点还有待执行的输入；请用树工具栏的 ▶ Play 执行整树'
                if planned_inputs[dep]:
                    return f'上游不可用：{planned_inputs[dep]}'
                continue  # Validate against the newly published input, never a stale shape.
            own_area = node.block_id == 'partition_area' and dep == node.parent_id and 'partition_area_masks' in pkt.meta
            if pkt.meta.get('unavailable') and node.block_id != 'export_sink' and not own_area:
                return f'上游不可用：{self._title(self.nodes[dep])} ({dep})'
        if node.block_id == 'export_sink' and self.manual_execution:
            return ''
        if planned_inputs is not None and (node.parent_id in self.dirty_nodes or node.parent_id and node.parent_id not in self.cached_packets):
            return ''
        ok, reason = BLOCK_REGISTRY[node.block_id].check_compatibility(self.cached_packets.get(node.parent_id))
        return '' if ok else reason

    def _live_fit_blocker(self, node, sealed):
        if node.node_id in sealed:
            return '存档路径已锁定；请先解除存档'
        return self._execution_blocker(node) or node.execution_error

    def _button_blockers(self, order):
        blockers = {}
        sealed = self._sealed()
        for nid in order:
            node = self.nodes[nid]
            blockers[nid] = ('' if node.pinned else '存档路径已锁定；请先解除存档' if nid in sealed else
                             self._execution_blocker(node, planned_inputs=blockers) or node.execution_error)
        return blockers

    def _publish_node(self, node):
        nid = node.node_id
        result = self._evaluate(node, self.cached_packets, self.active_dataset)
        if node.block_id == 'export_sink':
            # A collector owns no scientific output: do not pin the final producer via copy_with().
            result.packet = DataPacket(sample_id=result.packet.sample_id, axes=[], data=np.empty(0))
        if node.block_id in linked_output.FIT_BLOCKS:
            parent = self.cached_packets[node.parent_id]
            result.raw_input = DataPacket(sample_id=parent.sample_id, axes=parent.axes, data=parent.data, coords=parent.coords,
                                          meta={'source_role': parent.meta.get('source_role')})
        node.slot_info = linked_output.slot_info(node.block_id, result)
        node.view_grid = SimpleNamespace(axes=list(result.packet.axes), coords=dict(result.packet.coords),
                                         data=SimpleNamespace(shape=result.packet.data.shape))
        self.export_node = nid
        node.released = False
        self.cached_packets[nid] = result.packet
        self.cached_results[nid] = result
        self._claim_checks.pop(nid, None)
        self.dirty_nodes.discard(nid)
        node.published_params = deepcopy(node.params)
        node.published_parent = node.parent_id
        node.has_executed = True
        node.execution_error = ''
        if node.select_first_output and not result.packet.meta.get('unavailable'):
            self._check_default_figure(node)
            node.select_first_output = False
        if node.block_id in PARTITION_BLOCKS:
            self._sync_partition_areas(nid, result.packet)

    def execute_subtree(self, node_id, *, priority=()):
        """Interactive execution stops at this block; offline callers retain the legacy cache contract."""
        if self.manual_execution:
            return self._forward_run(node_id, priority=priority)
        with self._transaction():
            order = self._topological_order()
            reason = self._button_blockers(order)[node_id]
            if reason:
                raise ValueError(reason)
            scope = {node_id}
            for nid in reversed(order):
                if nid in scope and self.nodes[nid].block_id != 'export_sink':
                    scope.update(dep for dep in self._dependencies(self.nodes[nid])
                                 if dep in self.dirty_nodes or dep not in self.cached_results)
            descendants = self._descendants_of(node_id)
            self.dirty_nodes.update(descendants | {node_id})
            scope.update(nid for nid in descendants if self.nodes[nid].has_executed)
            return self._execute_scope(scope)

    def execute_all(self, *, visit=None, priority=()):
        """Global Play publishes the live tree, including first runs and new area ports."""
        if self.manual_execution:
            return self._forward_run(visit=visit, priority=priority)
        with self._transaction():
            if not self.nodes or self.active_dataset is None:
                raise ValueError('请先应用导入数据')
            self.dirty_nodes.update(self.nodes)
            return self._execute_scope(set(self.nodes), whole_tree=True)

    def _execute_scope(self, scope, *, whole_tree=False):
        done, skipped = [], {}
        while scope:
            for nid in self._topological_order():
                if nid not in scope:
                    continue
                scope.remove(nid)
                node = self.nodes[nid]
                reason = self._execution_blocker(node)
                if whole_tree and node.block_id == 'export_sink' and any(
                        dep in self.cached_results for dep in self._dependencies(node)):
                    # A collector may deliver healthy branches and disclose missing outputs.
                    reason = ''
                if reason:
                    self._discard_result(nid)
                    skipped[nid] = reason
                    continue
                before = len(self.node_order)
                try:
                    self._publish_node(node)
                except (ValueError, FloatingPointError) as exc:
                    self._discard_result(nid)
                    node.execution_error = skipped[nid] = str(exc)
                    continue
                done.append(nid)
                if len(self.node_order) != before:
                    if whole_tree:
                        scope.update(self.node_order[before:])
                    break  # Partition added ports: re-sort before evaluating any collector.
        return {'recomputed_nodes': done, 'skipped': skipped}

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
                if node.block_id in PARTITION_BLOCKS:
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
        sealed = self._sealed()
        blockers = self._button_blockers(order) if self.manual_execution else {}
        retained = self._fit_residents() if self.manual_execution else set()
        outgoing = self._outgoing()
        for nid in order:
            result = self.cached_results.get(nid)
            if result and "E" in result.packet.axes and self.nodes[nid].block_id != "export_sink":
                ref_candidates.append({"value": nid, "label": f"{self._title(self.nodes[nid])} ({nid})"})
        for nid in order:
            fit_checkpoint()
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
            for meta in node.slot_info:
                slot = meta['slot_id']
                obj = next((f for f in figures + linked if f['slot_id'] == slot), None)
                if obj is None and not result:
                    obj = dict(slot_id=slot, title=meta['title'], historical=True, checked=slot in node.checked_figures,
                               slide_page=node.checked_figures.get(slot,1), image_checked='image' in node.checked_exports.get(slot,()),
                               data_checked='data' in node.checked_exports.get(slot,()), data_export_available=bool(meta['data_bytes']))
                    figures.append(obj)
                    if obj['checked'] or obj['image_checked'] or obj['data_checked']:
                        export_items.append({**obj, 'node_id': nid, 'node_title': self._title(node)})
                if obj is not None:
                    obj.update(meta)
            parent = self.cached_packets.get(node.parent_id)
            if parent is None and node.parent_id:
                parent = self.nodes[node.parent_id].view_grid
            # Parameter values stay in recipe units; the UI converts only at its boundary.
            source = parent if parent is not None else result.packet if result else None
            energy_axis = None
            if source is not None and 'E' in source.axes and (coord := source.coords.get('E')):
                ends = (coord.indices[0], coord.indices[-1]) if coord.indices else (0, source.data.shape[source.axes.index('E')] - 1)
                _, unit = energy_display_scale(coord.offset + coord.scale * np.asarray(ends), coord.unit)
                energy_axis = dict(native=coord.unit, display=unit, channel_step=float(abs(coord.scale)))
            values = dict(node.params)
            q_fit = node.block_id in linked_output.FIT_BLOCKS
            q_input_size = q_size(source) if q_fit else None
            q_edit = q_fit and values.get(MODE) == SEGMENTED
            q_guide = self._background_guide_source(node) if q_fit else None
            blocked = (self._descendants_of(nid) | {nid, node.parent_id}
                       if any(p["kind"] in ("node_ref", "node_refs") for p in cat["params"]) else set())
            schema = []
            for spec in cat["params"]:
                spec = dict(spec)
                if q_fit and ((spec['name'] == MODE and source is not None and q_input_size is None and not q_edit)
                              or (spec['name'] == RANGES and not q_edit)):
                    spec['kind'] = 'hidden'
                if node.block_id == 'zlp_energy_align':
                    name = spec['name']
                    reference = bool(values.get('ref_node_id'))
                    if name in ('search_lo_pct', 'search_hi_pct') and (reference or values.get('alignment_mode') == 'binding'):
                        spec['kind'] = 'hidden'
                    if name in ('reference_search_lo_pct', 'reference_search_hi_pct'):
                        if reference:
                            spec['advanced'] = False
                        else:
                            spec['kind'] = 'hidden'
                if spec['name'] == 'line_axis' and parent and node.block_id in LINE_BLOCKS:
                    spec['options'] = [dict(value=a, label=a) for a in parent.axes]
                    if not values['line_axis'] and 'E' in parent.axes:
                        values['line_axis'] = selected_axis(parent.axes, values)
                if defn.is_root and result:
                    if "E" not in result.packet.axes and spec["name"] in ("spectrum_scale", "override_dispersion"):
                        spec["kind"] = "hidden"
                    source_format = {"dm4_dataset": "source_format", "haadf_dm4_dataset": "haadf_source_format"}.get(spec["name"])
                    if source_format and (result.packet.meta.get(source_format) != "dm4" or
                                          spec["name"] == "haadf_dm4_dataset" and result.packet.modality == "HAADF"):
                        spec["kind"] = "hidden"
                if node.block_id in ('frame_stack', 'eels_spatial_integrate', 'spatial_pooling', 'auto_partition'):
                    name = spec['name']
                    temporal = name in ('reference_frame', 'spatial_align_axes', 'max_shift')
                    if node.block_id == 'frame_stack' and name == 'x_drift_direction' and values.get('spatial_align_axes', 'both') in ('y', 'none'):
                        spec['kind'] = 'hidden'
                    if node.block_id == 'frame_stack' and name == 'max_shift' and values.get('spatial_align_axes') == 'none':
                        spec['kind'] = 'hidden'
                    zlp_enabled = values.get('align_zlp', True) if node.block_id == 'frame_stack' else values.get('register_members')
                    if name.startswith('zlp_') or name == 'q_max_shift_ch' or (node.block_id != 'frame_stack' and temporal):
                        if not zlp_enabled or (node.block_id != 'frame_stack' and temporal and parent is not None and 't' not in parent.axes):
                            spec['kind'] = 'hidden'
                        else:
                            z_method = values.get('zlp_method', 'voigt_mle')
                            voigt_only = {'zlp_q_mode', 'zlp_bf_fraction', 'zlp_fit_fwhm_factor',
                                          'zlp_auto_desaturate', 'zlp_sat_threshold', 'zlp_min_r2',
                                          'zlp_q_smile_deg', 'zlp_ncc_fallback'}
                            ncc_only = {'zlp_min_ncc', 'zlp_shared_ncc'}
                            if z_method == 'cross_correlation' and name in voigt_only:
                                spec['kind'] = 'hidden'
                            elif z_method == 'voigt_mle' and name in ncc_only and not values.get('zlp_ncc_fallback'):
                                spec['kind'] = 'hidden'
                if node.block_id in ("frame_stack", "eels_spatial_integrate", "auto_partition") and spec["name"] == "reference_frame" and parent is not None and "t" in parent.axes:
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
                    if self.manual_execution:
                        # Pending inputs have no verified axes yet. Keep authored references visible.
                        offered = {c['value'] for c in spec['options']}
                        for ref in order:
                            if (ref not in offered and ref not in blocked and self.nodes[ref].block_id != 'export_sink'
                                    and (self.nodes[ref].released or ref in self.dirty_nodes or ref in self._dependencies(node))):
                                spec['options'].append({'value': ref, 'label': f'{self._title(self.nodes[ref])} ({ref}) · 待验证'})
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
                    if node.params.get('axes') is None:
                        values[spec['name']] = selected_axes(parent, node.params)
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
                    try:
                        values['align_dim'] = parent.axes[haadf_align_axis(parent, node.params['align_dim'])]
                    except ValueError:
                        pass  # Authored axis may not exist on this sample.
                schema.append(spec)
            pending = self.manual_execution and nid in self.dirty_nodes
            live_fit = self.manual_execution and q_fit
            fit_input_only = not result and self._initial_fit_source(node) is not None
            fit_waiting = live_fit and not node.has_executed and not node.fit_edited
            live_blocker = self._live_fit_blocker(node, sealed) if live_fit else ''
            blocker = blockers.get(nid, '')
            reason = blocker or node.execution_error or ('结果已释放；可修改流程勾选，回算后可导出' if node.released else '')
            status = 'blocked' if reason else 'pending' if pending or not result else result.status
            if pending:
                reason = (reason or live_blocker or ('请调整参数或点 ▶ 开始拟合' if fit_waiting else '待实时拟合' if live_fit else '待执行')) + (
                    ' · 显示上次执行结果' if result else ' · 仅输入预览' if fit_input_only else ' · 尚无结果')
            dataset = self.datasets.get(node.params.get('dataset_key')) if node.params.get('dataset_key') else self.active_dataset
            nodes_ui.append({
                "node_id": nid, "parent_id": node.parent_id, "block_id": node.block_id,
                "title": self._title(node), "summary": defn.summary, "input_ids": self._dependencies(node),
                "category": defn.category, "category_label": cat["category_label"], "color": cat["color"], "tint": cat["tint"],
                "category_group": cat["category_group"], "category_section": cat["category_section"],
                "is_endpoint": node.block_id == "export_sink",
                "is_root": defn.is_root, "is_temporary": defn.is_temporary,
                'dataset': dataset.to_summary() if defn.is_root and dataset and not node.params.get('awaiting_source') else None,
                'released': node.released, 'consumed': sorted(node.consumed), 'checkpoint': node.checkpoint,
                'live_fit': live_fit, 'live_fit_blocker': live_blocker, 'fit_input_only': fit_input_only, 'fit_waiting': fit_waiting,
                'retained_for_fit': nid in retained,
                'can_release': self._can_release_leaf(nid, outgoing[nid], sealed, retained),
                'pinned': node.pinned, 'can_checkpoint': self._can_set_checkpoint(nid), 'can_export': self._can_export_result(nid),
                'pending': pending, 'execution_blocker': blocker or node.execution_error,
                'published_from_fit_start': node.published_params.get('display_from_fit_start', False) if node.published_params is not None else None,
                "params_schema": schema, "params_values": to_jsonable(values), "energy_axis": energy_axis,
                "spectrum_preview": fit_input_only or bool(result and preview_mode(node.block_id, result.packet)),
                'linked_figures': linked,
                'q_background_size': q_input_size,
                'geometry_editor': bool((q_size(q_guide) and 'E' in q_guide.axes) or
                                        (node.block_id == 'zlp_energy_align' and self._zlp_search_input(node)) or
                                        (node.block_id in LINE_BLOCKS and
                                         ((node.parent_id in self.cached_packets and 'E' in parent.axes) or result and result.line_guides)) or
                                        (result and node.block_id=='auto_partition' and values['method']=='manual' and 'partition_guide' in result.packet.meta)),
                "stitch_editor": result.packet.meta.get("stitch_editor") if result and result.figures and node.block_id == "spectrum_stitch" else None,
                "window_editor": to_jsonable(result.packet.meta.get("window_editor"))
                                 if result and any(p.name == "primary_windows" for p in defn.params) else None,
                "axes": result.packet.axes if result else [], "shape": list(result.packet.data.shape) if result else [],
                'status': status, 'status_reason': reason or (result.status_reason if result else ''),
                "unavailable": bool(result and result.packet.meta.get("unavailable")),
                'can_replace': nid not in sealed and self._can_replace(nid),
                'can_bypass': nid not in sealed and self._can_bypass(nid),
                "can_delete": nid not in sealed and not (node.block_id == 'partition_area' and node.parent_id in sealed),
                "delete_count": sum(self.nodes[other].block_id != "export_sink" for other in self._descendants_of(nid)) + 1 if self._extra_area(node) else 0,
                "metrics": to_jsonable(result.metrics) if result else {}, "figures": figures,
                "claim_check": self._claim_check(nid, result.packet) if result else {},
            })
        return {"export_node":self.export_node, "recipe_filename":self.recipe_filename, "active_dataset": self.active_dataset.to_summary() if self.active_dataset else None,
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

    def _read_recipe_file(self, filename):
        path = recipe_files.checked(self.recipes_dir, filename)
        return json.loads(path.read_text(encoding='utf-8'))

    def load_recipe_file(self, filename):
        with self._lock:
            self.load_recipe_dict(self._read_recipe_file(filename))
            self.recipe_filename = filename

    def preview_recipe(self, filename):
        """Project just the saved graph; do not load it or inspect datasets/caches."""
        with self._lock:
            recipe = self._read_recipe_file(filename)
        raw_nodes = recipe.get('nodes') if isinstance(recipe, dict) else None
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise ValueError('流程配置中没有积木。')
        nodes = {}
        for raw in raw_nodes:
            if not isinstance(raw, dict):
                raise ValueError('无效的积木配置。')
            nid, block, parent = (raw.get(key) for key in ('node_id', 'block_id', 'parent_id'))
            if not isinstance(nid, str) or not nid or nid in nodes or (parent is not None and not isinstance(parent, str)):
                raise ValueError('无效或重复的积木 ID。')
            if not isinstance(block, str) or block not in BLOCK_REGISTRY:
                raise ValueError(f'未找到积木定义：{block}')
            params = raw.get('params', {})
            if not isinstance(params, dict):
                raise ValueError('无效的积木参数。')
            refs, legacy = params.get('ref_node_ids', []), params.get('ref_node_id')
            if (not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs)
                    or (legacy is not None and not isinstance(legacy, str))):
                raise ValueError('无效的引用节点。')
            graph_params = {'ref_node_ids': refs, 'ref_node_id': legacy}
            if block == 'partition_area':
                default = BLOCK_REGISTRY[block].default_params()['area_index']
                try:
                    graph_params['area_index'] = int(params.get('area_index', default))
                except (ValueError, TypeError, OverflowError) as exc:
                    raise ValueError('无效的区域编号。') from exc
            nodes[nid] = GraphNode(nid, block, parent, graph_params, checkpoint=raw.get("checkpoint") is True)
        for node in nodes.values():
            parent = nodes.get(node.parent_id)
            if (BLOCK_REGISTRY[node.block_id].is_root != (node.parent_id is None)
                    or node.parent_id is not None and (parent is None or parent.block_id == 'export_sink')):
                raise ValueError('无效的积木起点或父节点。')
        order = self._graph_order(nodes, list(nodes))
        return [{'node_id': node.node_id, 'block_id': node.block_id, 'parent_id': node.parent_id,
                 'title': self._title(node), **({'checkpoint': True} if node.checkpoint else {}), 'color': BLOCK_REGISTRY[node.block_id].to_catalog_item()['color'],
                 'input_ids': self._graph_dependencies(node, nodes, order)} for node in (nodes[nid] for nid in order)]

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
            # Reuse identical, already applied sources; loading a recipe never reads or computes data.
            sources = [(n.block_id, n.published_params, self.cached_results[n.node_id]) for n in self.nodes.values()
                       if self.manual_execution and BLOCK_REGISTRY[n.block_id].is_root and n.node_id not in self.dirty_nodes
                       and n.node_id in self.cached_results]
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
                if raw['block_id'] == 'eels_spatial_integrate':
                    params.setdefault('register_members', False)  # Old recipes omitted this when integration did not align.
                node = self._create_node(raw['block_id'],raw.get('parent_id'),params,raw['node_id'])
                node.checkpoint = raw.get('checkpoint') is True
                if node.checkpoint and node.block_id == 'export_sink':
                    raise ValueError('终点不能作为存档点')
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
            if any(BLOCK_REGISTRY[n.block_id].is_root != (n.parent_id is None) or
                   n.block_id == 'partition_area' and self.nodes[n.parent_id].block_id not in PARTITION_BLOCKS
                   for n in self.nodes.values()):
                raise ValueError('自动线起点或区域端口连接无效')
            if self.manual_execution:
                for n in self.nodes.values():
                    for block, params, result in sources:
                        if not n.checkpoint and n.block_id == block and n.params == params:
                            self.cached_results[n.node_id] = result
                            self.cached_packets[n.node_id] = result.packet
                            n.slot_info = linked_output.slot_info(n.block_id, result)
                            self.export_node = n.node_id
                            n.published_params = deepcopy(params)
                            n.has_executed = True
                            self.dirty_nodes.discard(n.node_id)
                            break
            else:
                self.execute_dirty()

    def run_recipe_on_dataset(self, item: PairedAcquisitionItem, figure_keys: set[str] | None = None,
                              *, retain_results=True, figure_formats=None, published_run=None):
        # A global Play already computed the active sample; collect its frozen outputs once.
        if published_run is not None and item is not self.active_dataset:
            raise ValueError('不能用当前样品缓存导出其他样品')
        packets, results, warnings, slides = {}, {}, [], {}
        slots_by_node = {}
        for key, formats in (figure_formats or {}).items():
            nid, _, slot = key.partition("::")
            slots_by_node.setdefault(nid, {})[slot] = formats
        if figure_formats is not None:
            figure_keys = figure_formats.keys()
        order = self._topological_order()
        root_datasets = {nid: self._dataset_for(self.nodes[nid], item).to_summary() for nid in order
                         if BLOCK_REGISTRY[self.nodes[nid].block_id].is_root
                         and (published_run is None or nid not in published_run['skipped'])}
        for nid in order:
            node = self.nodes[nid]
            slots = slots_by_node.get(nid, {}) if figure_formats is not None else None
            if published_run is not None:
                if nid in published_run['skipped']:
                    warnings.append(f"[{self._title(node)} · {nid}] {published_run['skipped'][nid]}")
                    continue
                result = self.cached_results[nid]
            else:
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
                        entry["data_context"] = figure_context(self, nid, result, dataset=item, root_datasets=root_datasets)
                    slides.setdefault(page, []).append(entry)
        root = next((packets[nid] for nid in order if nid in packets and BLOCK_REGISTRY[self.nodes[nid].block_id].is_root), None)
        if root is None:
            raise ValueError('没有可用的导入起点，无法导出')
        return {"dataset": item, "sample_id": root.sample_id, "modality": root.modality, "slides_map": dict(sorted(slides.items())),
                "warnings": warnings, "results": results,
                "root_datasets": root_datasets}
