"""Pure workflow structure and v1 compatibility. No engine, files, datasets or execution."""
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from .block_spec import BLOCK_REGISTRY
from .blocks import FIT_BLOCKS
from .zlp_models import UNIFIED, clean_reference
from .image_lines import PARTITION_BLOCKS
from .kernels.npy_io import to_jsonable
from .kernels.packet_grid import integer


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


def node_params(block_id, override_params):
    params = BLOCK_REGISTRY[block_id].default_params()
    if block_id == "export_sink" and override_params and "formats" in override_params and "selection_mode" not in override_params:
        params["selection_mode"] = "legacy"  # explicit old delivery configurations remain readable
    if override_params:
        params.update(deepcopy(override_params))
        if block_id in FIT_BLOCKS:
            for key in RETIRED_FIT_VIEW_PARAMS:
                params.pop(key, None)
        if block_id in FIT_BLOCKS and "window_mode" not in override_params:
            if "primary_windows" in override_params:
                params["window_mode"] = "manual"
            elif block_id in ("pearson_background", "powerlaw_background") and any("win_" in k or k == "use_advisor_hint" for k in override_params):
                params["window_mode"] = "legacy"
        if block_id == "cross_branch_compare" and "ref_node_id" in override_params and "ref_node_ids" not in override_params:
            params["ref_node_ids"] = [override_params["ref_node_id"]] if override_params["ref_node_id"] else []
            params.pop("ref_node_id", None)
    if block_id == UNIFIED:
        clean_reference(params)
    if block_id in ("haadf_row_align", "frame_stack"):
        params.pop("trim_empty", None)  # retired; auto-trim is part of producing the node's grid
    if block_id == "zlp_energy_align":
        params.pop("rezero_axis", None)
        if params.get("alignment_mode") == "auto":
            params["alignment_mode"] = "local"
    return params


def dependencies(node, nodes, order):
    if node.block_id == "export_sink":
        producers = [i for i in order if nodes[i].block_id != "export_sink"]
        upstream = {dep for i in producers for dep in dependencies(nodes[i], nodes, order)}
        return [i for i in producers if i not in upstream]
    refs, legacy = node.params.get("ref_node_ids", []), node.params.get("ref_node_id")
    if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
        raise ValueError("对比输入必须是节点 ID 列表")
    if legacy is not None and not isinstance(legacy, str):
        raise ValueError("无效的引用节点")
    return list(dict.fromkeys(([node.parent_id] if node.parent_id else []) + refs + ([legacy] if legacy else [])))


def graph_order(nodes, order):
    """Stable depth-first postorder, without Python recursion for long pipelines."""
    visited, visiting, ordered = set(), set(), []
    for start in order:
        stack = [(start, False)]
        while stack:
            nid, leaving = stack.pop()
            if leaving:
                visiting.remove(nid)
                visited.add(nid)
                ordered.append(nid)
            elif nid not in visited:
                if nid in visiting:
                    raise ValueError("积木输入形成循环引用")
                if nid not in nodes:
                    raise ValueError(f"引用节点不存在: {nid}")
                visiting.add(nid)
                stack.append((nid, True))
                for dep in reversed(dependencies(nodes[nid], nodes, order)):
                    if dep in nodes and nodes[dep].block_id == "export_sink":
                        raise ValueError("终点是终结块，不能用作其他积木输入")
                    stack.append((dep, False))
    return ordered


def _saved_params(block, overrides):
    params = dict(overrides)
    if block == "haadf_row_align":
        if params.get("ref_mode") in ("boundary", "manual"):
            params.update(ref_mode="median_profile", retired_edge_mode=True)
        params.pop("edge_points", None)
        params.pop("edge_index", None)
    if block == "auto_partition":
        params.setdefault("connected", False)
        params.setdefault("method", "haadf_quantile")
    if block == "eels_spatial_integrate":
        params.setdefault("register_members", False)
    return node_params(block, params)


# A single migration for page assignments, image/data checks, and sink keys.
_SLOT_ALIASES = {
    ("haadf_row_align", "haadf_align_comparison"): ("aligned_haadf_clean", "haadf_shift_trace"),
    ("ingest_synchronized", "raw_mean_eels"): ("raw_local_eels",),
}


def _read_node(raw):
    if not isinstance(raw, dict):
        raise ValueError("无效的积木配置")
    nid, block, parent = (raw.get(k) for k in ("node_id", "block_id", "parent_id"))
    if not isinstance(nid, str) or not nid or (parent is not None and not isinstance(parent, str)):
        raise ValueError("无效的积木或父节点 ID")
    if not isinstance(block, str) or block not in BLOCK_REGISTRY:
        raise ValueError(f"未找到积木定义: {block}")
    params = raw.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("无效的积木参数")
    node = GraphNode(nid, block, parent, _saved_params(block, params), checkpoint=raw.get("checkpoint") is True)
    if block == "partition_area":
        node.params["area_index"] = integer(node.params["area_index"], "区域编号", 1)
    if node.checkpoint and block == "export_sink":
        raise ValueError("终点不能作为存档点")
    pages, exports = raw.get("checked_figures", {}), raw.get("checked_exports", {})
    if not isinstance(pages, dict) or not isinstance(exports, dict):
        raise ValueError("无效的图件导出勾选")
    node.checked_figures = {str(slot): int(page) for slot, page in pages.items()}
    for slot, kinds in exports.items():
        if not isinstance(kinds, list) or any(k not in ("image", "data") for k in kinds):
            raise ValueError("无效的图件导出勾选")
        node.checked_exports[str(slot)] = sorted(set(kinds))
    for (source_block, old), replacements in _SLOT_ALIASES.items():
        if source_block == block:
            for checks in (node.checked_figures, node.checked_exports):
                if old in checks:
                    value = checks.pop(old)
                    for slot in replacements:
                        checks.setdefault(slot, deepcopy(value))
    return node


def parse_recipe(recipe):
    """One structural interpretation for preview and load. Leave the caller's JSON untouched."""
    raw_nodes = recipe.get("nodes") if isinstance(recipe, dict) else None
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise ValueError("自动线配置中没有节点")
    nodes = {}
    for raw in raw_nodes:
        node = _read_node(raw)
        if node.node_id in nodes:
            raise ValueError(f"重复节点 ID: {node.node_id}")
        nodes[node.node_id] = node
    for node in nodes.values():
        parent = nodes.get(node.parent_id)
        if node.parent_id is not None and parent is None:
            raise ValueError(f"引用节点不存在: {node.parent_id}")
        if BLOCK_REGISTRY[node.block_id].is_root != (node.parent_id is None):
            raise ValueError("无效的积木起点或父节点")
        if parent and parent.block_id == "export_sink":
            raise ValueError("终点必须是终结块")
        if node.block_id == "partition_area" and parent.block_id not in PARTITION_BLOCKS:
            raise ValueError("自动线区域端口连接无效")
        if node.block_id == "export_sink":
            keys = node.params.get("figure_keys", [])
            if not isinstance(keys, list) or any(not isinstance(key, str) for key in keys):
                raise ValueError("无效的图件引用")
            migrated = []
            for key in keys:
                source, sep, slot = key.partition("::")
                if sep and source in nodes:
                    migrated.extend(f"{source}::{s}" for s in _SLOT_ALIASES.get((nodes[source].block_id, slot), (slot,)))
                else:
                    migrated.append(key)  # retain missing authored references
            node.params["figure_keys"] = list(dict.fromkeys(migrated))
    return nodes, graph_order(nodes, list(nodes))
