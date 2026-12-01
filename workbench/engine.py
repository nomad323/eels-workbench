"""Branching Block Tree Execution Engine with Upstream Snapshot Cache & Recipe Replay."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
import uuid

from .block_spec import BLOCK_REGISTRY, BlockResult, ParamSpec
from .kernels.npy_io import PairedAcquisitionItem, to_jsonable
from .packet import DataPacket


@dataclass
class GraphNode:
    node_id: str
    block_id: str
    parent_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    # Maps figure slot_id -> PPT slide page number (1, 2, 3...) when checked ☑
    checked_figures: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "block_id": self.block_id,
            "parent_id": self.parent_id,
            "params": to_jsonable(self.params),
            "checked_figures": dict(self.checked_figures),
        }


class WorkbenchEngine:
    """Manages active workflow tree, per-node snapshot caching, two-tier slider updates, and batch replay."""

    def __init__(self, workspace_dir: str | Path):
        self.workspace_dir = Path(workspace_dir)
        self.recipes_dir = self.workspace_dir / "recipes"
        self.recipes_dir.mkdir(parents=True, exist_ok=True)

        self.nodes: dict[str, GraphNode] = {}
        self.node_order: list[str] = []
        self.cached_packets: dict[str, DataPacket] = {}
        self.cached_results: dict[str, BlockResult] = {}
        self.dirty_nodes: set[str] = set()
        self.active_dataset: PairedAcquisitionItem | None = None

    def set_dataset(self, item: PairedAcquisitionItem) -> None:
        self.active_dataset = item
        self.cached_packets.clear()
        self.cached_results.clear()
        self.dirty_nodes = set(self.nodes.keys())
        if not self.nodes:
            self.reset_to_default_seed()
        else:
            self.execute_dirty()

    def reset_to_default_seed(self) -> None:
        """Initialize a clean starter tree showcasing the user's exact Scratch branching example!"""
        self.nodes.clear()
        self.node_order.clear()
        self.cached_packets.clear()
        self.cached_results.clear()

        n_root = self._create_node("ingest_synchronized", parent_id=None)
        n_root.checked_figures = {"raw_haadf": 1}

        n_align = self._create_node("haadf_row_align", parent_id=n_root.node_id)
        n_align.checked_figures = {"haadf_align_comparison": 1}

        # Branch A: Global EELS integration (维度 1,2)
        n_int = self._create_node("eels_spatial_integrate", parent_id=n_align.node_id)
        n_int.checked_figures = {"integrated_eels_1d": 2}

        # Branch B: Fork from same parent n_align -> Auto Partition!
        n_part = self._create_node("auto_partition", parent_id=n_align.node_id)
        n_part.checked_figures = {"partition_haadf_overlay": 1, "partition_region_spectra": 2}

        # Cross-branch overlay comparing Partition Spectra with Global Spectrum
        n_cmp = self._create_node(
            "cross_branch_compare",
            parent_id=n_part.node_id,
            override_params={"ref_node_id": n_int.node_id, "normalize": True, "stack_offset": 0.28},
        )
        n_cmp.checked_figures = {"cross_branch_overlay": 2}

        if self.active_dataset is not None:
            self.execute_dirty()

    def _create_node(
        self,
        block_id: str,
        parent_id: str | None,
        override_params: dict[str, Any] | None = None,
        explicit_id: str | None = None,
    ) -> GraphNode:
        if block_id not in BLOCK_REGISTRY:
            raise KeyError(f"未找到积木定义: {block_id}")
        defn = BLOCK_REGISTRY[block_id]
        params = defn.default_params()
        if override_params:
            params.update(override_params)
        nid = explicit_id or f"n_{uuid.uuid4().hex[:6]}"
        node = GraphNode(node_id=nid, block_id=block_id, parent_id=parent_id, params=params)
        self.nodes[nid] = node
        self.node_order.append(nid)
        self.dirty_nodes.add(nid)
        return node

    def add_child_block(
        self,
        parent_id: str,
        block_id: str,
        override_params: dict[str, Any] | None = None,
    ) -> GraphNode:
        if parent_id not in self.nodes:
            raise KeyError(f"父节点不存在: {parent_id}")
        parent_pkt = self.cached_packets.get(parent_id)
        defn = BLOCK_REGISTRY[block_id]
        if parent_pkt is not None:
            ok, reason = defn.check_compatibility(parent_pkt)
            if not ok:
                raise ValueError(f"积木拼接防呆拦截: {reason}")
        node = self._create_node(block_id, parent_id=parent_id, override_params=override_params)
        # Auto-check first figure onto Slide 1 by default for convenience
        self.execute_dirty()
        res = self.cached_results.get(node.node_id)
        if res and res.figures and not node.checked_figures:
            node.checked_figures[res.figures[0].slot_id] = 1
        return node

    def delete_subtree(self, node_id: str) -> None:
        if node_id not in self.nodes:
            return
        if self.nodes[node_id].parent_id is None:
            raise ValueError("根导入积木不可删除（可在顶部切换数据集）")
        to_remove = self._descendants_of(node_id) | {node_id}
        for nid in to_remove:
            self.nodes.pop(nid, None)
            self.cached_packets.pop(nid, None)
            self.cached_results.pop(nid, None)
            self.dirty_nodes.discard(nid)
        self.node_order = [nid for nid in self.node_order if nid not in to_remove]

    def _descendants_of(self, node_id: str) -> set[str]:
        desc: set[str] = set()
        frontier = [node_id]
        while frontier:
            cur = frontier.pop()
            for nid, n in self.nodes.items():
                if n.parent_id == cur and nid not in desc:
                    desc.add(nid)
                    frontier.append(nid)
                # Also mark cross-branch consumers referencing cur!
                if n.params.get("ref_node_id") == cur and nid not in desc:
                    desc.add(nid)
                    frontier.append(nid)
        return desc

    def update_node_params(self, node_id: str, new_params: dict[str, Any]) -> dict[str, Any]:
        """Two-tier update: light params re-render from cached packet in ~15ms; heavy params recompute subtree."""
        if node_id not in self.nodes:
            raise KeyError(f"节点不存在: {node_id}")
        node = self.nodes[node_id]
        defn = BLOCK_REGISTRY[node.block_id]
        param_map: dict[str, ParamSpec] = {p.name: p for p in defn.params}

        heavy_changed = False
        for k, val in new_params.items():
            if k not in node.params or node.params[k] != val:
                node.params[k] = val
                spec = param_map.get(k)
                if spec is None or spec.tier == "heavy":
                    heavy_changed = True

        if not heavy_changed and node_id in self.cached_packets:
            # Fast path! Zero recomputation of arrays or downstream nodes!
            pkt = self.cached_packets[node_id]
            ctx = self._build_context()
            figs, metrics, status, reason = defn.render_fn(pkt, node.params, ctx)
            self.cached_results[node_id] = BlockResult(
                packet=pkt, figures=figs, metrics=metrics, status=status, status_reason=reason
            )
            return {"mode": "light_fast", "recomputed_nodes": [node_id]}

        # Heavy path: mark node and all downstream/cross-ref dependents dirty
        affected = {node_id} | self._descendants_of(node_id)
        self.dirty_nodes |= affected
        recomputed = self.execute_dirty()
        return {"mode": "heavy_subtree", "recomputed_nodes": recomputed}

    def toggle_figure_check(self, node_id: str, slot_id: str, checked: bool, slide_page: int = 1) -> None:
        if node_id not in self.nodes:
            raise KeyError(f"节点不存在: {node_id}")
        node = self.nodes[node_id]
        if checked:
            node.checked_figures[slot_id] = max(1, int(slide_page))
        else:
            node.checked_figures.pop(slot_id, None)

    def _topological_order(self) -> list[str]:
        visited: set[str] = set()
        ordered: list[str] = []

        def visit(nid: str):
            if nid in visited or nid not in self.nodes:
                return
            visited.add(nid)
            node = self.nodes[nid]
            if node.parent_id:
                visit(node.parent_id)
            ref_id = node.params.get("ref_node_id")
            if ref_id and ref_id in self.nodes and ref_id != nid:
                visit(ref_id)
            ordered.append(nid)

        for nid in self.node_order:
            visit(nid)
        return ordered

    def _build_context(self, dataset_override: PairedAcquisitionItem | None = None) -> dict[str, Any]:
        return {
            "paired_item": dataset_override or self.active_dataset,
            "node_packets": self.cached_packets,
        }

    def execute_dirty(self) -> list[str]:
        if self.active_dataset is None:
            return []
        recomputed: list[str] = []
        for nid in self._topological_order():
            if nid not in self.dirty_nodes and nid in self.cached_results:
                continue
            node = self.nodes[nid]
            defn = BLOCK_REGISTRY[node.block_id]
            parent_pkt = self.cached_packets.get(node.parent_id) if node.parent_id else None
            ctx = self._build_context()
            out_pkt = defn.compute_fn(parent_pkt, node.params, ctx)
            self.cached_packets[nid] = out_pkt
            figs, metrics, status, reason = defn.render_fn(out_pkt, node.params, ctx)
            self.cached_results[nid] = BlockResult(
                packet=out_pkt,
                figures=figs,
                metrics=metrics,
                status=status,
                status_reason=reason,
            )
            self.dirty_nodes.discard(nid)
            recomputed.append(nid)
        return recomputed

    def serialize_state(self) -> dict[str, Any]:
        """Full UI view model of the branching Scratch tree, figures, sliders, and export tray."""
        nodes_ui = []
        export_items = []
        ref_candidates = []

        for nid in self._topological_order():
            res = self.cached_results.get(nid)
            node = self.nodes[nid]
            defn = BLOCK_REGISTRY[node.block_id]
            if res and "E" in res.packet.axes:
                ref_candidates.append({"value": nid, "label": f"{defn.title} ({nid})"})

        for nid in self._topological_order():
            node = self.nodes[nid]
            defn = BLOCK_REGISTRY[node.block_id]
            res = self.cached_results.get(nid)
            cat_info = defn.to_catalog_item()

            figs_ui = []
            if res:
                for fig in res.figures:
                    checked = fig.slot_id in node.checked_figures
                    page_num = node.checked_figures.get(fig.slot_id, 1)
                    f_obj = {
                        "slot_id": fig.slot_id,
                        "title": fig.title,
                        "data_url": fig.png_data_url,
                        "checked": checked,
                        "slide_page": page_num,
                    }
                    figs_ui.append(f_obj)
                    if checked:
                        export_items.append(
                            {
                                "node_id": nid,
                                "node_title": defn.title,
                                "slot_id": fig.slot_id,
                                "title": fig.title,
                                "slide_page": page_num,
                                "data_url": fig.png_data_url,
                            }
                        )

            # Inject dynamic node_ref dropdown options
            params_schema = []
            for p_dict in cat_info["params"]:
                p_copy = dict(p_dict)
                if p_copy["kind"] == "node_ref":
                    p_copy["options"] = [{"value": "", "label": "— 不引用其他分支 —"}] + [
                        c for c in ref_candidates if c["value"] != nid
                    ]
                params_schema.append(p_copy)

            nodes_ui.append(
                {
                    "node_id": nid,
                    "parent_id": node.parent_id,
                    "block_id": node.block_id,
                    "title": defn.title,
                    "category": defn.category,
                    "category_label": cat_info["category_label"],
                    "color": cat_info["color"],
                    "tint": cat_info["tint"],
                    "is_root": defn.is_root,
                    "is_temporary": defn.is_temporary,
                    "params_schema": params_schema,
                    "params_values": to_jsonable(node.params),
                    "axes": res.packet.axes if res else [],
                    "shape": list(res.packet.data.shape) if res else [],
                    "status": res.status if res else "pending",
                    "status_reason": res.status_reason if res else "",
                    "metrics": to_jsonable(res.metrics) if res else {},
                    "figures": figs_ui,
                    "claim_check": res.packet.claim_check_summary() if res else {},
                }
            )

        return {
            "active_dataset": self.active_dataset.to_summary() if self.active_dataset else None,
            "nodes": nodes_ui,
            "export_cart": sorted(export_items, key=lambda x: (x["slide_page"], x["node_id"])),
        }

    # --- Recipe ("自动线") Save, Load & Batch Folder Execution ---

    def export_recipe_dict(self, name: str = "未命名自动线", description: str = "") -> dict[str, Any]:
        return {
            "schema": "eels-scratch-workflow-v1",
            "name": name,
            "description": description,
            "nodes": [self.nodes[nid].to_dict() for nid in self._topological_order()],
        }

    def save_recipe(self, name: str, description: str = "") -> Path:
        slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name).strip("_") or "recipe"
        data = self.export_recipe_dict(name=name, description=description)
        target = self.recipes_dir / f"{slug}.workflow.json"
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    def list_recipes(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.recipes_dir.glob("*.workflow.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append(
                    {
                        "filename": p.name,
                        "name": d.get("name", p.stem),
                        "description": d.get("description", ""),
                        "node_count": len(d.get("nodes", [])),
                    }
                )
            except Exception:
                continue
        return out

    def load_recipe_dict(self, recipe: dict[str, Any]) -> None:
        raw_nodes = recipe.get("nodes", [])
        if not raw_nodes:
            raise ValueError("自动线配置中没有节点")
        for rn in raw_nodes:
            if rn["block_id"] not in BLOCK_REGISTRY:
                raise ValueError(f"自动线包含未注册积木: {rn['block_id']}")

        self.nodes.clear()
        self.node_order.clear()
        self.cached_packets.clear()
        self.cached_results.clear()

        for rn in raw_nodes:
            node = self._create_node(
                rn["block_id"],
                parent_id=rn.get("parent_id"),
                override_params=rn.get("params", {}),
                explicit_id=rn["node_id"],
            )
            node.checked_figures = {str(k): int(v) for k, v in rn.get("checked_figures", {}).items()}

        if self.active_dataset is not None:
            self.execute_dirty()

    def run_recipe_on_dataset(self, item: PairedAcquisitionItem) -> dict[str, Any]:
        """Run the current workflow graph cleanly against `item` (used by Batch PPT accumulator)."""
        local_packets: dict[str, DataPacket] = {}
        local_results: dict[str, BlockResult] = {}
        warnings: list[str] = []

        for nid in self._topological_order():
            node = self.nodes[nid]
            defn = BLOCK_REGISTRY[node.block_id]
            parent_pkt = local_packets.get(node.parent_id) if node.parent_id else None
            if not defn.is_root:
                ok, reason = defn.check_compatibility(parent_pkt)
                if not ok:
                    warnings.append(f"跳过不兼容分支节点 [{defn.title}]: {reason}")
                    continue
            ctx = {"paired_item": item, "node_packets": local_packets}
            out_pkt = defn.compute_fn(parent_pkt, node.params, ctx)
            local_packets[nid] = out_pkt
            figs, metrics, status, reason = defn.render_fn(out_pkt, node.params, ctx)
            local_results[nid] = BlockResult(
                packet=out_pkt, figures=figs, metrics=metrics, status=status, status_reason=reason
            )
            if status == "needs_review" and reason:
                warnings.append(f"[{defn.title}] {reason}")

        # Collect checked figures grouped by slide_page
        slides_map: dict[int, list[dict[str, Any]]] = {}
        for nid in self._topological_order():
            node = self.nodes[nid]
            res = local_results.get(nid)
            if not res:
                continue
            for fig in res.figures:
                if fig.slot_id in node.checked_figures:
                    page = node.checked_figures[fig.slot_id]
                    slides_map.setdefault(page, []).append(
                        {
                            "node_id": nid,
                            "block_title": BLOCK_REGISTRY[node.block_id].title,
                            "figure": fig,
                            "metrics": res.metrics,
                            "status": res.status,
                        }
                    )

        root_nid = self._topological_order()[0]
        root_pkt = local_packets[root_nid]
        return {
            "dataset": item,
            "sample_id": root_pkt.sample_id,
            "modality": root_pkt.modality,
            "slides_map": dict(sorted(slides_map.items())),
            "warnings": warnings,
            "results": local_results,
        }
