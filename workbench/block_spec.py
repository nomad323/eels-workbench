"""Block definitions, registry and named-axis compatibility."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable

from .packet import DataPacket, ValueStats
from .plotting import RenderedFigure


# Scratch block categories; IDs are independent of category labels and recipe node IDs.
BLOCK_CATEGORIES: dict[str, dict[str, str]] = {
    "output": {"label": "终点", "color": "#475569", "tint": "#F1F5F9"},
    "ingest": {"label": "导入与标定", "color": "#1E40AF", "tint": "#EFF6FF"},
    "geometry": {"label": "图像处理", "group": "image", "color": "#9A3412", "tint": "#FFF7ED"},
    "integrate": {"label": "图像处理", "group": "image", "color": "#166534", "tint": "#F0FDF4"},
    "partition": {"label": "图像处理", "group": "image", "color": "#B45309", "tint": "#FFFBEB"},
    "spectral": {"label": "背底扣除", "group": "background", "section": "远端", "color": "#0F766E", "tint": "#F0FDFA"},
    "zlp": {"label": "背底扣除", "group": "background", "section": "零峰", "color": "#7C3AED", "tint": "#F5F3FF"},
    "physics": {"label": "物理量计算", "color": "#0369A1", "tint": "#F0F9FF"},
    "advisor": {"label": "AI 直觉参谋", "color": "#854D0E", "tint": "#FEFCE8"},
}


@dataclass
class ParamSpec:
    """Declarative UI control specification on a Scratch block card."""
    name: str
    label: str
    kind: str = "slider"  # slider | number | select | text | windows | dataset | checkbox | node_refs | axes | multiselect | figure_refs | hidden
    tier: str = "heavy"   # "heavy" (recomputes packet & marks downstream dirty) | "light" (view-only on cached packet!)
    default: Any = 0.0
    min_val: float | None = None
    max_val: float | None = None
    step: float | None = None
    options: list[dict[str, str]] = field(default_factory=list)
    description: str = ""
    advanced: bool = False  # collapsed policy/solver controls, still explicit recipe parameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "kind": self.kind,
            "tier": self.tier,
            "default": self.default,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "step": self.step,
            "options": self.options,
            "description": self.description,
            "advanced": self.advanced,
        }


@dataclass
class BlockResult:
    packet: DataPacket
    figures: list[RenderedFigure] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"  # "ok" | "needs_review" (yellow light for low-confidence AI intuition or uncalibrated ROI)
    status_reason: str = ""
    value_stats: ValueStats | None = None  # optional fused reduction for this result's packet only
    raw_input: DataPacket | None = None  # only for linked fits: original data/coords, never reconstructed from residuals
    line_guides: dict | None = None  # detached source planes for manual EELS image editors


@dataclass
class BlockDefinition:
    block_id: str
    title: str
    category: str  # key in BLOCK_CATEGORIES
    summary: str
    params: list[ParamSpec]
    # Scratch snap compatibility rules:
    is_root: bool = False
    requires_any_axes: list[str] = field(default_factory=list)
    requires_all_axes: list[str] = field(default_factory=list)
    requires_min_spatial_dims: int = 0
    requires_haadf: bool = False
    produces_desc: str = ""
    is_temporary: bool = False
    source_file: str | None = None

    # Execution hooks:
    # compute_fn(input_packet, heavy_params, context) -> DataPacket
    # render_fn(computed_packet, all_params, context) -> (list[RenderedFigure], dict[str, Any], status, reason)
    compute_fn: Callable[..., DataPacket] | None = None
    render_fn: Callable[..., tuple[list[RenderedFigure], dict[str, Any], str, str]] | None = None

    # Opt in only for blocks which cast/accumulate at their numerical boundary.
    # Existing/custom blocks continue to receive float64 data and HAADF.
    native_input: bool = False
    # Reviewed Align blocks may retain a float32 main result after float64 interpolation.
    preserve_float32_output: bool = False
    show_local_eels: bool = True  # disable only when authored diagnostics replace the default output viewer

    source_digest: str | None = None  # installed temporary source version; not a trust decision

    def default_params(self) -> dict[str, Any]:
        from copy import deepcopy
        return {p.name: deepcopy(p.default) for p in self.params}

    def check_compatibility(self, packet: DataPacket | None) -> tuple[bool, str]:
        if self.is_root:
            if packet is None:
                return True, "入口积木"
            return False, "入口积木只能位于整条工作流起点"
        if packet is None:
            return False, "需要先有上游数据包"
        if packet.meta.get("source_role") == "alignment_reference" and self.category in ("zlp", "spectral", "physics", "advisor"):
            return False, "零峰绑定只用于能量对齐；不能作为背景拟合/物理量输入"
        for req_ax in self.requires_all_axes:
            if req_ax not in packet.axes:
                return False, f"需要包含轴 [{req_ax}]，当前轴为 {packet.axes}"
        if self.requires_any_axes:
            if not any(ax in packet.axes for ax in self.requires_any_axes):
                return False, f"需要至少一个轴属于 {self.requires_any_axes}，当前为 {packet.axes}"
        if self.requires_min_spatial_dims > 0:
            if len(packet.spatial_axes) < self.requires_min_spatial_dims:
                return False, f"需要至少 {self.requires_min_spatial_dims} 个空间/动量维，当前仅剩 {packet.axes}"
        if self.requires_haadf and packet.haadf is None:
            return False, "需要包含同谱配对的 HAADF 图像"
        return True, "可拼接"

    def to_catalog_item(self, upstream_packet: DataPacket | None = None) -> dict[str, Any]:
        ok, reason = self.check_compatibility(upstream_packet) if upstream_packet is not None else (self.is_root, "")
        cat_meta = BLOCK_CATEGORIES.get(self.category, BLOCK_CATEGORIES["spectral"])
        return {
            "block_id": self.block_id,
            "title": self.title,
            "category": self.category,
            "category_label": cat_meta["label"],
            "category_group": cat_meta.get("group", self.category),
            "category_section": cat_meta.get("section", ""),
            "color": cat_meta["color"],
            "tint": cat_meta["tint"],
            "summary": self.summary,
            "produces_desc": self.produces_desc,
            "is_root": self.is_root,
            "is_temporary": self.is_temporary,
            "compatible": ok,
            "compatibility_reason": reason,
            "params": [p.to_dict() for p in self.params],
        }


BLOCK_REGISTRY: dict[str, BlockDefinition] = {}


def validate_definition(defn: BlockDefinition) -> None:
    """Reject ambiguous recipe keys before installing or dry-running a definition."""
    if not isinstance(defn.block_id, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", defn.block_id):
        raise ValueError("积木 ID 须为稳定的 ASCII 标识符")
    if defn.category not in BLOCK_CATEGORIES:
        raise ValueError(f"未知积木分类: {defn.category}")
    if not callable(defn.compute_fn) or not callable(defn.render_fn):
        raise ValueError("BLOCK_SPEC 必须绑定 compute_fn 和 render_fn")
    names = set()
    for param in defn.params:
        if not isinstance(param, ParamSpec) or not param.name or param.name in names:
            raise ValueError("参数定义无效或重名")
        if param.tier not in ("heavy", "light"):
            raise ValueError(f"未知参数层级: {param.name} / {param.tier}")
        names.add(param.name)


def register_block(defn: BlockDefinition) -> BlockDefinition:
    validate_definition(defn)
    existing = BLOCK_REGISTRY.get(defn.block_id)
    if existing is not None and existing is not defn:
        raise ValueError(f"已有同 ID 的不同积木: {defn.block_id}")
    BLOCK_REGISTRY[defn.block_id] = defn
    return defn


# Compatibility entry points for existing scripts; source execution is isolated
# from the spec layer in block_validation (itself NOT a Python security sandbox).
def validate_and_load_custom_block(code_str: str, sample_packet: DataPacket, *, is_temporary=True, source_path: Path | None = None):
    from .block_validation import validate_and_load_custom_block as verify
    return verify(code_str, sample_packet, is_temporary=is_temporary, source_path=source_path)


def inspect_hardcoded_numbers(code_str):
    from .block_validation import inspect_hardcoded_numbers as inspect
    return inspect(code_str)
