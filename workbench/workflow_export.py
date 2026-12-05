"""Explicit Play execution of declarative export terminals; no project output writes."""
from __future__ import annotations

import io
import json
import zipfile

from .exporter import build_accumulated_pptx, build_interactive_html_report
from .block_spec import BLOCK_REGISTRY
from .figure_data_export import write_figure_data


def _safe_name(value):
    return "".join(c if c.isalnum() or c in "_-" else "_" for c in str(value)).strip("_") or "output"


def _terminal_selection(engine, terminal):
    if terminal.params.get("selection_mode") == "legacy":
        checked = {f"{node.node_id}::{slot}" for node in engine.nodes.values() for slot in node.checked_figures}
        return {key: set(terminal.params["formats"]) for key in terminal.params.get("figure_keys") or checked}
    selection = {}
    for node in engine.nodes.values():
        for slot in node.checked_figures.keys() | node.checked_exports.keys():
            formats = set()
            if slot in node.checked_figures:
                formats.add("pptx")
            kinds = node.checked_exports.get(slot, [])
            if "image" in kinds:
                formats.add(engine.export_settings["image_format"])
            if "data" in kinds:
                formats.add(engine.export_settings["data_format"])
            if formats:
                selection[f"{node.node_id}::{slot}"] = formats
    return selection


def _format_runs(runs, fmt):
    return [{**run, "slides_map": {page: selected for page, entries in run["slides_map"].items()
                                  if (selected := [e for e in entries if fmt in e["export_formats"]])}}
            for run in runs]


def build_workflow_exports(engine, datasets, *, destination=None, published_run=None, priority=()):
    """Freeze settings/checks; legacy explicit terminal configurations remain readable."""
    if engine.manual_execution:
        if published_run is not None:
            raise ValueError('单向流程不能事后导出；请在 Play 执行过程中导出')
        from .forward_export import deliver
        return deliver(engine, datasets, destination, priority)
    engine = engine.snapshot()
    if engine.active_dataset is None:
        raise ValueError("请先导入数据")
    terminals = [node for node in engine.nodes.values() if node.block_id == "export_sink"]
    if not terminals:
        raise ValueError("请先通过“＋ 终点”添加统一出口")
    if published_run is not None:
        for terminal in terminals:
            if terminal.node_id in published_run['skipped']:
                raise ValueError(f"终点未执行: {published_run['skipped'][terminal.node_id]}")
    selections = {node.node_id: _terminal_selection(engine, node) for node in terminals}
    if any(not values for values in selections.values()):
        raise ValueError("每个终点至少需要一项输出；请在图旁勾选图片、数据或 PPT")
    batch = any(node.params["scope"] == "batch" for node in terminals)
    if batch and not any(BLOCK_REGISTRY[n.block_id].is_root and not n.params.get("dataset_key") for n in engine.nodes.values()):
        raise ValueError("所有起点均为固定来源，无法批量重放；请改用当前样品范围，避免重复导出同一份数据")
    items = [item for item in datasets if item.modality == engine.active_dataset.modality] if batch else []
    by_key = {item.group_key: item for item in items}
    by_key[engine.active_dataset.group_key] = engine.active_dataset
    runs = {}
    for key, item in by_key.items():
        formats_by_figure = {}
        for node in terminals:
            if node.params["scope"] == "current" and key != engine.active_dataset.group_key:
                continue
            for figure_key, formats in selections[node.node_id].items():
                formats_by_figure.setdefault(figure_key, set()).update(formats)
        runs[key] = engine.run_recipe_on_dataset(item, retain_results=False, figure_formats=formats_by_figure,
                                                 published_run=published_run if item is engine.active_dataset else None)
    manifest = []
    buf = io.BytesIO() if destination is None else destination
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for node in terminals:
            selection = selections[node.node_id]
            selected_runs = []
            for key, run in runs.items():
                if node.params["scope"] == "current" and key != engine.active_dataset.group_key:
                    continue
                pages = {page: [{**entry, "export_formats": selection[f"{entry['node_id']}::{entry['figure'].slot_id}"]}
                                for entry in entries if f"{entry['node_id']}::{entry['figure'].slot_id}" in selection]
                         for page, entries in run["slides_map"].items()}
                pages = {page: entries for page, entries in pages.items() if entries}
                present = {f"{entry['node_id']}::{entry['figure'].slot_id}" for entries in pages.values() for entry in entries}
                warnings = list(run["warnings"])
                if selection.keys() - present:
                    warnings.append("当前样品缺失或暂停的图件: " + ", ".join(sorted(selection.keys() - present)))
                selected_runs.append({**run, "slides_map": pages, "warnings": warnings})
            if not any(run["slides_map"] for run in selected_runs):
                raise ValueError(f"终点 {node.node_id} 没有可用图件；请检查暂停区域或失效选择")
            name = str(node.params.get("report_name") or "EELS")
            folder = f"{_safe_name(name)}_{_safe_name(node.node_id)}"
            formats = set().union(*selection.values())
            if "pptx" in formats:
                archive.writestr(f"{folder}/slides.pptx", build_accumulated_pptx(_format_runs(selected_runs, "pptx"), workflow_name=name),
                                 compress_type=zipfile.ZIP_STORED)
            if "html" in formats:
                archive.writestr(f"{folder}/report.html", build_interactive_html_report(_format_runs(selected_runs, "html"), engine.export_recipe_dict(name=name)))
            for run in selected_runs:
                for page, entries in run["slides_map"].items():
                    for entry in entries:
                        fig, figure_formats = entry["figure"], entry["export_formats"]
                        stem = f"{folder}/{_safe_name(run['sample_id'])}/p{page}_{_safe_name(entry['node_id'])}_{_safe_name(fig.slot_id)}"
                        if "png" in figure_formats:
                            archive.writestr(f"{stem}.png", fig.png_bytes, compress_type=zipfile.ZIP_STORED)
                        if "svg" in figure_formats:
                            archive.writestr(f"{stem}.svg", fig.svg_bytes)
                        write_figure_data(archive, stem, fig, figure_formats,
                                          {**entry.get("data_context", {}), "run_warnings": run["warnings"]})
            manifest.append({"node_id": node.node_id, "folder": folder, "formats": sorted(formats), "figure_keys": sorted(selection),
                             "figure_formats": {key: sorted(values) for key, values in selection.items()},
                             "samples": [{"sample_id": run["sample_id"], "warnings": run["warnings"],
                                          "root_datasets": run.get("root_datasets", {})} for run in selected_runs]})
        archive.writestr("outputs.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("pipeline.workflow.json", json.dumps(engine.export_recipe_dict(), ensure_ascii=False, indent=2))
    return buf.getvalue() if destination is None else None
