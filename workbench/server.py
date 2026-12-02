"""FastAPI Web Server for the STEM-EELS Scratch Block Tree Workbench."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .block_spec import (
    BLOCK_CATEGORIES,
    BLOCK_REGISTRY,
    register_block,
    validate_and_load_custom_block,
)
from .blocks import load_builtin_blocks
from .demo_data import ensure_demo_datasets
from .engine import WorkbenchEngine
from .exporter import (
    build_accumulated_pptx,
    build_delivery_zip,
    build_interactive_html_report,
)
from .kernels.npy_io import scan_synchronized_directory
from .import_data import available_files, item_from_selection, read_imports, remember_import, resolve_import
from .workflow_export import build_workflow_exports
from .pi_bridge import (
    compose_workflow_for_goal,
    detect_pi_environment,
    generate_scratch_block_template,
    load_persisted_custom_blocks,
    promote_block_to_official,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "sample_data"
STATIC_DIR = ROOT_DIR / "static"

load_builtin_blocks()
load_persisted_custom_blocks(ROOT_DIR)
ensure_demo_datasets(DATA_DIR)

engine = WorkbenchEngine(ROOT_DIR)
_initial_items = scan_synchronized_directory(DATA_DIR) + read_imports(DATA_DIR)
engine.register_datasets(_initial_items)
# Startup only catalogs names. Never load the first experimental acquisition or
# manufacture a demo workflow before the owner explicitly selects/imports data.


app = FastAPI(title="STEM-EELS Scratch Workbench", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- Request Models ---

class DatasetSelectReq(BaseModel):
    group_key: str
    node_id: str | None = None
    directory: str | None = None


class AddRootReq(BaseModel):
    block_id: str = "ingest_synchronized"
    group_key: str | None = None
    directory: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class ImportSelectionReq(BaseModel):
    combination: str = "paired"
    file_format: str = "npy"
    anchor: str = ""
    anchor_role: str = ""
    files: dict[str, str] = Field(default_factory=dict)
    allow_uncalibrated: bool = False
    node_id: str | None = None
    new_root: bool = False
    dm4_dataset: int = Field(default=0, ge=0, strict=True)
    haadf_dm4_dataset: int = Field(default=0, ge=0, strict=True)


class ClearWorkflowReq(BaseModel):
    confirm: bool = False


class AddEndpointReq(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class AddNodeReq(BaseModel):
    parent_id: str
    block_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class InsertNodeReq(AddNodeReq):
    child_id: str
    edge_kind: str = "parent"


class UpdateParamsReq(BaseModel):
    params: dict[str, Any]


class ToggleCheckReq(BaseModel):
    slot_id: str
    checked: bool
    slide_page: int = 1


class SaveRecipeReq(BaseModel):
    name: str
    description: str = ""


class LoadRecipeReq(BaseModel):
    filename: str | None = None
    recipe: dict[str, Any] | None = None


class ForgeBlockReq(BaseModel):
    parent_id: str
    prompt: str


class DryRunBlockReq(BaseModel):
    parent_id: str
    code: str
    attach_to_tree: bool = False


class PromoteBlockReq(BaseModel):
    parent_id: str
    code: str
    title: str
    category: str = "spectral"
    attach_to_tree: bool = True


class AgentComposeReq(BaseModel):
    goal: str


# --- Routes ---

def dataset_catalog(directory=None):
    items = {item.group_key: item for item in scan_synchronized_directory(directory or DATA_DIR)}
    if directory is None:
        items.update({item.group_key: item for item in read_imports(DATA_DIR)})
        items.update(engine.datasets)
    return list(items.values())


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/bootstrap")
def api_bootstrap(directory: str | None = None) -> dict[str, Any]:
    target_dir = Path(directory) if directory else DATA_DIR
    datasets = dataset_catalog(directory)
    return {
        "data_dir": str(target_dir),
        "datasets": [d.to_summary() for d in datasets],
        "categories": BLOCK_CATEGORIES,
        "recipes": engine.list_recipes(),
        "pi_env": detect_pi_environment(),
        "state": engine.serialize_state(),
    }


@app.post("/api/select-dataset")
def api_select_dataset(req: DatasetSelectReq) -> dict[str, Any]:
    target_dir = Path(req.directory) if req.directory else DATA_DIR
    datasets = dataset_catalog(req.directory)
    match = next((d for d in datasets if d.group_key == req.group_key), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"未找到数据集: {req.group_key}")
    try:
        if req.node_id:
            engine.set_root_dataset(req.node_id, match)
        else:
            engine.set_dataset(match)  # legacy global dataset-switch API
        return {"state": engine.serialize_state()}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _same_file_bytes(first, second):
    with Path(first).open("rb") as left, Path(second).open("rb") as right:
        while True:
            a, b = left.read(1024 * 1024), right.read(1024 * 1024)
            if a != b:
                return False
            if not a:
                return True


@app.post("/api/upload-files")
async def api_upload_files(files: list[UploadFile] = File(...), stage: bool = Form(True)) -> dict[str, Any]:
    saved = []
    for f in files:
        fname = Path(f.filename or "").name
        if not fname or Path(fname).suffix.lower() not in (".npy", ".json", ".dm4"):
            continue
        dest = DATA_DIR / fname
        if dest.is_symlink():
            raise HTTPException(status_code=409, detail=f"上传目标是符号链接，不读取或覆盖: {fname}")
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=DATA_DIR, prefix=".upload-", suffix=".tmp", delete=False) as stream:
                temp_path = Path(stream.name)
                while chunk := await f.read(1024 * 1024):
                    stream.write(chunk)
            try:
                # Atomic publish without replacement, including concurrent uploads.
                os.link(temp_path, dest)
            except FileExistsError:
                if dest.is_symlink() or not dest.is_file() or not _same_file_bytes(temp_path, dest):
                    raise HTTPException(status_code=409, detail=f"同名文件内容不同，未覆盖: {fname}；本批此前已导入: {saved}")
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"上传失败: {fname}: {exc}；本批已暂存: {saved}") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        saved.append(fname)
    datasets = scan_synchronized_directory(DATA_DIR)
    engine.register_datasets(datasets)
    # The legacy stage argument remains accepted, but uploading never implicitly
    # reads an acquisition or manufactures a processing tree.
    return {"saved": saved, "staged": True, "available": available_files(DATA_DIR),
            "datasets": [d.to_summary() for d in dataset_catalog()], "state": engine.serialize_state()}


@app.post("/api/imports/resolve")
def api_resolve_import(req: ImportSelectionReq) -> dict[str, Any]:
    try:
        return resolve_import(DATA_DIR, **req.model_dump(exclude={"node_id", "new_root", "dm4_dataset", "haadf_dm4_dataset"}))
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imports/apply")
def api_apply_import(req: ImportSelectionReq) -> dict[str, Any]:
    try:
        selection = resolve_import(DATA_DIR, **req.model_dump(exclude={"node_id", "new_root", "dm4_dataset", "haadf_dm4_dataset"}))
        item = item_from_selection(DATA_DIR, selection)
        indices = {"dm4_dataset": req.dm4_dataset, "haadf_dm4_dataset": req.haadf_dm4_dataset}
        with engine._transaction():
            engine.register_datasets([item])
            if req.new_root or not engine.nodes:
                node = engine.add_root_block("ingest_synchronized", item, indices)
            else:
                node_id = req.node_id or next((n.node_id for n in engine.nodes.values()
                                              if BLOCK_REGISTRY[n.block_id].is_root), None)
                if not node_id:
                    raise ValueError("请选择导入起点，或选择新建起点")
                engine.nodes[node_id].params.update(indices)
                engine.set_root_dataset(node_id, item)
                node = engine.nodes[node_id]
            remember_import(DATA_DIR, item)
        return {"state": engine.serialize_state(), "node_id": node.node_id, "selection": selection,
                "datasets": [d.to_summary() for d in dataset_catalog()]}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/workflow/clear")
def api_clear_workflow(req: ClearWorkflowReq) -> dict[str, Any]:
    if not req.confirm:
        raise HTTPException(status_code=400, detail="清空积木树需要明确确认")
    engine.clear_workflow()
    return {"state": engine.serialize_state()}


@app.get("/api/root-catalog")
def api_root_catalog() -> dict[str, Any]:
    return {"blocks": [block.to_catalog_item() for block in BLOCK_REGISTRY.values() if block.is_root]}


@app.post("/api/roots")
def api_add_root(req: AddRootReq) -> dict[str, Any]:
    try:
        items = dataset_catalog(req.directory)
        item = next((d for d in items if d.group_key == req.group_key), None) if req.group_key else engine.active_dataset
        if item is None:
            raise ValueError("请先上传或选择待导入的数据集")
        node = engine.add_root_block(req.block_id, item, req.params)
        return {"added_node_id": node.node_id, "state": engine.serialize_state()}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/endpoints")
def api_add_endpoint(req: AddEndpointReq) -> dict[str, Any]:
    try:
        node = engine.add_endpoint(req.params)
        return {"added_node_id": node.node_id, "state": engine.serialize_state()}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/catalog/{parent_id}")
def api_catalog_for_node(parent_id: str) -> dict[str, Any]:
    if parent_id not in engine.nodes:
        raise HTTPException(status_code=404, detail="父节点不存在")
    pkt = engine.cached_packets.get(parent_id)
    items = [
        defn.to_catalog_item(pkt)
        for defn in BLOCK_REGISTRY.values()
        if not defn.is_root and defn.block_id not in ("partition_area", "export_sink") and engine.nodes[parent_id].block_id != "export_sink"
    ]
    return {
        "parent_id": parent_id,
        "upstream_axes": pkt.axes if pkt else [],
        "upstream_claim_check": pkt.claim_check_summary() if pkt else {},
        "blocks": items,
    }


@app.post("/api/nodes")
def api_add_node(req: AddNodeReq) -> dict[str, Any]:
    try:
        node = engine.add_child_block(req.parent_id, req.block_id, req.params or None)
        return {"added_node_id": node.node_id, "state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/edges/insert")
def api_insert_node(req: InsertNodeReq) -> dict[str, Any]:
    try:
        node = engine.insert_on_edge(req.parent_id, req.child_id, req.block_id, req.params or None, req.edge_kind)
        return {"added_node_id": node.node_id, "state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/nodes/{node_id}/params")
def api_update_params(node_id: str, req: UpdateParamsReq) -> dict[str, Any]:
    try:
        update_info = engine.update_node_params(node_id, req.params)
        return {"update": update_info, "state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nodes/{node_id}/spectrum")
def api_spectrum_preview(node_id: str, indices: dict[str, Any]) -> dict[str, Any]:
    try:
        if "indices" in indices or "primary_windows" in indices:
            if set(indices) - {"indices", "primary_windows"}:
                raise ValueError("临时预览仅接受位置和主拟合区间")
            return engine.spectrum_preview(node_id, indices.get("indices", {}), indices.get("primary_windows"))
        return engine.spectrum_preview(node_id, indices)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="节点或上游数据不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nodes/{node_id}/check-figure")
def api_check_figure(node_id: str, req: ToggleCheckReq) -> dict[str, Any]:
    try:
        engine.toggle_figure_check(node_id, req.slot_id, req.checked, req.slide_page)
        return {"state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/nodes/{node_id}")
def api_delete_node(node_id: str) -> dict[str, Any]:
    try:
        engine.delete_subtree(node_id)
        return {"state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/reset-tree")
def api_reset_tree() -> dict[str, Any]:
    engine.reset_to_default_seed()
    return {"state": engine.serialize_state()}


# --- Recipes ("自动线") ---

@app.post("/api/recipes/save")
def api_save_recipe(req: SaveRecipeReq) -> dict[str, Any]:
    path = engine.save_recipe(req.name, req.description)
    return {"saved": path.name, "recipes": engine.list_recipes()}


@app.post("/api/recipes/load")
def api_load_recipe(req: LoadRecipeReq) -> dict[str, Any]:
    try:
        if req.recipe:
            data = req.recipe
        elif req.filename:
            p = (ROOT_DIR / "recipes" / Path(req.filename).name).resolve()
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            raise ValueError("需指定自动线文件名或 JSON")
        engine.load_recipe_dict(data)
        return {"state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Pi Agent Integration: Block Smithing & Workflow Composition ---

@app.post("/api/agent/forge-template")
def api_forge_template(req: ForgeBlockReq) -> dict[str, Any]:
    pkt = engine.cached_packets.get(req.parent_id)
    if pkt is None:
        raise HTTPException(status_code=400, detail="请先选定一个已计算的上游节点")
    summary = pkt.claim_check_summary()
    code = generate_scratch_block_template(req.prompt, summary)
    return {"code": code, "claim_check_sent_to_agent": summary}


@app.post("/api/agent/verify-temp-block")
def api_verify_temp_block(req: DryRunBlockReq) -> dict[str, Any]:
    pkt = engine.cached_packets.get(req.parent_id)
    if pkt is None:
        raise HTTPException(status_code=400, detail="父节点无有效数据包")
    try:
        defn, res, hardcoded = validate_and_load_custom_block(req.code, pkt, is_temporary=True)
        register_block(defn)
        added_id = None
        if req.attach_to_tree:
            node = engine.add_child_block(req.parent_id, defn.block_id)
            added_id = node.node_id
        return {
            "verified": True,
            "block_id": defn.block_id,
            "title": defn.title,
            "metrics": res.metrics,
            "preview_data_url": res.figures[0].png_data_url if res.figures else "",
            "hardcoded_warnings": hardcoded,
            "added_node_id": added_id,
            "state": engine.serialize_state(),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"沙盒契约自检未通过: {exc}") from exc


@app.post("/api/agent/promote-block")
def api_promote_block(req: PromoteBlockReq) -> dict[str, Any]:
    pkt = engine.cached_packets.get(req.parent_id)
    if pkt is None:
        raise HTTPException(status_code=400, detail="父节点无有效数据包")
    try:
        info = promote_block_to_official(ROOT_DIR, req.code, pkt, req.title, req.category)
        if req.attach_to_tree:
            engine.add_child_block(req.parent_id, info["promoted_block_id"])
        return {"promoted": info, "state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"转正校验失败: {exc}") from exc


@app.post("/api/agent/compose-workflow")
def api_agent_compose(req: AgentComposeReq) -> dict[str, Any]:
    modality = engine.active_dataset.modality if engine.active_dataset else "EELS"
    recipe = compose_workflow_for_goal(req.goal, active_modality=modality)
    engine.load_recipe_dict(recipe)
    return {"recipe": recipe, "state": engine.serialize_state()}


# --- Export Endpoints (Single & Batch Folder Accumulated PPTX / HTML / SVG ZIP) ---

def _collect_runs(batch_same_modality: bool = False) -> list[dict[str, Any]]:
    if engine.active_dataset is None:
        raise HTTPException(status_code=400, detail="当前未加载数据集")
    if not batch_same_modality:
        return [engine.run_recipe_on_dataset(engine.active_dataset)]

    all_items = scan_synchronized_directory(DATA_DIR)
    matched = [it for it in all_items if it.modality == engine.active_dataset.modality]
    return [engine.run_recipe_on_dataset(it) for it in matched]


@app.post("/api/play")
def api_play() -> Response:
    try:
        content = build_workflow_exports(engine, scan_synchronized_directory(DATA_DIR))
        return Response(content=content, media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="EELS_Outputs.zip"'})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/export/pptx")
def api_export_pptx(batch: bool = False, name: str = "STEM-EELS 自动线") -> Response:
    runs = _collect_runs(batch_same_modality=batch)
    if not any(r["slides_map"] for r in runs):
        raise HTTPException(status_code=400, detail="请至少在节点卡片上勾选 (☑) 一张需要导出的图件")
    pptx_bytes = build_accumulated_pptx(runs, workflow_name=name)
    fname = "Batch_Accumulated_Slides.pptx" if batch else f"{engine.active_dataset.group_key}_Slides.pptx"
    return Response(
        content=pptx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/export/html")
def api_export_html(batch: bool = False, name: str = "STEM-EELS 自动线") -> Response:
    runs = _collect_runs(batch_same_modality=batch)
    recipe = engine.export_recipe_dict(name=name)
    html_str = build_interactive_html_report(runs, recipe_dict=recipe)
    fname = "Batch_Interactive_Report.html" if batch else f"{engine.active_dataset.group_key}_Report.html"
    return Response(
        content=html_str.encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.get("/api/export/bundle-zip")
def api_export_zip(batch: bool = False, name: str = "STEM-EELS 自动线") -> Response:
    runs = _collect_runs(batch_same_modality=batch)
    if not any(r["slides_map"] for r in runs):
        raise HTTPException(status_code=400, detail="请至少勾选 (☑) 一张图后再导出")
    recipe = engine.export_recipe_dict(name=name)
    zip_bytes = build_delivery_zip(runs, recipe_dict=recipe)
    fname = "Batch_EELS_Delivery.zip" if batch else f"{engine.active_dataset.group_key}_Delivery.zip"
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )
