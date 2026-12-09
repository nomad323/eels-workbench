"""FastAPI Web Server for the STEM-EELS Scratch Block Tree Workbench."""
from __future__ import annotations

import json
import os
import tempfile
from time import monotonic_ns
from threading import Lock
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .block_spec import (
    BLOCK_CATEGORIES,
    BLOCK_REGISTRY,
    register_block,
    validate_and_load_custom_block,
)
from .blocks import load_builtin_blocks
from .engine import WorkbenchEngine
from .fit_jobs import FitCancelled, FitJobs
from .exporter import (
    build_accumulated_pptx,
    build_delivery_zip,
    build_interactive_html_report,
)
from .kernels.large_arrays import require_disk, temporary_parent
from .kernels.npy_io import scan_synchronized_directory
from .import_data import available_files, item_from_selection, resolve_import
from .import_queue import DirectoryImportQueue, upload_relative_path
from .workflow_export import build_workflow_exports
from .figure_data_export import build_figure_data_export, figure_image_export
from .pi_bridge import (
    compose_workflow_for_goal,
    detect_pi_environment,
    generate_scratch_block_template,
    load_persisted_custom_blocks,
    promote_block_to_official,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR: Path | None = None  # Temporary working files, only while the service is running.
UPLOAD_LOCK = Lock()
OWNED_UPLOADS = set()  # Only links this process created, never external/legacy data.
UPLOAD_TIMES = {}  # receipts for actual session-owned data uploads, not cached selections
IMPORT_QUEUE: DirectoryImportQueue | None = None
STATIC_DIR = ROOT_DIR / "static"

load_builtin_blocks()
load_persisted_custom_blocks(ROOT_DIR)

engine = WorkbenchEngine(ROOT_DIR, manual_execution=True)
fit_jobs = FitJobs()


@asynccontextmanager
async def lifespan(app):
    global DATA_DIR, IMPORT_QUEUE
    # No project data scan or import manifest. Large arrays can still use read-only mmap.
    with tempfile.TemporaryDirectory(dir=temporary_parent(), prefix="eels-workbench-session-") as directory:
        DATA_DIR = Path(directory)
        IMPORT_QUEUE = DirectoryImportQueue(DATA_DIR)
        # Starlette rolls multipart uploads over *before* entering our route.
        # Put its stdlib spools on the same disk, not a RAM-backed /tmp.
        previous_tempdir = tempfile.tempdir
        tempfile.tempdir = directory
        try:
            yield
        finally:
            tempfile.tempdir = previous_tempdir
            engine.clear_session()
            UPLOAD_TIMES.clear()
            OWNED_UPLOADS.clear()
            DATA_DIR = None
            IMPORT_QUEUE = None


app = FastAPI(title="STEM-EELS Scratch Workbench", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def no_cached_data(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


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
    file_format: str = "auto"  # Legacy hint; each signal is detected independently.
    anchor: str = ""
    anchor_role: str = ""
    files: dict[str, str] = Field(default_factory=dict)
    allow_uncalibrated: bool = True
    node_id: str | None = None
    group_id: str = ""
    new_root: bool = False
    dm4_dataset: int = Field(default=0, ge=0, strict=True)
    haadf_dm4_dataset: int = Field(default=0, ge=0, strict=True)


class ClearWorkflowReq(BaseModel):
    confirm: bool = False


class ExecutionReq(BaseModel):
    job: str | None = None
    priority: list[str] = Field(default_factory=list)


class AddEndpointReq(BaseModel):
    params: dict[str, Any] = Field(default_factory=dict)


class AddNodeReq(BaseModel):
    parent_id: str
    block_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class ReplaceNodeReq(BaseModel):
    block_id: str


class InsertNodeReq(AddNodeReq):
    child_id: str
    edge_kind: str = "parent"


class UpdateParamsReq(BaseModel):
    params: dict[str, Any]
    fit_job: str | None = None


class FitControlReq(BaseModel):
    action: Literal['pause', 'resume', 'cancel']
    sequence: int = Field(ge=1)


class ToggleCheckReq(BaseModel):
    slot_id: str
    checked: bool
    slide_page: int = 1
    target: str | None = None


class SaveRecipeReq(BaseModel):
    name: str
    description: str = ""
    overwrite: str | None = None


class RecipeFileReq(BaseModel):
    filename: str


class RenameRecipeReq(RecipeFileReq):
    name: str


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
    if directory is not None:
        raise ValueError("网站不保存或读取历史数据目录，请重新选择文件上传")
    return list(engine.datasets.values())


def batch_datasets():
    """Registered session sources at any upload depth, one per acquisition file; the active selection wins."""
    with engine._lock:
        unique = {}
        for item in (*dataset_catalog(), engine.active_dataset):
            if item is not None:
                unique[item.eels_path.resolve()] = item  # a later selection of a file keeps its first position
        return list(unique.values())


def session_directory():
    if DATA_DIR is None:
        raise HTTPException(status_code=503, detail="临时导入会话尚未启动")
    return DATA_DIR


def import_queue():
    global IMPORT_QUEUE
    directory = session_directory()
    if IMPORT_QUEUE is None or IMPORT_QUEUE.root != directory:
        IMPORT_QUEUE = DirectoryImportQueue(directory)
    return IMPORT_QUEUE


def import_selection(req):
    if req.group_id:
        group = import_queue().get(req.group_id)
        if group["selection"]["combination"] != req.combination:
            raise ValueError("缓存组与导入组合不同")
        selection = import_queue().resolve(req.group_id, req.files, allow_uncalibrated=req.allow_uncalibrated)
        return group["directory"], selection, "workbench-session-directory:" + group["relative_directory"]
    selection = resolve_import(session_directory(), **req.model_dump(exclude={"node_id", "group_id", "new_root", "dm4_dataset", "haadf_dm4_dataset"}))
    return session_directory(), selection, "workbench-session-upload"


@app.get("/", response_class=HTMLResponse)
def index_page() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/workflow/state")
def api_workflow_state():
    return {"state": engine.serialize_state()}


@app.get("/api/bootstrap")
def api_bootstrap() -> dict[str, Any]:
    return {
        "data_storage": "temporary_session",
        "import_queue": import_queue().summary(engine.active_dataset.to_summary().get("combination", "paired") if engine.active_dataset else "paired"),
        "datasets": [d.to_summary() for d in dataset_catalog()],
        "categories": BLOCK_CATEGORIES,
        "recipes": engine.list_recipes(),
        "pi_env": detect_pi_environment(),
        "state": engine.serialize_state(),
    }


@app.post("/api/select-dataset")
def api_select_dataset(req: DatasetSelectReq) -> dict[str, Any]:
    try:
        match = next((d for d in dataset_catalog(req.directory) if d.group_key == req.group_key), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"当前会话未导入数据集: {req.group_key}")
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


def reclaim_checkpoint_uploads():
    """Only private single-file spools of retired roots. Directory queue and shared inputs stay intact."""
    if not engine.source_barriers or DATA_DIR is None:
        return
    with engine._lock, UPLOAD_LOCK:
        retired, keep = {}, set()
        for node in engine.nodes.values():
            if not node.parent_id and not node.params.get('awaiting_source'):
                item = engine.datasets.get(node.params.get('dataset_key')) if node.params.get('dataset_key') else engine.active_dataset
                if item:
                    for path in (item.eels_path, item.haadf_path):
                        if node.upload_after:
                            retired[path] = node.upload_after
                        else:
                            keep.add(path)
            vacuum = engine.datasets.get(node.params.get('vacuum_dataset_key'))
            if vacuum:
                keep.update((vacuum.eels_path, vacuum.haadf_path))
        # Never unlink a payload still used by another registered acquisition (e.g. shared HAADF).
        for item in engine.datasets.values():
            if item.eels_path not in retired:
                keep.update((item.eels_path, item.haadf_path))
        for path in (retired.keys() & OWNED_UPLOADS) - keep:
            if path.parent != DATA_DIR or UPLOAD_TIMES[path] > retired[path]:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue  # E.g. a retained Windows mapping: normal session cleanup retries.
            OWNED_UPLOADS.discard(path)


async def save_uploads(files, directory, *, relative=False):
    planned = []
    for upload in files:
        name = upload.filename or ""
        try:
            path = upload_relative_path(name) if relative else Path(Path(name).name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if path.suffix.lower() in (".npy", ".json", ".dm4"):
            planned.append((upload, path))
    saved = []
    for upload, path in planned:
        dest = directory / path
        # The session owns these directories; never follow an injected symlink.
        current = directory
        try:
            for part in path.parts[:-1]:
                if current.is_symlink():
                    raise HTTPException(status_code=409, detail="上传目录是符号链接")
                current.mkdir(parents=True, exist_ok=True)
                current = current / part
            if current.is_symlink() or dest.is_symlink():
                raise HTTPException(status_code=409, detail=f"上传目标是符号链接，不读取或覆盖: {path}")
            current.mkdir(parents=True, exist_ok=True)
        except OSError as exc:  # a file already has that directory name, or the name is too long
            raise HTTPException(status_code=400, detail=f"无法创建上传目录: {path.parent.as_posix()}: {exc.strerror or exc}；本批已暂存: {saved}") from exc
        temp_path = None
        try:
            require_disk(current, getattr(upload, 'size', 0) or 0, '暂存上传文件')
            with tempfile.NamedTemporaryFile(dir=current, prefix=".upload-", suffix=".tmp", delete=False) as stream:
                temp_path = Path(stream.name)
                while chunk := await upload.read(1024 * 1024):
                    stream.write(chunk)
            with UPLOAD_LOCK:
                try:
                    os.link(temp_path, dest)
                    OWNED_UPLOADS.add(dest)
                except FileExistsError:
                    if dest.is_symlink() or not dest.is_file() or not _same_file_bytes(temp_path, dest):
                        raise HTTPException(status_code=409, detail=f"同名文件内容不同，未覆盖: {path}；本批已暂存: {saved}")
                UPLOAD_TIMES[dest] = monotonic_ns()
        except OSError as exc:
            raise HTTPException(status_code=400, detail=f"上传失败: {path}: {exc}；本批已暂存: {saved}") from exc
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
            if hasattr(upload, 'close'):
                await upload.close()  # release a multipart spool before staging the next file
        saved.append(path.as_posix())
    return saved


@app.post("/api/imports/upload-directory")
async def api_upload_directory(files: list[UploadFile] = File(...), combination: Annotated[str, Form()] = "paired"):
    if combination not in ("paired", "eels", "haadf"):
        raise HTTPException(status_code=400, detail="无效导入组合")
    cache = import_queue()
    saved = await save_uploads(files, session_directory() / "directories", relative=True)
    cache.add_directories(Path(name).parent for name in saved)
    return {"saved": saved, "temporary": True, "queue": cache.summary(combination)}


@app.get("/api/imports/queue")
def api_import_queue(combination: str = "paired"):
    try:
        return import_queue().summary(combination)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upload-files")
async def api_upload_files(files: list[UploadFile] = File(...), stage: bool = Form(True), group_id: Annotated[str, Form()] = "") -> dict[str, Any]:
    try:
        directory = import_queue().get(group_id)["directory"] if group_id else session_directory()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    saved = await save_uploads(files, directory)
    if group_id:
        import_queue().add_files(group_id, saved)
        available = import_queue().get(group_id)["selection"]["available"]
    else:
        datasets = scan_synchronized_directory(directory)
        engine.register_datasets(datasets)
        available = available_files(directory)
    # The legacy stage argument remains accepted, but uploading never implicitly
    # reads an acquisition or manufactures a processing tree.
    return {"saved": saved, "staged": True, "temporary": True, "available": available,
            "datasets": [d.to_summary() for d in dataset_catalog()], "state": engine.serialize_state()}


@app.post("/api/imports/resolve")
def api_resolve_import(req: ImportSelectionReq) -> dict[str, Any]:
    try:
        return import_selection(req)[1]
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/imports/apply")
def api_apply_import(req: ImportSelectionReq) -> dict[str, Any]:
    try:
        directory, selection, namespace = import_selection(req)
        item = item_from_selection(directory, selection, source_namespace=namespace)
        indices = {"dm4_dataset": req.dm4_dataset, "haadf_dm4_dataset": req.haadf_dm4_dataset}
        with engine._transaction():
            engine.register_datasets([item])
            uploaded = min(UPLOAD_TIMES.get(p, 0) for p in (item.eels_path, item.haadf_path) if p)
            if req.new_root or not engine.nodes:
                node = engine.add_root_block("ingest_synchronized", item, indices, apply_import=True, uploaded_at=uploaded)
            else:
                node_id = req.node_id or next((n.node_id for n in engine.nodes.values()
                                              if BLOCK_REGISTRY[n.block_id].is_root), None)
                if not node_id:
                    raise ValueError("请选择导入起点，或选择新建起点")
                engine.nodes[node_id].params.update(indices)
                engine.set_root_dataset(node_id, item, uploaded_at=uploaded)
                node = engine.nodes[node_id]
        if req.group_id:
            import_queue().mark_applied(req.group_id, item.group_key)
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
        if item is None and (req.group_key or not engine.manual_execution):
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
        if not defn.is_root and defn.block_id not in ("spatial_crop", "partition_area", "export_sink") and engine.nodes[parent_id].block_id != "export_sink"
    ]
    if engine.manual_execution and (parent_id in engine.dirty_nodes or pkt is None or pkt.meta.get("unavailable")):
        for item in items:
            item.update(compatible=False, compatibility_reason="上游待执行或不可用；可先添加，执行时校验输入")
    return {
        "parent_id": parent_id,
        "upstream_axes": pkt.axes if pkt else [],
        "upstream_claim_check": engine.claim_check(parent_id) if pkt else {},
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


@app.post("/api/nodes/{node_id}/replace")
def api_replace_node(node_id: str, req: ReplaceNodeReq) -> dict[str, Any]:
    try:
        node = engine.replace_block(node_id, req.block_id)
        return {"replaced_node_id": node.node_id, "state": engine.serialize_state()}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/workflow/progress")
def api_workflow_progress():
    return {"progress": engine.progress}


@app.put("/api/nodes/{node_id}/checkpoint")
def api_checkpoint(node_id: str, enabled: bool):
    try:
        engine.set_checkpoint(node_id, enabled)
        reclaim_checkpoint_uploads()
        return {"state": engine.serialize_state()}
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nodes/{node_id}/release")
def api_release_node(node_id: str):
    try:
        engine.release_leaf(node_id)
        return {"state": engine.serialize_state()}
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nodes/{node_id}/execute")
def api_execute_node(node_id: str, req: ExecutionReq | None = None):
    try:
        if req and req.job is not None:
            with fit_jobs.claim(node_id, req.job) as job:
                result = engine.live_execute(node_id, job)
            if 'state' in result:
                reclaim_checkpoint_uploads()
            return result
        update = engine.execute_subtree(node_id, priority=req.priority if req else ())
        reclaim_checkpoint_uploads()
        return {"update": update, "state": engine.serialize_state()}
    except FitCancelled:
        return {'cancelled': True}
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nodes/{node_id}/fit-jobs")
def reserve_fit(node_id: str):
    return {"token": fit_jobs.reserve(node_id)}


@app.post("/api/nodes/{node_id}/fit-jobs/{token}")
def control_fit(node_id: str, token: str, req: FitControlReq):
    fit_jobs.control(node_id, token, req.action, req.sequence)
    return {"ok": True}


@app.patch("/api/nodes/{node_id}/params")
def api_update_params(node_id: str, req: UpdateParamsReq) -> dict[str, Any]:
    try:
        if req.fit_job is not None:
            with fit_jobs.claim(node_id, req.fit_job) as job:
                return engine.interactive_fit(node_id, req.params, job)
        update_info = engine.update_node_params(node_id, req.params)
        return {"update": update_info, "state": engine.serialize_state()}
    except FitCancelled:
        return {"cancelled": True}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get('/api/nodes/{node_id}/geometry-editor')
def api_geometry_editor(node_id: str):
    try:
        return engine.geometry_editor(node_id)
    except (KeyError,ValueError) as exc:
        raise HTTPException(status_code=400,detail=str(exc)) from exc


@app.get('/api/nodes/{node_id}/fit-windows')
def api_initial_fit_windows(node_id: str):
    try:
        return engine.initial_fit_windows(node_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nodes/{node_id}/spectrum")
def api_spectrum_preview(node_id: str, indices: dict[str, Any]) -> dict[str, Any]:
    try:
        if any(key in indices for key in ("indices", "primary_windows", "overview_key")):
            if set(indices) - {"indices", "primary_windows", "overview_key"}:
                raise ValueError("临时预览仅接受位置、主拟合区间和总图缓存标记")
            key = indices.get("overview_key")
            if key is not None and (not isinstance(key, str) or len(key) > 64):
                raise ValueError("总图缓存标记无效")
            return engine.spectrum_preview(node_id, indices.get("indices", {}), indices.get("primary_windows"),
                                           overview_key=key if "overview_key" in indices else False)
        return engine.spectrum_preview(node_id, indices)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="节点或上游数据不存在") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/nodes/{node_id}/check-figure")
def api_check_figure(node_id: str, req: ToggleCheckReq) -> dict[str, Any]:
    try:
        engine.toggle_figure_check(node_id, req.slot_id, req.checked, req.slide_page, req.target)
        return {"state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/nodes/{node_id}")
def api_delete_node(node_id: str, keep_children: bool = False) -> dict[str, Any]:
    try:
        engine.delete_subtree(node_id, keep_children=keep_children)
        reclaim_checkpoint_uploads()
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
    try:
        path = engine.save_recipe(req.name, req.description, req.overwrite)
        return {'saved': path.name, 'recipes': engine.list_recipes()}
    except (ValueError,OSError) as exc:
        raise HTTPException(400,str(exc)) from exc


def _manage_recipe(filename, new_name=None):
    try:
        active = engine.manage_recipe(filename,new_name)
        return {'recipe_filename':active,'recipes':engine.list_recipes()}
    except (ValueError,OSError) as exc:
        raise HTTPException(400,str(exc)) from exc


@app.post('/api/recipes/rename')
def api_rename_recipe(req: RenameRecipeReq):
    return _manage_recipe(req.filename,req.name)


@app.post('/api/recipes/delete')
def api_delete_recipe(req: RecipeFileReq):
    return _manage_recipe(req.filename)


@app.get("/api/recipes/preview")
def api_preview_recipe(filename: str) -> dict[str, Any]:
    try:
        return {"nodes": engine.preview_recipe(filename)}
    except (ValueError, OSError, RecursionError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/recipes/load")
def api_load_recipe(req: LoadRecipeReq) -> dict[str, Any]:
    try:
        if req.recipe:
            engine.load_recipe_dict(req.recipe)
        elif req.filename:
            engine.load_recipe_file(req.filename)
        else:
            raise ValueError("需指定自动线文件名或 JSON")
        return {"state": engine.serialize_state()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Pi Agent Integration: Block Smithing & Workflow Composition ---

@app.post("/api/agent/forge-template")
def api_forge_template(req: ForgeBlockReq) -> dict[str, Any]:
    pkt = engine.cached_packets.get(req.parent_id)
    if pkt is None:
        raise HTTPException(status_code=400, detail="请先选定一个已计算的上游节点")
    summary = engine.claim_check(req.parent_id)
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
    try:
        engine.load_recipe_dict(recipe)  # transactional: the current workflow survives a failure
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"编排出的流程无法在当前数据上运行，已保留原流程: {exc}") from exc
    return {"recipe": recipe, "state": engine.serialize_state()}


# --- Export Endpoints (Single & Batch Folder Accumulated PPTX / HTML / SVG ZIP) ---

def _collect_runs(batch_same_modality: bool = False) -> list[dict[str, Any]]:
    if engine.manual_execution:
        raise HTTPException(status_code=400, detail='请通过 Play 在每一步导出，不能从旧结果事后打包')
    if engine.active_dataset is None:
        raise HTTPException(status_code=400, detail="当前未加载数据集")
    if not batch_same_modality:
        return [engine.run_recipe_on_dataset(engine.active_dataset, retain_results=False)]

    all_items = scan_synchronized_directory(session_directory())
    matched = [it for it in all_items if it.modality == engine.active_dataset.modality]
    return [engine.run_recipe_on_dataset(it, retain_results=False) for it in matched]


class _SessionDownload(FileResponse):
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            Path(self.path).unlink(missing_ok=True)  # also on interrupted sends


@app.patch("/api/export/settings")
def api_export_settings(settings: dict[str, str]) -> dict[str, Any]:
    try:
        engine.update_export_settings(settings)
        return {"state": engine.serialize_state()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/nodes/{node_id}/figures/{slot_id}/curve")
def api_figure_curve(node_id: str, slot_id: str):
    try:
        return engine.figure_curve_preview(node_id, slot_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="没有可调坐标的曲线图") from exc


@app.get("/api/nodes/{node_id}/figures/{slot_id}/image-size")
def api_image_size(node_id: str, slot_id: str, format: str = "png", indices: str | None = None):
    try:
        return {"bytes": len(figure_image_export(engine, node_id, slot_id, format, json.loads(indices) if indices else None))}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/nodes/{node_id}/figures/{slot_id}/export")
def api_export_figure_data(node_id: str, slot_id: str, format: str = "mat", indices: str | None = None) -> Response:
    path = None
    try:
        point = json.loads(indices) if indices is not None else None
        if format in ("png", "svg"):
            payload = figure_image_export(engine, node_id, slot_id, format, point)
            return Response(payload, media_type="image/png" if format == "png" else "image/svg+xml",
                            headers={"Content-Disposition": f'attachment; filename="EELS_Figure.{format}"'})
        with tempfile.NamedTemporaryFile(dir=session_directory(), prefix=".figure-", suffix=".tmp", delete=False) as fp:
            path = Path(fp.name)
            filename = build_figure_data_export(engine, node_id, slot_id, format, destination=fp, indices=point)
        return _SessionDownload(path, media_type="application/zip", filename=filename)
    except Exception as exc:
        if path is not None:
            path.unlink(missing_ok=True)
        code = 404 if isinstance(exc, KeyError) else 400
        raise HTTPException(status_code=code, detail=str(exc)) from exc


@app.post("/api/play")
def api_play(req: ExecutionReq | None = None) -> Response:
    priority = req.priority if req else ()
    path = None
    try:
        if engine.manual_execution:
            with engine._lock:
                if not any(n.block_id == 'export_sink' or n.checked_figures or n.checked_exports for n in engine.nodes.values()):
                    update = engine.execute_all(priority=priority)
                    reclaim_checkpoint_uploads()
                    return JSONResponse({'update': update, 'state': engine.serialize_state()})
        directory = session_directory()
        # Build the complete, validated archive before sending any headers. No
        # partial-success ZIP, whole-ZIP heap buffer, or project output file.
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.play-', suffix='.tmp', delete=False) as fp:
            path = Path(fp.name)
            build_workflow_exports(engine, batch_datasets(), destination=fp, priority=priority)
        reclaim_checkpoint_uploads()
        return _SessionDownload(path, media_type='application/zip', filename='EELS_Outputs.zip')
    except Exception as exc:
        if path is not None:
            path.unlink(missing_ok=True)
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
