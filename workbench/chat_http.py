"""Loopback-only Pi RPC controls and coordination with ordinary local engine clients."""
from contextlib import nullcontext
from pathlib import Path
import secrets

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StrictBool, StrictStr

from .backend_job import run_job
from .browser_launch import ROUTE as LAUNCH_ROUTE, mount_login
from .block_spec import BLOCK_REGISTRY
from .blocks import catalog_blocks
from .chat_paths import projects
from .experience import LIMIT, read_guide, update_guide
from .fit_jobs import FitCancelled
from .pi_chat import PiChat


class Folder(BaseModel):
    folder: str = Field(max_length=4096)
    resumable: StrictBool = False


class BackendJob(BaseModel):
    job_file: str = Field(min_length=1, max_length=4096)


class Prompt(BaseModel):
    message: str = Field(min_length=1, max_length=16000)


class GuideEdit(BaseModel):
    revision: str = Field(min_length=64, max_length=64)
    text: str = Field(max_length=LIMIT)


class GuideRule(BaseModel):
    revision: str = Field(min_length=64, max_length=64)
    scene: str = Field(min_length=1, max_length=40)
    note: str = Field(min_length=1, max_length=120)


class DialogReply(BaseModel):
    id: str
    value: StrictStr | StrictBool | None = None


def mount_chat(app, engine, url, access_key, *, launch_ticket=None):
    """The launcher supplies a fresh browser key and a fixed, local origin (never a Host-derived URL)."""
    if launch_ticket:
        mount_login(app, launch_ticket, access_key)
    chat = PiChat()
    router = APIRouter(prefix='/api/pi')
    manual_writes = 0
    terminal_writes = 0
    publication = 0

    def matches(value, key):
        return bool(key and value and secrets.compare_digest(value.encode(), key.encode()))

    @app.middleware('http')
    async def local_control(request, call_next):
        nonlocal manual_writes, terminal_writes, publication
        route = request.url.path
        # A top-level form POST from the private file may have opaque Origin: null.
        # Relax only that origin check on this one ticket-validated route.
        file_entry = launch_ticket and route == LAUNCH_ROUTE and request.method == 'POST' and request.headers.get('origin') == 'null'
        if (request.headers.get('host') != url.split('://', 1)[1] or
                (request.headers.get('origin', url) != url and not file_entry) or
                not request.client or request.client.host not in ('127.0.0.1', '::1')):
            return JSONResponse({'detail':'Pi 模式只接受启动地址的本机请求'}, 403)
        key = request.headers.get('x-workbench-key')
        worker = matches(key, chat.worker_key)
        # Scheduling hint only: a native CLI has the same engine rights as a manual editor, never RPC rights.
        terminal = not key and request.headers.get('x-workbench-client') == 'terminal'
        mutation = (route.startswith('/api/') and not route.startswith('/api/pi/') and
                    request.method not in ('GET','HEAD','OPTIONS'))
        if route.startswith('/api/pi/') and not (matches(key, access_key) or (worker and route in ('/api/pi/blocks', '/api/pi/process', '/api/pi/context', '/api/pi/experience/read', '/api/pi/experience/remember'))):
            return JSONResponse({'detail':'请在启动器打开的本机浏览器中使用 Pi 对话'}, 403)
        job = None
        with chat.lock:
            if mutation:
                if worker:
                    if chat.phase != 'working' or (chat.playback or {}).get('status') == 'working':
                        return JSONResponse({'detail':'该轮 Pi 任务已结束或正在停止'}, 409)
                    chat.active_requests += 1
                    job = chat.job
                elif chat.busy or key or terminal_writes or (terminal and manual_writes):
                    return JSONResponse({'detail':'Pi 正在控制工作台；请先停止'}, 409)
                else:
                    manual_writes += 1
                    terminal_writes += int(terminal)
        try:
            with job.computing() if job else nullcontext():
                response = await call_next(request)
            response.headers['X-Frame-Options'] = 'DENY'
            response.headers['Referrer-Policy'] = 'no-referrer'
            return response
        except FitCancelled:
            return JSONResponse({'detail':'已停止'}, 409)
        finally:
            if mutation:
                with chat.lock:
                    if worker:
                        chat.active_requests -= 1
                        publication += 1
                    else:
                        manual_writes -= 1
                        if terminal:
                            terminal_writes -= 1
                            publication += 1

    def action(fn, *args):
        try:
            fn(*args)
        except (ValueError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return chat.snapshot()

    def guide_call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, OSError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @router.get('/experience/read')
    def get_experience():
        return guide_call(read_guide)

    @router.post('/experience/edit')
    def edit_experience(req: GuideEdit):
        with chat.lock:
            if chat.busy:
                raise HTTPException(409, '等当前任务结束后再编辑经验')
            return guide_call(update_guide, req.revision, text=req.text)

    @router.post('/experience/remember')
    def remember_experience(req: GuideRule, request: Request):
        with chat.lock:
            if not matches(request.headers.get('x-workbench-key'), chat.worker_key) or chat.phase != 'working':
                raise HTTPException(409, '只能在当前 Pi 任务中记录经验')
            saved = guide_call(update_guide, req.revision, scene=req.scene, note=req.note)
            return {'revision': saved['revision'], 'changed': saved['revision'] != req.revision}

    @router.get('/projects')
    def list_projects():
        return {'projects': projects()}

    @router.get('/state')
    def state():
        with chat.lock:
            return {**chat.snapshot(), 'busy': chat.busy or bool(terminal_writes), 'terminal_writing': bool(terminal_writes),
                    'progress': engine.progress, 'publication': publication,
                    'publishing': bool(chat.active_requests)}

    @app.get('/api/workflow/context')
    def engine_context(block: str | None = None, node: str | None = None):
        with engine._lock:
            if node is not None:
                if node not in engine.nodes:
                    raise HTTPException(404, '没有该节点')
                return {'node': node, 'summary': engine.claim_check(node), **engine.parameter_context(node)}
            if block is not None:
                b = BLOCK_REGISTRY.get(block)
                if not b:
                    raise HTTPException(404, '没有该积木')
                return {'id': block, 'summary': b.summary, 'output': b.produces_desc,
                        'all_axes': b.requires_all_axes, 'any_axes': b.requires_any_axes,
                        'haadf': b.requires_haadf, 'min_spatial_dims': b.requires_min_spatial_dims,
                        'params': [p.to_dict() for p in b.params]}
            return {'recipe': engine.export_recipe_dict(), 'blocks': {b.block_id:b.summary for b in catalog_blocks()}}

    @router.get('/blocks')
    def blocks(block: str | None = None):
        if block is None:
            return {b.block_id:b.summary for b in catalog_blocks()}
        if block not in BLOCK_REGISTRY:
            raise HTTPException(404, '没有该积木')
        return BLOCK_REGISTRY[block].to_catalog_item()

    @router.get('/context')
    def context(block: str | None = None, node: str | None = None):
        result = engine_context(block, node)
        if block is None and node is None:
            result['experience'] = guide_call(read_guide)
        return result

    @router.post('/process')
    def process(req: BackendJob, request: Request):
        # This can open local paths: restricted to the live, trusted Pi worker, NOT manual clients.
        key = request.headers.get('x-workbench-key')
        with chat.lock:
            if not matches(key, chat.worker_key):
                raise HTTPException(403, '仅当前 Pi 工作进程可提交本机任务')
            if chat.phase != 'working' or chat.active_requests:
                raise HTTPException(409, '任务已结束或仍有计算运行')
            path = Path(req.job_file)
            if not path.is_absolute():
                raise HTTPException(400, '需要任务文件的绝对路径')
            job = chat.job
            chat.active_requests += 1
            chat.playback = {'status':'working', 'steps':[], 'total_started':0}

        def publish(status, step=None):
            with chat.lock:
                if chat.job is job and matches(key, chat.worker_key):
                    last = chat.playback
                    chat.playback = {'status':status, 'steps':(last['steps']+[step])[-80:] if step else last['steps'],
                                     'total_started':last['total_started']+int(step is not None)}
        try:
            with job.computing():
                result = run_job(path, lambda nid,title: publish('working', {'node':nid,'title':title}))
            publish('done')
            return result
        except FitCancelled:
            publish('stopped')
            raise HTTPException(409, '后端任务已停止') from None
        except (TypeError, ValueError, KeyError, OSError) as exc:
            publish('failed')
            raise HTTPException(400, str(exc)) from exc
        finally:
            with chat.lock:
                chat.active_requests -= 1
                if (chat.playback or {}).get('status') == 'working':
                    publish('failed')

    @router.post('/open')
    def open_chat(req: Folder):
        return action(chat.open, req.folder, url, req.resumable)

    @router.post('/handoff')
    def handoff():
        return action(chat.handoff)

    @router.post('/message')
    def prompt(req: Prompt):
        with chat.lock:
            if manual_writes:
                raise HTTPException(409, '手动操作尚未完成，请稍后再发送')
            return action(chat.prompt, req.message)

    @router.post('/stop')
    def stop():
        return action(chat.stop)

    @router.post('/reply')
    def reply(req: DialogReply):
        return action(chat.reply, req.id, req.value)

    @router.post('/close')
    def close():
        return action(chat.close)

    @router.post('/end-stalled')
    def end_stalled():
        return action(chat.end_stalled)

    app.include_router(router)
    app.state.pi_chat = chat
    return chat
