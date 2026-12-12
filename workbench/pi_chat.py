"""One trusted local Pi RPC session. Optional persistence belongs to Pi, not the workbench."""
from collections import deque
from concurrent.futures import Future, TimeoutError as FutureTimeout
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
from threading import RLock, Thread
from uuid import uuid4

from .chat_paths import collect_receipts, project_folder
from .fit_jobs import FitJob
from .pi_handoff import terminal_receipt

ROOT = Path(__file__).resolve().parents[1]
RULES_ARGS = ('--append-system-prompt', str(ROOT/'docs/pi_chat_rules.md'),
              '--skill', str(ROOT/'.pi/skills/eels-block-smith/SKILL.md'))


class PiChat:
    def __init__(self):
        self.lock = RLock()
        self.process = self.folder = None
        self.phase = 'closed'
        self.resumable = False
        self.terminal = None
        self.messages = deque(maxlen=80)
        self.dialogs = {}
        self.pending = {}
        self.answer = ''
        self.playback = None
        self.active_requests = 0
        self.job = FitJob()
        self.worker_key = ''

    @property
    def busy(self):
        return self.phase in ('starting', 'working', 'stopping', 'closing', 'handoff', 'releasing') or bool(self.active_requests)

    def snapshot(self):
        with self.lock:
            return dict(phase=self.phase, busy=self.busy, folder=str(self.folder or ''),
                        messages=list(self.messages), dialog=next(iter(self.dialogs.values()), None),
                        resumable=self.resumable, terminal=self.terminal, playback=self.playback)

    def _note(self, role, text, files=()):
        self.messages.append(dict(role=role, text=text, files=list(files)))

    def _write(self, obj):
        if not self.process or self.process.poll() is not None:
            raise ValueError('Pi 会话未连接')
        try:
            self.process.stdin.write(json.dumps(obj, ensure_ascii=False).encode() + b'\n')
            self.process.stdin.flush()
        except OSError as exc:
            raise ValueError('Pi 连接已关闭') from exc

    def _command(self, kind, **fields):
        key = uuid4().hex
        self._write(dict(type=kind, id=key, **fields))
        self.pending[key] = kind
        return key

    def open(self, folder, url, resumable=False):
        folder = project_folder(folder)
        with self.lock:
            if self.phase != 'closed' or self.active_requests:
                raise ValueError('请先停止并结束原会话，再确认新项目')
            exe = shutil.which('pi')
            if not exe:
                raise ValueError('后端 PATH 中未找到 Pi CLI')
            self.worker_key = secrets.token_urlsafe(32)
            env = dict(os.environ, EELS_WORKBENCH_URL=url, EELS_WORKBENCH_KEY=self.worker_key,
                       EELS_WORKBENCH_ROOT=str(ROOT))
            args = [exe, '--mode', 'rpc', *([] if resumable else ['--no-session']), *RULES_ARGS]
            # No shell and no user prompt in argv. The chosen directory is Pi's actual cwd.
            p = subprocess.Popen(args, cwd=folder, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self.process, self.folder, self.phase, self.url = p, folder, 'starting', url
            self.resumable, self.terminal, self.playback = resumable, None, None
            self.messages.clear()
            self.answer = ''
            Thread(target=self._read, args=(p,), daemon=True).start()
            self._command('get_state')

    def prompt(self, message):
        with self.lock:
            if not message.strip() or self.phase not in ('idle', 'working') or (self.active_requests and self.phase == 'idle'):
                raise ValueError('当前无法接受指令')
            if self.phase == 'idle':
                self.job = FitJob()
                self.answer = ''
            self._command('prompt', message=message, streamingBehavior='steer')
            self._note('user', message)
            self.phase = 'working'

    def stop(self):
        with self.lock:
            if self.phase in ('working', 'starting') or (self.phase == 'idle' and self.active_requests):
                self.phase = 'stopping'
                self.job.control('cancel', 1)
                self._command('clear_queue')  # wait for acknowledgement before aborting
                for key in list(self.dialogs):
                    self.reply(key, None)

    def reply(self, key, value):
        with self.lock:
            dialog = self.dialogs.get(key)
            if not dialog:
                raise ValueError('确认请求已失效')
            method = dialog['method']
            if method == 'select' and value is not None and value not in dialog.get('options', []):
                raise ValueError('无效选项')
            if method == 'confirm' and value is not None and not isinstance(value, bool):
                raise ValueError('需要明确的是/否')
            body = {'cancelled': True} if value is None else {'confirmed' if method == 'confirm' else 'value': value}
            self._write(dict(type='extension_ui_response', id=key, **body))
            del self.dialogs[key]

    def handoff(self):
        """Release the writer before publishing the command. A failed preflight leaves web chat usable."""
        with self.lock:
            if not self.resumable or self.phase != 'idle' or self.busy or self.dialogs or self.pending:
                raise ValueError('仅空闲的可接续会话能交给终端；请先完成当前请求')
            p = self.process
            response = Future()
            key = self._command('get_state')
            self.pending[key] = response
            self.phase = 'handoff'
        try:
            try:
                record = response.result(timeout=4)
            except FutureTimeout:
                raise ValueError('Pi 未确认当前会话，未交接') from None
            if not record.get('success'):
                raise ValueError('Pi 未能读取当前会话状态')
            receipt = terminal_receipt(record.get('data') or {}, RULES_ARGS, self.url)
            with self.lock:
                if self.process is not p or self.phase != 'handoff' or self.dialogs or self.active_requests:
                    raise ValueError('会话状态已变化，未交接')
                self.phase = 'releasing'
                self.worker_key = ''
                p.stdin.close()  # orderly RPC shutdown; no competing writer and no forced kill here
            try:
                status = p.wait(timeout=8)
            except subprocess.TimeoutExpired:
                raise ValueError('Pi 尚未正常退出，不能安全交接；请检查启动终端') from None
            if status != 0:
                raise ValueError(f'Pi 非正常退出（{status}），未交接')
            with self.lock:
                if self.process is not p or self.phase != 'releasing':
                    raise ValueError('会话已关闭，未交接')
                self.process, self.phase, self.resumable = None, 'closed', False
                self.terminal = receipt
        finally:
            with self.lock:
                self.pending.pop(key, None)
                if self.process is p and self.phase == 'handoff':
                    self.phase = 'idle'
                elif self.process is p and self.phase == 'releasing':
                    self.phase = 'failed'

    def _event(self, e):
        if self.phase == 'releasing':
            return
        kind = e.get('type')
        if kind == 'response':
            cmd = self.pending.pop(e.get('id'), None)
            if not cmd:
                return
            if isinstance(cmd, Future):
                cmd.set_result(e)
                return
            if not e.get('success'):
                self._note('status', str(e.get('error', 'Pi 拒绝了请求'))[:1000])
            if cmd == 'get_state' and self.phase == 'starting':
                self.phase = 'idle' if e.get('success') else 'failed'
            elif cmd == 'clear_queue':
                self._command('abort')
            elif cmd == 'abort':
                self.phase = 'idle' if e.get('success') else 'failed'
                self._note('status', '已停止' if e.get('success') else '停止失败，请结束会话')
            elif cmd == 'prompt' and (not e.get('success') or (e.get('data') or {}).get('disposition') == 'handled'):
                # A rejected/handled steer does not end an already streaming turn.
                self._command('get_state')
            elif cmd == 'get_state' and self.phase == 'working' and e.get('success') and not e['data'].get('isStreaming') and not e['data'].get('pendingMessageCount'):
                self.phase = 'idle'
        elif kind == 'agent_start' and self.phase != 'stopping':
            self.phase = 'working'
        elif kind == 'extension_ui_request':
            if e.get('method') in ('confirm', 'select', 'input', 'editor'):
                self.dialogs[e['id']] = {k: e[k] for k in ('id','method','title','message','options','prefill','placeholder') if k in e}
                if self.phase == 'stopping':
                    self.reply(e['id'], None)
            elif e.get('method') == 'notify' and e.get('notifyType') in ('error', 'warning'):
                self._note('status', str(e.get('message', ''))[:1000])
        elif kind == 'message_end':
            m = e.get('message', {})
            if m.get('role') == 'assistant' and m.get('stopReason') in ('stop', 'length', 'error'):
                self.answer = (str(m.get('errorMessage') or 'Pi 推理失败') if m.get('stopReason') == 'error' else
                               '\n'.join(b['text'] for b in m.get('content', []) if b.get('type') == 'text'))[:16000]
        elif kind == 'agent_settled':
            if self.answer and not e.get('aborted'):
                msg, files = collect_receipts(self.answer, self.folder)
                self._note('pi', msg, files)
            self.answer = ''
            self.dialogs.clear()
            if self.phase != 'stopping':
                self.phase = 'idle'

    def _read(self, p):
        try:
            for line in p.stdout:  # binary LF framing, not Unicode splitlines
                record = json.loads(line)
                with self.lock:
                    if self.process is not p:
                        break
                    self._event(record)
        except (ValueError, OSError, TypeError, KeyError):
            pass
        finally:
            p.stdout.close()
            with self.lock:
                if self.process is p and self.phase != 'releasing':
                    self.phase = 'failed'
                    self.dialogs.clear()
                    self.job.control('cancel', 1)
                    self._note('status', 'Pi 连接已断开，请检查启动终端中的诊断，再结束会话。')

    def end_stalled(self):
        self.close(force=True, require_stopping=True)

    def close(self, force=False, *, require_stopping=False):
        with self.lock:
            if require_stopping and self.phase != 'stopping':
                raise ValueError('请先请求停止')
            if self.busy and not force:
                raise ValueError('请先停止运行并等候当前计算退出')
            self.job.control('cancel', 1)
            p, self.process = self.process, None
            self.worker_key, self.folder, self.phase = '', None, 'closing'
            self.resumable, self.terminal, self.playback = False, None, None
            self.dialogs.clear()
            self.pending.clear()
            self.messages.clear()
            self.answer = ''
        if p:
            try:
                p.stdin.close()
            except OSError:
                pass
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        with self.lock:
            self.phase = 'closed'
