"""Build a native Pi continuation for the actual session reported by Pi, never a guessed 'latest'."""
import os
from pathlib import Path
import shlex
import re


def terminal_receipt(state, rules_args, url, *, windows=os.name == 'nt'):
    if state.get('isStreaming') or state.get('isCompacting') or state.get('pendingMessageCount'):
        raise ValueError('Pi 仍有任务，等它空闲后再交接')
    path = Path(state.get('sessionFile') or '')
    if not path.is_absolute() or path.suffix != '.jsonl' or not path.is_file() or not path.stat().st_size:
        raise ValueError('Pi 还没有可续接的会话文件；先在网页完成一轮对话')
    if not re.fullmatch(r'http://(?:127\.0\.0\.1|localhost|\[::1\]):[0-9]+', url):
        raise ValueError('接续仅支持本机工作台地址')
    args = ['--session', str(path), *rules_args]
    if any(any(ord(c) < 32 or ord(c) == 127 for c in arg) for arg in args):
        raise ValueError('路径含控制字符，无法生成可复制的终端命令')
    if windows:
        # PowerShell treats typographic quotation marks as syntax too. Never offer an unsafe paste.
        if any(any(c in arg for c in '‘’‚‛') for arg in args):
            raise ValueError('路径含 PowerShell 特殊引号，无法安全生成命令')
        command = f"$env:EELS_WORKBENCH_URL='{url}'; pi " + ' '.join("'" + arg.replace("'", "''") + "'" for arg in args)
    else:
        command = shlex.join(['env', 'EELS_WORKBENCH_URL='+url, 'pi', *args])
    return {'shell':'PowerShell' if windows else '本机 shell（WSL 服务请用同一 WSL）', 'command':command}
