"""Out-of-band login for a local desktop. Never put a Pi credential in a URL or public page."""
from contextlib import contextmanager
from html import escape
import json
import os
from pathlib import Path
import platform
import secrets
import shutil
import subprocess
import tempfile
import webbrowser

from fastapi import Form, HTTPException
from fastapi.responses import HTMLResponse

ROUTE = '/pi-local-launch'


@contextmanager
def launch_file(origin, ticket):
    # Keep the bearer outside static/, project data and shared temp directories.
    with tempfile.TemporaryDirectory(prefix='.eels-launch-', dir=Path.home()) as d:
        path = Path(d) / 'workbench.html'
        with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'w', encoding='utf-8') as f:
            f.write(f'''<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">
<title>打开本机工作台</title><form method="post" action="{escape(origin+ROUTE, quote=True)}">
<input type="hidden" name="ticket" value="{escape(ticket, quote=True)}"><button>打开工作台</button></form>
<script>document.forms[0].submit()</script>''')
        yield path


def windows_path(path):
    if 'microsoft' in platform.release().lower() and shutil.which('wslpath'):
        try:
            return subprocess.check_output(['wslpath','-w',str(path)], text=True, timeout=3).strip()
        except (subprocess.SubprocessError, OSError):
            pass
    return None


def _installed_edge(wsl):
    if wsl:
        # Do not resolve a privileged launch file handler via the current project or PATH.
        folders = (Path('/mnt/c/Program Files (x86)'), Path('/mnt/c/Program Files'))
    elif os.name == 'nt':
        folders = (Path(os.environ[k]) for k in ('ProgramFiles(x86)', 'ProgramFiles') if k in os.environ)
    else:
        return None
    return next((p for folder in folders if (p := folder/'Microsoft/Edge/Application/msedge.exe').is_file()), None)


def open_browser(path, windows):
    try:
        if edge := _installed_edge(bool(windows)):
            args = [str(edge)]
            if profile := os.environ.get('EELS_EDGE_USER_DATA_DIR'):
                args.append('--user-data-dir=' + profile)
            # On WSL a .html file association need not be the user's Edge browser.
            subprocess.Popen([*args, windows or str(path)], cwd=edge.parent, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
        if windows and (explorer := shutil.which('explorer.exe')):
            subprocess.Popen([explorer, windows], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        if webbrowser.open(path.as_uri(), new=2):
            return
    except (OSError, webbrowser.Error):
        pass
    print('未能打开默认浏览器；请用浏览器打开终端列出的本机入口文件。', flush=True)


def mount_login(app, ticket, access_key):
    @app.post(ROUTE, include_in_schema=False, response_class=HTMLResponse)
    def login(ticket_from_file: str = Form(alias='ticket', max_length=256)):
        if not secrets.compare_digest(ticket.encode(), ticket_from_file.encode()):
            raise HTTPException(403, '本机入口已失效，请使用当前启动器生成的文件。')
        # Storage is origin (including port) scoped; localhost cookies are not port scoped.
        nonce = secrets.token_urlsafe(18)
        encoded = json.dumps(access_key).replace('<', '\\u003c')
        return HTMLResponse(f'''<!doctype html><meta charset="utf-8"><title>连接工作台</title>
<p>正在连接本机工作台。浏览器需允许此站点使用本地存储。</p>
<script nonce="{nonce}">localStorage.setItem("pi-local-key",{encoded});location.replace("/");</script>''',
                            headers={'Cache-Control':'no-store', 'Referrer-Policy':'no-referrer',
                                     'Content-Security-Policy':f"default-src 'none'; script-src 'nonce-{nonce}'; frame-ancestors 'none'; base-uri 'none'"})
