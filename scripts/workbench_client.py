"""Loopback transport shared by RPC children and standalone Pi. No persisted terminal credentials."""
import json
import os
from pathlib import Path
import secrets
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, ProxyHandler, Request


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


LOCAL = build_opener(ProxyHandler({}), NoRedirect())


def worker():
    return bool(os.environ.get('EELS_WORKBENCH_KEY'))


def send(path, data=None, content_type='application/json', method=None):
    origin = os.environ.get('EELS_WORKBENCH_URL', '' if worker() else 'http://127.0.0.1:8765').rstrip('/')
    url = urlsplit(origin)
    if url.scheme != 'http' or url.hostname not in ('127.0.0.1','localhost','::1') or url.username is not None or url.path or url.query or url.fragment:
        raise ValueError('EELS_WORKBENCH_URL 必须是工作台的本机 HTTP 地址')
    headers = {'Content-Type':content_type, 'X-Workbench-Client':'terminal'}
    if worker():
        headers['X-Workbench-Key'] = os.environ['EELS_WORKBENCH_KEY']
    return LOCAL.open(Request(origin + path, method=method, data=data, headers=headers))


def request(path, payload=None, method=None):
    return send(path, json.dumps(payload).encode() if payload is not None else None, method=method)


def import_files(roles, allow_uncalibrated):
    files = {k:Path(p) for k,p in roles.items() if p}
    for role,path in files.items():
        suffixes = ('.json',) if role.endswith('_json') else ('.npy','.dm4')
        if not path.is_file() or path.suffix.lower() not in suffixes or any(c in path.name for c in '\r\n"\\'):
            raise ValueError(f'文件不存在、格式或文件名不支持：{path}')
        if role.endswith('_json') and role[:-5] not in files:
            raise ValueError(f'{role} 缺少对应数据')
    if not files or len({p.name for p in files.values()}) != len(files):
        raise ValueError('请明确指定 EELS 或 HAADF；各文件名不能重复')
    boundary = secrets.token_hex(24)
    def parts():
        for path in files.values():
            yield (f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{path.name}"\r\n'
                   'Content-Type: application/octet-stream\r\n\r\n').encode()
            with path.open('rb') as f:
                while chunk := f.read(1024*1024):
                    yield chunk
            yield b'\r\n'
        yield f'--{boundary}--\r\n'.encode()
    with send('/api/upload-files', parts(), f'multipart/form-data; boundary={boundary}') as r:
        json.load(r)
    combination = 'paired' if 'eels' in files and 'haadf' in files else 'haadf' if 'haadf' in files else 'eels'
    with request('/api/imports/apply', dict(new_root=True, combination=combination, allow_uncalibrated=allow_uncalibrated,
                                            files={k:p.name for k,p in files.items()})) as r:
        v = json.load(r)
    return {'node':v['node_id'], 'files':v['selection']['files'], 'warnings':v['selection']['warnings']}
