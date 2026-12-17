#!/usr/bin/env python3
"""Run workbench backend jobs without a canvas, or explicitly edit a live workflow."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from workbench_client import import_files, request, worker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    ctx = sub.add_parser('context', help='recipe and compact block list, or one block/node')
    group = ctx.add_mutually_exclusive_group()
    group.add_argument('--block')
    group.add_argument('--node')
    run = sub.add_parser('process', help='run a job from explicit local inputs and a recipe; no canvas needed')
    run.add_argument('job', type=Path)
    sub.add_parser('blocks', help='offline catalog or full schema for one block').add_argument('block', nargs='?')
    sub.add_parser('tui', help='open native Pi in this project with the workbench rules and skill')
    sub.add_parser('experience', help='read concise user preferences and their current revision')
    rule = sub.add_parser('remember', help='merge one reusable instruction at the revision you read')
    rule.add_argument('revision')
    rule.add_argument('scene')
    rule.add_argument('note')
    params = sub.add_parser('params', help='inspect a node, or patch its declared settings in recipe units')
    params.add_argument('node')
    params.add_argument('patch', nargs='?', help='JSON object; omit to read live controls and values')
    ingest = sub.add_parser('import-files', help='stage named local files and apply as a new root (no browser)')
    for role in ('eels','eels-json','haadf','haadf-json'):
        ingest.add_argument('--'+role, type=Path)
    ingest.add_argument('--allow-uncalibrated', action='store_true', help='explicitly accept ch/px for NPY without JSON')
    sub.add_parser('load').add_argument('recipe', type=Path)
    sub.add_parser('execute').add_argument('node')
    export = sub.add_parser('export', help='export a resident figure or data ZIP without overwriting')
    for name in ('node', 'slot'):
        export.add_argument(name)
    export.add_argument('format', choices=('png','svg','npy','mat','txt'))
    export.add_argument('file', type=Path)
    a = p.parse_args()
    context = '/api/pi/context' if worker() else '/api/workflow/context'
    if a.action == 'tui':
        import subprocess
        exe = shutil.which('pi')
        if not exe or worker():
            p.error('请在已安装 Pi 的独立终端启动，不要在网页 RPC 子进程内嵌套会话')
        root = Path(__file__).resolve().parents[1]
        raise SystemExit(subprocess.call([exe, '--append-system-prompt', str(root/'docs/pi_chat_rules.md'),
                                          '--skill', str(root/'.pi/skills/eels-block-smith/SKILL.md')],
                                         env={**os.environ, 'EELS_WORKBENCH_ROOT':str(root)}))
    if a.action == 'process' and worker():
        with request('/api/pi/process', {'job_file':str(a.job.resolve(strict=True))}) as r:
            result = json.load(r)
    elif a.action == 'blocks' and worker():
        query = '?block='+quote(a.block, safe='') if a.block else ''
        with request('/api/pi/blocks'+query) as r:
            result = json.load(r)
    elif a.action in ('process','blocks'):
        import sys
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        from workbench.blocks import catalog_blocks, load_builtin_blocks
        from workbench.pi_bridge import load_persisted_custom_blocks
        from workbench.block_spec import BLOCK_REGISTRY
        load_builtin_blocks()
        load_persisted_custom_blocks(root)
        if a.action == 'blocks':
            result = BLOCK_REGISTRY[a.block].to_catalog_item() if a.block else {b.block_id:b.summary for b in catalog_blocks()}
        else:
            from workbench.backend_job import run_job
            result = run_job(a.job)
    elif a.action == 'import-files':
        result = import_files({k:getattr(a,k) for k in ('eels','eels_json','haadf','haadf_json')}, a.allow_uncalibrated)
    elif a.action == 'context':
        query = '?block='+quote(a.block, safe='') if a.block else '?node='+quote(a.node, safe='') if a.node else ''
        with request(context+query) as r:
            result = json.load(r)
    elif a.action in ('experience', 'remember'):
        remember = a.action == 'remember'
        if worker():
            payload = dict(revision=a.revision, scene=a.scene, note=a.note) if remember else None
            with request('/api/pi/experience/'+('remember' if remember else 'read'), payload) as r:
                result = json.load(r)
        else:  # Works even with the engine stopped.
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from workbench.experience import read_guide, update_guide
            if remember:
                revision = update_guide(a.revision, scene=a.scene, note=a.note)['revision']
                result = dict(revision=revision, changed=revision != a.revision)
            else:
                result = read_guide()
    elif a.action == 'params':
        node_id = quote(a.node, safe='')
        if a.patch is None:
            with request(context+'?node='+node_id) as r:
                result = json.load(r)
        else:
            patch = json.loads(a.patch)
            if not isinstance(patch, dict) or not patch:
                p.error('patch must be a non-empty JSON object')
            with request('/api/nodes/'+node_id+'/params', {'params':patch, 'declared_only':True}, 'PATCH') as r:
                value = json.load(r)
            if value.get('cancelled'):
                raise SystemExit('已停止')
            node = next(n for n in value['state']['nodes'] if n['node_id'] == a.node)
            result = {'node':a.node, 'update':value['update'], 'pending':node['pending'],
                      'values':{k:node['params_values'].get(k) for k in patch}}
    elif a.action == 'load':
        with request('/api/recipes/load', {'recipe':json.loads(a.recipe.read_text(encoding='utf-8'))}) as r:
            result = {'nodes':[n['node_id'] for n in json.load(r)['state']['nodes']]}
    elif a.action == 'execute':
        with request('/api/nodes/'+quote(a.node, safe='')+'/execute', {}) as r:
            value = json.load(r)
        if value.get('cancelled'):
            raise SystemExit('已停止')
        node = next(n for n in value['state']['nodes'] if n['node_id'] == a.node)
        result = {'update':value['update'], 'status':node['status'], 'reason':node['status_reason'],
                  'metrics':node['metrics'], 'figures':[f['slot_id'] for f in node['figures'] + node['linked_figures']]}
    else:
        suffix = '.' + (a.format if a.format in ('png','svg') else 'zip')
        if a.file.suffix.lower() != suffix or a.file.exists():
            p.error(f'choose a new {suffix} file in the approved output directory')
        route = '/api/nodes/{}/figures/{}/export?format={}'.format(quote(a.node,safe=''),quote(a.slot,safe=''),a.format)
        with request(route) as r, tempfile.NamedTemporaryFile(dir=a.file.parent,delete=False) as f:
            temp = Path(f.name)
            try:
                shutil.copyfileobj(r, f)
                f.close()
                os.link(temp, a.file)  # no overwrite or partial result at the public name
            finally:
                f.close()
                temp.unlink(missing_ok=True)
        result = {'file':str(a.file.resolve())}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except HTTPError as exc:
        raise SystemExit(f'HTTP {exc.code}: {exc.read(2048).decode(errors="replace")}') from exc
    except URLError as exc:
        raise SystemExit(f'无法连接工作台。请先运行 python run.py，非默认端口请设置 EELS_WORKBENCH_URL。{exc.reason}') from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(str(exc)) from exc
