"""Local HTTP + actual JSONL pipe, with a synthetic Pi peer (no provider, project or experiment)."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fastapi import FastAPI
import uvicorn

from workbench.blocks import load_builtin_blocks
from workbench.chat_http import mount_chat
from workbench.engine import WorkbenchEngine
from workbench.fit_jobs import fit_checkpoint

PEER = '''import json, os, sys

def send(**kw): print(json.dumps(kw),flush=True)
for line in sys.stdin.buffer:
    r=json.loads(line); cmd=r['type']
    if cmd=='abort' and globals().get('stall'): continue  # peer accepts stdin EOF but cannot ack abort
    if cmd=='extension_ui_response':
        assert r.get('confirmed') is False
        continue
    data={'sessionFile':os.environ.get('FAKE_SESSION')} if cmd=='get_state' else {'disposition':'started'}
    send(type='response',id=r['id'],command=cmd,success=True,data=data)
    if cmd=='prompt':
        send(type='agent_start'); send(type='message_update',assistantMessageEvent={'type':'thinking_delta','delta':'hidden'})
        send(type='tool_execution_start',toolName='bash',args={'command':'private-command'})
        stall = r['message']=='stall'
        if r['message']=='hold':
            send(type='extension_ui_request',id='q1',method='confirm',title='继续？')
        if r['message']=='finish':
            send(type='message_end',message={'role':'assistant','stopReason':'stop','content':[{'type':'text','text':'已完成\\nRESULT: result.png\\nRESULT: absent.png'}]})
            send(type='agent_end'); send(type='agent_settled',aborted=False)
    if cmd=='clear_queue': cleared=True
    if cmd=='abort':
        assert cleared
        send(type='agent_settled',aborted=True)
'''


class ChatTransport(unittest.TestCase):
    def test_local_chat_controls_and_no_raw_backup(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root/'projects'/'示例项目'
            project.mkdir(parents=True)
            (project/'raw.npy').write_bytes(b'synthetic unchanged')
            (project/'result.png').touch()
            app = FastAPI()
            engine = WorkbenchEngine(root, manual_execution=True)
            load_builtin_blocks()
            entered = Event()

            @app.post('/api/compute')
            def compute():
                entered.set()
                for _ in range(500):
                    time.sleep(.01)
                    fit_checkpoint()
                return {'ok':True}

            sock = socket.socket(); sock.bind(('127.0.0.1', 0))
            url = 'http://127.0.0.1:'+str(sock.getsockname()[1]); key = 'local-browser'
            chat = mount_chat(app, engine, url, key)
            server = uvicorn.Server(uvicorn.Config(app, log_level='error', proxy_headers=False))
            t = Thread(target=server.run, kwargs={'sockets':[sock]}, daemon=True); t.start()
            def eventually(check):
                for _ in range(150):
                    if check(): return
                    time.sleep(.03)
                self.fail('timed out')
            def api(route, payload=None, secret=key, **headers):
                req=Request(url+route, data=json.dumps(payload).encode() if payload is not None else None,
                            headers={'Content-Type':'application/json','X-Workbench-Key':secret,**headers})
                with urlopen(req, timeout=4) as r: return json.load(r)
            def denied(code, *args, **kw):
                with self.assertRaises(HTTPError) as err: api(*args, **kw)
                self.assertEqual(err.exception.code, code)
                err.exception.close()
            state = lambda: api('/api/pi/state')
            real_launch = subprocess.Popen
            def launch(args, **kw):
                if '--mode' not in args: return real_launch(args,**kw)
                self.assertEqual(kw['cwd'],project)
                self.assertEqual('--no-session' in args, 'FAKE_SESSION' not in kw['env'])
                self.assertNotIn('--approve',args)
                self.assertEqual(kw['env']['EELS_WORKBENCH_URL'],url)
                self.assertTrue(Path(args[args.index('--append-system-prompt')+1]).is_file())
                return real_launch([sys.executable,'-u','-c',PEER],**kw)
            try:
                eventually(lambda:server.started)
                with patch.dict(os.environ, RESEARCH_ROOT=tmp, HOME=tmp, USERPROFILE=tmp), patch('workbench.pi_chat.subprocess.Popen',side_effect=launch), patch('workbench.pi_chat.shutil.which', wraps=__import__('shutil').which) as which:
                    # Supply an executable placeholder even on hosts without Pi.
                    which.side_effect=lambda n: sys.executable if n=='pi' else None
                    denied(403,'/api/pi/projects',secret='wrong')
                    denied(403,'/api/pi/projects',Origin='https://example.org')
                    denied(403,'/api/pi/projects',Host='example.org')
                    self.assertEqual(api('/api/pi/projects')['projects'],[str(project)])
                    denied(403,'/api/pi/experience/read',secret='wrong')
                    guide = api('/api/pi/experience/read')
                    self.assertIn('正能损',guide['text'])
                    edited = api('/api/pi/experience/edit',dict(text='叠谱 → 保留掩膜', revision=guide['revision']))
                    denied(409,'/api/pi/experience/edit',guide)
                    denied(409,'/api/pi/open',{'folder':'relative'})
                    api('/api/pi/open',{'folder':str(project)})
                    eventually(lambda:state()['phase']=='idle')
                    denied(409,'/api/pi/open',{'folder':str(project)})
                    denied(409,'/api/pi/handoff',{})  # memory-only is the default
                    api('/api/pi/message',{'message':'hold'})
                    eventually(lambda:bool(state()['dialog']))
                    api('/api/pi/reply',{'id':'q1','value':False})
                    api('/api/pi/message',{'message':'adjust'})
                    denied(409,'/api/compute',{},secret='')
                    denied(409,'/api/compute',{},secret='',**{'X-Workbench-Client':'terminal'})
                    denied(403,'/api/pi/open',{'folder':str(project)},secret='',**{'X-Workbench-Client':'terminal'})
                    denied(403,'/api/pi/stop',{},secret=chat.worker_key)
                    self.assertIn('params',api('/api/pi/context?block=spatial_pooling',secret=chat.worker_key))
                    def client(*args):
                        script = Path(__file__).resolve().parents[1]/'scripts/pi-workflow.py'
                        r = subprocess.run([sys.executable,str(script),*args], text=True, capture_output=True, timeout=4,
                                           env={**os.environ,'EELS_WORKBENCH_URL':url,'EELS_WORKBENCH_KEY':chat.worker_key})
                        self.assertEqual(r.returncode,0,r.stderr)
                        return json.loads(r.stdout)
                    self.assertEqual(client('experience'),edited)
                    self.assertIn('params',client('blocks','eels_spatial_integrate'))
                    from tests.test_backend_job import example
                    job_folder=root/'batch'; job_folder.mkdir()
                    task=example(job_folder)
                    before=engine.export_recipe_dict()
                    denied(403,'/api/pi/process',{'job_file':str(task)})
                    report=client('process',str(task))
                    self.assertEqual(report['executed'],['in','sum'])
                    self.assertEqual(engine.export_recipe_dict(),before)  # private engine, no canvas writes
                    trace=state()['playback']
                    self.assertEqual(trace['status'],'done')
                    self.assertEqual([step['node'] for step in trace['steps']],report['executed'])
                    denied(409,'/api/pi/experience/edit',edited)
                    denied(403,'/api/pi/experience/edit',edited,secret=chat.worker_key)
                    merged = client('remember',edited['revision'],'叠谱','保留掩膜和坐标')
                    self.assertTrue(merged['changed'])
                    self.assertFalse(client('remember',merged['revision'],'叠谱','保留掩膜和坐标')['changed'])
                    self.assertEqual(api('/api/pi/experience/read')['text'],'- 叠谱 → 保留掩膜和坐标\n')
                    node = engine.add_root_block().node_id
                    controls = client('params',node)
                    self.assertEqual(controls['block'],'ingest_synchronized')
                    self.assertTrue(any(s['advanced'] for s in controls['params_schema']))
                    self.assertNotIn('figures',controls)
                    with ThreadPoolExecutor() as pool:
                        running=pool.submit(denied,409,'/api/compute',{},secret=chat.worker_key)
                        self.assertTrue(entered.wait(2))
                        api('/api/pi/stop',{})
                        running.result(timeout=4)
                    eventually(lambda:not state()['busy'])
                    api('/api/pi/message',{'message':'finish'})
                    eventually(lambda:not state()['busy'])
                    denied(409,'/api/pi/experience/remember',dict(scene='x',note='y',revision=merged['revision']),secret=chat.worker_key)
                    latest=api('/api/pi/experience/read')
                    self.assertEqual(api('/api/pi/experience/edit',dict(text='',revision=latest['revision']))['text'],'')
                    self.assertEqual(api('/api/pi/experience/read')['text'],'')  # deletion survives reopen
                    messages=state()['messages']
                    self.assertEqual([m['text'] for m in messages if m['role']=='user'],['hold','adjust','finish'])
                    final=messages[-1]
                    self.assertEqual(final['files'],[{'path':str(project/'result.png'),'windows_path':str(project/'result.png') if os.name=='nt' else None}])
                    self.assertIn('未核实',final['text'])
                    self.assertNotIn('private-command',str(messages)); self.assertNotIn('hidden',str(messages))
                    denied(409,'/api/pi/end-stalled',{})
                    api('/api/pi/message',{'message':'stall'})
                    api('/api/pi/stop',{})
                    self.assertEqual(api('/api/pi/end-stalled',{})['messages'],[])
                    self.assertEqual(state()['phase'],'closed')
                    # Opt in at creation; a missing file must NOT discard the current conversation.
                    session = root / "Pi team's record.jsonl"
                    with patch.dict(os.environ, FAKE_SESSION=str(session)):
                        api('/api/pi/open',{'folder':str(project),'resumable':True})
                    eventually(lambda:state()['phase']=='idle')
                    denied(409,'/api/pi/handoff',{})
                    self.assertEqual(state()['phase'],'idle')
                    session.write_text('{"fixture":true}\n', encoding='utf-8')
                    api('/api/pi/message',{'message':'hold'})
                    eventually(lambda:bool(state()['dialog']))
                    denied(409,'/api/pi/handoff',{})
                    api('/api/pi/reply',{'id':'q1','value':False})
                    api('/api/pi/message',{'message':'finish'})
                    eventually(lambda:not state()['busy'])
                    worker, proc = chat.worker_key, chat.process
                    denied(403,'/api/pi/handoff',{},secret=worker)
                    handoff = api('/api/pi/handoff',{})
                    self.assertEqual(proc.poll(),0)  # no competing RPC writer
                    self.assertEqual(handoff['phase'],'closed')
                    cmd=handoff['terminal']['command']
                    self.assertNotIn(worker,cmd)
                    if os.name != 'nt':
                        import shlex
                        self.assertEqual(shlex.split(cmd)[:5],['env','EELS_WORKBENCH_URL='+url,'pi','--session',str(session)])
                    else:
                        self.assertIn(str(session).replace("'","''"),cmd)
                    self.assertEqual(state()['terminal'],handoff['terminal'])  # refresh-safe
                    denied(409,'/api/pi/message',{'message':'no second writer'})
                    self.assertIsNone(api('/api/pi/close',{})['terminal'])
                    self.assertTrue(session.is_file())
                    self.assertEqual(sorted(p.name for p in project.iterdir()),['raw.npy','result.png'])
            finally:
                chat.close(force=True); server.should_exit=True; t.join(timeout=4); sock.close()

if __name__ == '__main__':
    unittest.main()
