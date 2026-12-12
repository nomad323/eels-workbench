"""Real default launcher and native helper with no browser, Pi provider or experimental files."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, ProxyHandler

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class HeadlessWorkbench(unittest.TestCase):
    def test_plain_launcher_import_tune_execute_export_without_chat_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0)); port = sock.getsockname()[1]
            origin = f'http://127.0.0.1:{port}'
            env = dict(os.environ, HOME=tmp, USERPROFILE=tmp, MPLBACKEND='Agg', EELS_WORKBENCH_URL=origin)
            env.pop('EELS_WORKBENCH_KEY',None)
            service = subprocess.Popen([sys.executable,str(ROOT/'run.py'),'--no-browser','--port',str(port)], cwd=folder,
                                       env=env,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
            def cli(*args):
                r = subprocess.run([sys.executable,str(ROOT/'scripts/pi-workflow.py'),*args],cwd=folder,env=env,
                                   text=True,capture_output=True,timeout=30)
                self.assertEqual(r.returncode,0,r.stderr)
                return json.loads(r.stdout)
            urlopen = build_opener(ProxyHandler({})).open
            try:
                for _ in range(150):
                    try:
                        with urlopen(origin+'/api/workflow/context',timeout=2): break
                    except URLError:
                        self.assertIsNone(service.poll()); time.sleep(.1)
                else: self.fail('default launcher not ready')
                with self.assertRaises(HTTPError) as denied: urlopen(origin+'/api/pi/state',timeout=2)
                self.assertEqual(denied.exception.code,403); denied.exception.close()
                self.assertIn('正能损',cli('experience')['text'])
                self.assertIn('spatial_pooling',cli('context')['blocks'])
                np.save(folder/'signal.npy', np.arange(256.,dtype=float).reshape(4,64))
                imported=cli('import-files','--eels','signal.npy','--allow-uncalibrated')
                self.assertTrue(imported['warnings'])
                recipe=cli('context')['recipe']; leaf='integral'
                recipe['nodes'].append(dict(node_id=leaf,block_id='eels_spatial_integrate',parent_id=imported['node'],params={'register_members':False}))
                (folder/'recipe.json').write_text(json.dumps(recipe),encoding='utf-8')
                self.assertIn(leaf,cli('load','recipe.json')['nodes'])
                self.assertEqual(cli('params',leaf,'{"log_y":true}')['values'],{'log_y':True})
                result=cli('execute',leaf)
                self.assertIn('integrated_eels_1d',result['figures'])
                cli('export',leaf,'integrated_eels_1d','png','spectrum.png')
                self.assertTrue((folder/'spectrum.png').read_bytes().startswith(b'\x89PNG'))
            finally:
                service.terminate()
                try: out,_ = service.communicate(timeout=8)
                except subprocess.TimeoutExpired:
                    service.kill(); out,_ = service.communicate()
            self.assertIn(origin+'/',out.splitlines()[0]); self.assertNotIn('#',out.splitlines()[0])
