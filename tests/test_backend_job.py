"""Offline job -> the real registered kernels and image/data exporters, without a live server."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile
import io

import numpy as np

from workbench.backend_job import run_job
from workbench.blocks import load_builtin_blocks

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/pi-workflow.py'


def example(folder):
    data=np.arange(256.,dtype=float).reshape(4,64)
    np.save(folder/'signal.npy',data)
    recipe={'nodes':[{'node_id':'in','block_id':'ingest_synchronized'},
                     {'node_id':'sum','block_id':'eels_spatial_integrate','parent_id':'in',
                      'params':{'register_members':False,'axes':['x'],'agg_mode':'sum_valid'}}]}
    (folder/'recipe.json').write_text(json.dumps(recipe),encoding='utf-8')
    job={'recipe':'recipe.json','inputs':{'in':{'eels':'signal.npy','allow_uncalibrated':True}},'target':'sum',
         'exports':[{'slot':'integrated_eels_1d','format':'png','file':'sum.png'},
                    {'slot':'integrated_eels_1d','format':'npy','file':'sum.zip'}]}
    path=folder/'job.json'; path.write_text(json.dumps(job),encoding='utf-8')
    return path


class OfflineJobs(unittest.TestCase):
    def test_execution_with_unreachable_url_and_no_canvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); path=example(folder)
            env=dict(os.environ,HOME=tmp,USERPROFILE=tmp,EELS_WORKBENCH_URL='http://127.0.0.1:1')
            env.pop('EELS_WORKBENCH_KEY',None)
            def call(*args):
                return subprocess.run([sys.executable,str(SCRIPT),*args],cwd=folder,env=env,capture_output=True,text=True,timeout=20)
            r=call('blocks','eels_spatial_integrate'); self.assertEqual(r.returncode,0,r.stderr)
            self.assertIn('params',json.loads(r.stdout))
            r=call('process',path.name); self.assertEqual(r.returncode,0,r.stderr)
            report=json.loads(r.stdout)
            self.assertEqual(report['executed'],['in','sum']); self.assertTrue(report['warnings'])
            self.assertEqual(report['status'],'ok',report['reason'])
            self.assertTrue((folder/'sum.png').read_bytes().startswith(b'\x89PNG'))
            with zipfile.ZipFile(folder/'sum.zip') as archive:
                arrays=[np.load(io.BytesIO(archive.read(k))) for k in archive.namelist() if k.endswith('.npy')]
            expected=np.arange(256.).reshape(4,64).sum(axis=0)
            self.assertTrue(any(a.shape==expected.shape and np.allclose(a,expected) for a in arrays))
            r=call('process',path.name); self.assertNotEqual(r.returncode,0)
            self.assertIn('新文件',r.stderr)

    def test_rejects_implicit_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=example(Path(tmp)); job=json.loads(path.read_text()); job['inputs']={}
            path.write_text(json.dumps(job)); load_builtin_blocks()
            with self.assertRaisesRegex(ValueError,'输入'): run_job(path)
            self.assertFalse((path.parent/'sum.png').exists())
