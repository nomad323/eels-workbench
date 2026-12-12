"""Native Pi and the web server share one versioned, human-editable document."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/pi-workflow.py'


class NativeGuideTests(unittest.TestCase):
    def test_native_reads_seed_and_competing_updates_do_not_lose_an_edit(self):
        with tempfile.TemporaryDirectory() as folder:
            env = {**os.environ, 'HOME':folder, 'USERPROFILE':folder}
            env.pop('EELS_WORKBENCH_URL', None)
            def run(*args):
                return subprocess.run([sys.executable,str(SCRIPT),*args], env=env, cwd=folder,
                                      capture_output=True, text=True, timeout=10)
            guide = json.loads(run('experience').stdout)
            path = Path(folder)/'.eels-workbench'/'processing-experience.md'
            self.assertFalse(path.exists())
            def add(scene):
                return run('remember',guide['revision'],scene,'保留坐标')
            with ThreadPoolExecutor(2) as pool:
                replies = list(pool.map(add, ['裁剪','叠谱']))
            self.assertEqual(sorted(r.returncode for r in replies), [0,1])
            self.assertTrue(any('重新读取' in r.stderr for r in replies))
            latest = json.loads(run('experience').stdout)
            self.assertEqual(path.read_text(encoding='utf-8'), latest['text'])
            self.assertIn(guide['text'],latest['text'])
            self.assertEqual(latest['text'].count('保留坐标'),1)
            for bad in ('长'*121, '两\n行'):
                self.assertNotEqual(run('remember',latest['revision'],'缩窗',bad).returncode,0)
                self.assertEqual(json.loads(run('experience').stdout),latest)
