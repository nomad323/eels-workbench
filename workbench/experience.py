"""Compact owner-authored processing preferences. Stdlib only (also used by native Pi)."""
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import tempfile

SEED = Path(__file__).resolve().parents[1] / 'docs/processing_experience.md'
LIMIT = 16384


def personal_path():
    return Path.home() / '.eels-workbench' / 'processing-experience.md'


def _entries(text):
    if len(text) > LIMIT:
        raise ValueError('经验手册过长，请合并相似条目')
    entries = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        scene, separator, note = line.strip().removeprefix('- ').partition(' → ')
        scene, note = scene.strip(), note.strip()
        if not separator or not (0 < len(scene) <= 40 and 0 < len(note) <= 120):
            raise ValueError('每行用「场景 → 经验」；场景最多 40 字，经验最多 120 字')
        if scene in entries:
            raise ValueError(f'请合并重复场景：{scene}')
        entries[scene] = note
    return entries


def _document(entries):
    return ''.join(f'- {scene} → {note}\n' for scene, note in entries.items())


def _snapshot(text):
    return dict(text=text, revision=hashlib.sha256(text.encode()).hexdigest())


def read_guide():
    try:
        stream = personal_path().open(encoding='utf-8')
    except FileNotFoundError:
        stream = SEED.open(encoding='utf-8')
    with stream:
        text = stream.read(LIMIT + 1)
    if len(text) > LIMIT:
        raise ValueError('经验手册过长，请在本机文件中精简')
    return _snapshot(text)


@contextmanager
def _writer(path):
    # Multiple servers and native Pi may share a home. OS releases the lock on process exit.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def update_guide(revision, *, text=None, scene=None, note=None):
    path = personal_path()
    with _writer(path):
        current = read_guide()
        if revision != current['revision']:
            raise ValueError('经验已更新；请重新读取并合并，未覆盖已有修改')
        if text is None:
            entries = _entries(current['text'])
            if not scene or not note or ' → ' in scene or scene.splitlines() != [scene] or note.splitlines() != [note]:
                raise ValueError('每条经验只写一个场景和一行做法')
            entries[scene.strip()] = note.strip()
            text = _document(entries)
        updated = _document(_entries(text))
        if len(updated) > LIMIT:
            raise ValueError('经验手册过长，请合并相似条目')
        if current['text'] != updated:
            f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w', encoding='utf-8')
            temp = Path(f.name)
            try:
                with f:
                    f.write(updated)
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        return _snapshot(updated)
