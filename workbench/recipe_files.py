"""Only workflow JSON inside the recipe library; new names never clobber a file."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def filename(name):
    slug = ''.join(c if c.isalnum() or c in '-_' else '_' for c in name.strip()).strip('_')
    if not slug:
        raise ValueError('自动线名称不能为空')
    return slug + '.workflow.json'


def checked(folder, name):
    if not name or Path(name).name != name or '\\' in name or not name.endswith('.workflow.json'):
        raise ValueError('不是自动线库中的文件名')
    path = folder / name
    if path.is_symlink() or not path.is_file():
        raise ValueError('自动线不存在或不是普通文件')
    return path


def write_json(path, data, *, replace=False):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode='w', encoding='utf-8') as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
        if replace:
            os.replace(tmp,path)
        else:
            try:
                os.link(tmp,path)
            except FileExistsError:
                raise ValueError('同名自动线已存在，请另选名称') from None
    finally:
        tmp.unlink(missing_ok=True)
