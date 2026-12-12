"""Only workflow JSON inside the recipe library; new names never clobber a file."""
import json
from pathlib import Path

from .local_files import publish_text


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
    try:
        publish_text(path, json.dumps(data, indent=2, ensure_ascii=False), replace=replace)
    except FileExistsError:
        raise ValueError('同名自动线已存在，请另选名称') from None
