"""Local project selection and result receipts. Never copy or open a data array."""
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess


def projects():
    root = Path(os.environ.get('RESEARCH_ROOT') or Path.home() / 'research') / 'projects'
    if not root.is_dir():
        return []
    return sorted(str(p.resolve()) for p in root.iterdir() if not p.is_symlink() and p.is_dir())


def _convert(flag, value):
    exe = shutil.which('wslpath')
    if exe:
        try:
            return subprocess.check_output([exe, flag, str(value)], stderr=subprocess.DEVNULL,
                                           timeout=2, encoding='utf-8').rstrip('\r\n') or None
        except (OSError, subprocess.SubprocessError, UnicodeError):
            pass
    return None


def local_path(value):
    if os.name != 'nt' and PureWindowsPath(value).is_absolute():
        value = _convert('-u', value) or value
    return Path(value).expanduser()


def project_folder(value):
    p = local_path(value)
    if not p.is_absolute() or not p.is_dir():
        raise ValueError('请输入后端电脑上已存在的文件夹绝对路径')
    return p.resolve()


def collect_receipts(reply, cwd):
    lines, files = [], []
    for line in reply.splitlines():
        if not line.startswith('RESULT: '):
            lines.append(line)
            continue
        name = line[8:].strip()
        try:
            p = (cwd / local_path(name)).resolve(strict=True)
            if p.is_file():
                files.append({'path': str(p), 'windows_path': str(p) if os.name == 'nt' else _convert('-w', p)})
                continue
        except (ValueError, RuntimeError, OSError):
            pass
        lines.append(f'未核实结果文件：{name}')
    return '\n'.join(lines).strip(), files
