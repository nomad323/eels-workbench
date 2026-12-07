"""Trusted-file import assembly and NPY/DM4 loading, independent of UI naming.

Automatic matching only considers files already uploaded into the data directory.
No browser-supplied arbitrary filesystem paths are opened. Original files are
never overwritten or converted in place.
"""
from dataclasses import asdict
import json
from pathlib import Path
import re
import uuid

import numpy as np

from .kernels.npy_io import PairedAcquisitionItem, SYNC_FILE_RE, load_npy_safe

COMBINATIONS = {'eels': ('eels',), 'haadf': ('haadf',), 'paired': ('eels', 'haadf')}
MANIFEST = '.workbench-imports.json'
_SUFFIX_FILE_RE = re.compile(r'(?P<prefix>.*?)(?P<kind>EELS|HAADF)\.(?P<ext>npy|json|dm4)', re.IGNORECASE)


def import_name_parts(name):
    """Return (group key, data role, extension) for automatic import matching."""
    match = SYNC_FILE_RE.fullmatch(name)
    if match:
        key = ((match['prefix'] or '').casefold(), match['mode'].casefold(), match['acq_id'])
    else:
        match = _SUFFIX_FILE_RE.fullmatch(name)
        if not match:
            return None
        key = (match['prefix'].rstrip(' ._-').casefold(), 'suffix', '')
    role = 'haadf' if match['kind'].upper() == 'HAADF' else 'eels'
    return key, role, match['ext'].lower()


def load_signal(path, modality, dataset_index=0):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        data = load_npy_safe(path, mmap=True)
        if data.dtype.kind not in 'biuf':
            raise ValueError('EELS/HAADF 导入需要实数数组，不能静默丢弃复数虚部')
        return data, None
    if path.suffix.lower() != '.dm4':
        raise ValueError('仅支持 NPY 或 DM4 数据')
    if isinstance(dataset_index, bool) or not isinstance(dataset_index, int) or dataset_index < 0:
        raise ValueError('DM4 数据集索引须为非负整数')
    try:
        from ncempy.io.dm import fileDM
    except ImportError as exc:
        raise ValueError('DM4 解码器未安装：请在当前项目环境安装 requirements.txt 中的 ncempy') from exc
    try:
        with fileDM(str(path), verbose=False, on_memory=False) as reader:
            # getDataset copies the complete signal. getMemmap uses the same
            # thumbnail-aware dataset index but drops singleton dimensions and
            # returns no calibration. Restore the declared dimensions and the
            # matching (fast-to-slow on disk) calibration slice, as in ncempy.
            mapped = reader.getMemmap(dataset_index)
            ii = dataset_index if reader.numObjects == 1 else dataset_index + 1
            rank = int(reader.dataShape[ii])
            if not 1 <= rank <= 4:
                raise ValueError('不支持的 DM4 标尺维数')
            fast_shape = (reader.xSize[ii], reader.ySize[ii], reader.zSize[ii], reader.zSize2[ii])[:rank]
            data = mapped.reshape(tuple(int(n) for n in reversed(fast_shape)))
            start = sum(int(n) for n in reader.dataShape[:ii])
            sizes, units, origins = (values[start:start + rank][::-1] for values in
                                     (reader.scale, reader.scaleUnit, reader.origin))
        if data.dtype.kind not in 'biuf' or data.ndim < 1 or len(sizes) != data.ndim or len(origins) != data.ndim:
            raise ValueError('DM4 数据或维度标尺不受支持')
        # Same coordinate convention as ncempy.dmReader, without its four-decimal rounding.
        calibrations = [dict(scale=float(sizes[i]), offset=-float(origins[i]) * float(sizes[i]),
                             units=str(units[i]).strip()) for i in range(data.ndim)]
        permutation = list(range(data.ndim))
        if modality.upper() != 'HAADF':
            energy = [i for i, c in enumerate(calibrations) if c['units'] in ('eV', 'meV')]
            if len(energy) > 1:
                raise ValueError('DM4 存在多个能量轴，请明确选择数据集')
            if not energy and calibrations[-1]['units'] in ('nm', 'pm', 'Å', 'um', 'µm', 'mm', 'm', 's', 'ms', 'frame'):
                raise ValueError('所选 DM4 未找到能量轴，请检查 EELS/HAADF 组合或 DM4 数据集索引')
            if energy and energy[0] != data.ndim - 1:
                permutation.remove(energy[0]); permutation.append(energy[0])
                data = data.transpose(permutation)
                calibrations = [calibrations[i] for i in permutation]
        return data, dict(dimensional_calibrations=calibrations,
                    calibration_source='DM4 embedded coordinates: (index-pixelOrigin)*pixelSize (ncempy.fileDM)' , dm4_axis_permutation=permutation)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, AssertionError, UnicodeError, OverflowError) as exc:
        raise ValueError(f'DM4 解码失败（未按 NPY 读取）：{exc}') from exc


def _name(value):
    if not isinstance(value, str) or not value or '/' in value or '\\' in value or value in ('.', '..'):
        raise ValueError('只能选择已上传文件的文件名，不能提交任意路径')
    return value


def available_files(directory):
    return sorted(p.name for p in Path(directory).iterdir()
                  if p.is_file() and not p.is_symlink() and p.suffix.lower() in ('.npy', '.json', '.dm4'))


def resolve_import(directory, *, combination, file_format='auto', anchor='', anchor_role='', files=None, allow_uncalibrated=False, _available=None):
    # Retain the old request field for callers/recipes, never as a shared format constraint.
    if combination not in COMBINATIONS or file_format not in ('auto', 'npy', 'dm4'):
        raise ValueError('请选择 EELS / HAADF / EELS+HAADF；文件支持 NPY、JSON、DM4')
    # Directory queue indexing already enumerated this exact group. Reuse its
    # trusted filenames instead of rescanning a large directory for every ID.
    available = available_files(directory) if _available is None else list(_available)
    lookup = {}
    for name in available:
        lookup.setdefault(name.casefold(), []).append(name)
    bases = COMBINATIONS[combination]
    roles = [r for base in bases for r in (base, base + '_json')]
    chosen = {}
    for role, value in (files or {}).items():
        if role not in roles:
            raise ValueError('文件角色不符合当前组合')
        if not value:
            continue
        name = _name(value)
        expected = ('.json',) if role.endswith('_json') else ('.npy', '.dm4')
        if name not in available or Path(name).suffix.lower() not in expected:
            raise ValueError(f'{role} 文件不存在或格式不符：{name}')
        chosen[role] = name
    def match(role, name):
        candidates = lookup.get(name.casefold(), [])
        if role not in chosen and (name in candidates or len(candidates) == 1):
            chosen[role] = name if name in candidates else candidates[0]

    def unique_suffix_pair(base, name):
        parsed = import_name_parts(name)
        if not parsed or parsed[0][1] != 'suffix' or parsed[1] != base:
            return None
        data, sidecars = [], []
        for candidate in available:
            part = import_name_parts(candidate)
            if part and part[:2] == parsed[:2]:
                (sidecars if part[2] == 'json' else data).append(candidate)
        if len(data) == len(sidecars) == 1:
            return data[0], sidecars[0]
        return None

    if anchor:
        anchor = _name(anchor)
        if anchor not in available:
            raise ValueError('起始文件尚未上传')
        parsed = import_name_parts(anchor)
        base = anchor_role.removesuffix('_json') if anchor_role else (
            'haadf' if combination == 'haadf' else parsed[1] if parsed else 'eels')
        role = base + ('_json' if Path(anchor).suffix.lower() == '.json' else '')
        if role not in roles:
            raise ValueError('起始文件与所选组合不符')
        match(role, anchor)
        if parsed and base == parsed[1] and combination == 'paired':
            other = 'eels' if base == 'haadf' else 'haadf'
            candidates, sidecars = [], []
            for name in available:
                companion = import_name_parts(name)
                if companion and companion[:2] == (parsed[0], other):
                    (sidecars if companion[2] == 'json' else candidates).append(name)
            # Multiple formats/datasets are ambiguous: ask, never prefer NPY or DM4 silently.
            if len(candidates) == 1:
                match(other, candidates[0])
            elif not candidates and len(sidecars) == 1:
                match(other + '_json', sidecars[0])
    # Prefer same-stem calibration; explicit manual assignments are never replaced.
    for base in bases:
        json_role = base + '_json'
        if base not in chosen and json_role in chosen:
            stem = Path(chosen[json_role])
            candidates = [name for ext in ('.npy', '.dm4')
                          for name in lookup.get(str(stem.with_suffix(ext)).casefold(), [])]
            if len(candidates) == 1:
                match(base, candidates[0])
            elif not candidates and (pair := unique_suffix_pair(base, stem.name)):
                match(base, pair[0])
        if base in chosen:
            if Path(chosen[base]).suffix.lower() == '.npy':
                match(json_role, str(Path(chosen[base]).with_suffix('.json')))
                if json_role not in chosen and (pair := unique_suffix_pair(base, chosen[base])):
                    match(json_role, pair[1])
            else:
                # DM4 owns its coordinates; a JSON anchor is not an override or requirement.
                chosen.pop(base + '_json', None)
    formats = {base: Path(chosen[base]).suffix.lower().lstrip('.') if base in chosen else '' for base in bases}
    roles = [r for base in bases for r in ([base] if formats[base] == 'dm4' else [base, base + '_json'])]
    missing = [r for r in roles if r not in chosen and not (allow_uncalibrated and r.endswith('_json'))]
    primary = 'haadf' if combination == 'haadf' else 'eels'
    return dict(files={r: chosen.get(r, '') for r in roles}, missing=missing, complete=not missing,
                available=available, combination=combination, file_format=formats[primary] or 'auto',
                file_formats=formats, match_attempted=True,
                warnings=['未提供 JSON 的 NPY 仅按 ch/px 标尺导入，不作为物理能量标尺']
                         if allow_uncalibrated and any(formats[base] == 'npy' and base + '_json' not in chosen for base in bases) else [])


def item_from_selection(directory, selection, *, source_namespace=None):
    if not selection['complete']:
        raise ValueError('请补传或手动选择缺失文件：' + ', '.join(selection['missing']))
    folder = Path(directory)
    files = selection['files']
    primary = 'haadf' if selection['combination'] == 'haadf' else 'eels'
    path = folder / files[primary]
    match = SYNC_FILE_RE.match(path.name)
    modality = 'HAADF' if primary == 'haadf' else ('EELS Image' if match and re.sub(r'\s+', ' ', match['kind']).upper() == 'EELS IMAGE' else 'EELS')
    # Session imports use a stable logical namespace so recipes can be rebound after re-upload.
    namespace = str(folder.resolve()) if source_namespace is None else source_namespace
    identity = json.dumps([namespace, selection['combination'], path.suffix.lower().lstrip('.'), files], sort_keys=True)
    return PairedAcquisitionItem(group_key='import_' + uuid.uuid5(uuid.NAMESPACE_URL, identity).hex,
        acq_mode=match['mode'].capitalize() if match else 'Import', acq_id=match['acq_id'] if match else path.stem,
        modality=modality, eels_path=path,
        eels_json=folder / files[primary + '_json'] if files.get(primary + '_json') else None,
        haadf_path=folder / files['haadf'] if files.get('haadf') else None,
        haadf_json=folder / files['haadf_json'] if files.get('haadf_json') else None)


def read_imports(directory):
    path = Path(directory) / MANIFEST
    if not path.exists():
        return []
    result = []
    for entry in json.loads(path.read_text(encoding='utf-8')):
        kwargs = dict(entry)
        for key in ('eels_path', 'eels_json', 'haadf_path', 'haadf_json'):
            kwargs[key] = Path(directory) / _name(kwargs[key]) if kwargs.get(key) else None
        kwargs['extra_files'] = []
        result.append(PairedAcquisitionItem(**kwargs))
    return result


def remember_import(directory, item):
    path = Path(directory) / MANIFEST
    entries = {i.group_key: i for i in read_imports(directory)}
    entries[item.group_key] = item
    payload = []
    for value in entries.values():
        entry = asdict(value)
        for key in ('eels_path', 'eels_json', 'haadf_path', 'haadf_json'):
            entry[key] = Path(entry[key]).name if entry[key] else None
        entry['extra_files'] = []
        payload.append(entry)
    temp = path.with_suffix('.tmp')
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
