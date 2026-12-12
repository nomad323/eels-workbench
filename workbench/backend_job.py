"""Run an explicit job on a private engine. No server, DOM, shared tree or uploaded-file queue."""
import json
import os
from pathlib import Path
import tempfile

from .block_spec import BLOCK_REGISTRY
from .engine import WorkbenchEngine
from .figure_data_export import build_figure_data_export, figure_image_export
from .fit_jobs import fit_checkpoint
from .import_data import item_from_selection, resolve_import
from .kernels.npy_io import to_jsonable
from .linked_output import slots


def _read_object(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'需要 JSON 对象：{path}')
    return value


def _input(base, spec):
    if not isinstance(spec, dict) or spec.keys() - {'eels','haadf','eels_json','haadf_json','allow_uncalibrated'}:
        raise ValueError('输入只接受明确指定的 EELS、HAADF、对应 JSON 与 allow_uncalibrated')
    paths = {k:(base / v).resolve(strict=True) for k,v in spec.items() if k != 'allow_uncalibrated'}
    if not paths or len({p.parent for p in paths.values()}) != 1 or not all(p.is_file() for p in paths.values()):
        raise ValueError('每个起点须明确指定同一数据目录中的文件')
    folder = next(iter(paths.values())).parent
    names = {k:p.name for k,p in paths.items()}
    combination = 'paired' if 'eels' in names and 'haadf' in names else 'haadf' if 'haadf' in names else 'eels'
    selection = resolve_import(folder, combination=combination, files=names, _available=list(names.values()),
                               allow_uncalibrated=spec.get('allow_uncalibrated') is True)
    return item_from_selection(folder, selection), selection['warnings']


def _outputs(base, specs):
    if not isinstance(specs, list):
        raise ValueError('exports 必须是列表')
    plan, destinations = [], set()
    for spec in specs:
        fmt, slot, dest = spec['format'], spec['slot'], base / spec['file']
        suffix = '.'+fmt if fmt in ('png','svg') else '.zip'
        if fmt not in ('png','svg','mat','npy','txt') or not slot or dest.suffix.lower() != suffix:
            raise ValueError(f'不支持的导出格式、槽或扩展名：{dest}')
        if dest.exists() or dest.is_symlink() or not dest.parent.is_dir() or dest.resolve() in destinations:
            raise ValueError(f'请指定已存在目录中的新文件：{dest}')
        destinations.add(dest.resolve())
        plan.append((fmt,slot,dest))
    return plan


def run_job(path, notify=None):
    """Process only the named target's dependency chain; notify observes actual engine events."""
    path = Path(path).resolve(strict=True)
    job, base = _read_object(path), path.parent
    recipe = job['recipe']
    if isinstance(recipe, str):
        recipe = _read_object(base / recipe)
    target, inputs = job['target'], job['inputs']
    outputs = _outputs(base, job.get('exports', []))
    with tempfile.TemporaryDirectory(prefix='eels-job-') as work:
        engine = WorkbenchEngine(work, manual_execution=True)
        engine.load_recipe_dict(recipe)
        roots = {n.node_id for n in engine.nodes.values() if BLOCK_REGISTRY[n.block_id].is_root}
        if not isinstance(inputs,dict) or roots != inputs.keys() or target not in engine.nodes:
            raise ValueError('请为每个配方起点 ID 绑定输入，并指定有效 target 节点')
        warnings = []
        for nid,spec in inputs.items():
            item, notes = _input(base, spec)
            engine.register_datasets([item]); warnings.extend(notes)
            engine.nodes[nid].params.update(dataset_key=item.group_key, awaiting_source=False)
            if engine.active_dataset is None:
                engine.active_dataset = item
        def progress(event):
            fit_checkpoint()
            if notify:
                nid = event['current']
                notify(nid, BLOCK_REGISTRY[engine.nodes[nid].block_id].title)
        engine.progress_listener = progress
        update = engine.execute_subtree(target)
        if update['skipped'] or target not in engine.cached_results:
            raise ValueError(f"未完成目标 {target}：{update['skipped']}")
        result = engine.cached_results[target]
        if result.packet.meta.get('unavailable'):
            raise ValueError(result.status_reason or '目标结果不可用')
        figures = [f.slot_id for f in result.figures] + list(slots(engine.nodes[target].block_id, result.packet))
        if any(slot not in figures for _,slot,_ in outputs):
            raise ValueError(f'目标可用图件：{figures}')
        files = []
        try:
            for fmt, slot, dest in outputs:
                fit_checkpoint()
                f = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
                try:
                    with f:
                        if fmt in ('png','svg'):
                            f.write(figure_image_export(engine,target,slot,fmt))
                        else:
                            build_figure_data_export(engine,target,slot,fmt,destination=f)
                    fit_checkpoint()
                    os.link(f.name,dest)  # no overwrite, even if another process published first
                    files.append(str(dest.resolve()))
                finally:
                    Path(f.name).unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            raise ValueError(f'导出失败：{exc}；已交付：{files}') from exc
        return dict(target=target, executed=update['recomputed_nodes'], status=result.status, reason=result.status_reason,
                    metrics=to_jsonable(result.metrics), warnings=list(dict.fromkeys(warnings+result.packet.warnings)),
                    figures=figures, files=files)
