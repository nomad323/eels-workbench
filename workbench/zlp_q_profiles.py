"""Independent Pearson shape per native q, with common windows and no cross-q fit."""
import numpy as np

from .fit_jobs import fit_checkpoint
from .fit_windows import pooled_spectrum
from .kernels.large_arrays import empty_output, full_output
from .kernels.signal_regions import interval_mask


def q_slice(pkt, index):
    axis = pkt.axes.index('q')
    return pkt.copy_with(data=np.moveaxis(pkt.data, axis, 0)[index],
                         axes=[a for a in pkt.axes if a != 'q'],
                         coords={k: v for k, v in pkt.coords.items() if k != 'q'},
                         masks={}, haadf=None, background=None, series={})


def _merge(report, sub, index, axes, shape):
    # Diagnostics use the compact q grid, like other scoped fits. Allocate
    # once, and leave an explicit failed plane for a missing q.
    q_axis = axes.index('q')
    for key in ('local', 'correction'):
        if key not in sub:
            continue
        src = sub[key]
        if key not in report:
            main = {'attempted': 0}
            for name, value in src['main'].items():
                if name != 'attempted':
                    dims = shape + value.shape[len(shape)-1:]
                    main[name] = full_output(dims, False if value.dtype == bool else np.nan, value.dtype)
            report[key] = dict(main=main, series={}, axes=axes, span=src['span'], settings=src['settings'])
        dest = report[key]['main']
        dest['attempted'] += src['main']['attempted']
        for name, values in dest.items():
            if name != 'attempted':
                np.moveaxis(values, q_axis, 0)[index] = src['main'][name]


def fit_by_q(pkt, selection, fit_one):
    windows, editor, notes = selection
    axes = [a for a in pkt.axes if a != 'E']
    shape = tuple(pkt.data.shape[pkt.axes.index(a)] for a in axes)
    q_axis = pkt.axes.index('q')
    source = np.moveaxis(pkt.data, q_axis, 0)
    background, residual = empty_output(source.shape), empty_output(source.shape)
    info = []
    report = dict(model='pearson', physical_acceptance=False, q_profiles=info)
    warnings = [*pkt.warnings, *notes]
    if pkt.series:
        warnings.append('按 q 定形时一维附带谱没有 q 索引，不输出这些附带谱。')
    mask = interval_mask(editor['x'], windows)
    for j in range(len(source)):
        fit_checkpoint()
        part = q_slice(pkt, j)
        pooled = pooled_spectrum(part)
        if np.isfinite(pooled[mask]).sum() < 6:
            info.append(None)
            background[j] = residual[j] = np.nan
            continue
        result = fit_one(part, (windows, dict(editor, y=pooled), list(notes)))
        info.append(result.meta['pearson_info'])
        background[j], residual[j] = result.background, result.data
        _merge(report, result.meta['zlp_fit'], j, axes, shape)
    missing = info.count(None)
    if missing:
        warnings.append(f'{missing} 个 q 锚点不足，保留 NaN。')
    for name, field, flag in [('未收敛', 'converged', False), ('触边', 'at_bound', True)]:
        count = sum(p is not None and p[field] == flag for p in info)
        if count:
            warnings.append(f'{count} 个 q 的基础峰形{name}，请复核。')
    for key, label in [('local', '局部拟合'), ('correction', '多点修正')]:
        if key in report:
            main = report[key]['main']
            failed = main['attempted'] - np.count_nonzero(main['success'])
            hit = int(main['limited'].sum())
            if failed or hit:
                warnings.append(f'{label}：失败 {failed} 条，触限 {hit} 条。')
    final = report.get('correction', report.get('local'))
    meta = dict(pkt.meta, window_editor=editor, zlp_fit=report,
                unavailable=not final or not final['main']['success'].any())
    provenance = pkt.provenance + ['pearson_by_q', 'local_pearson_v1']
    if 'correction' in report:
        provenance.append(result.provenance[-1])
    return pkt.copy_with(background=np.moveaxis(background, 0, q_axis), data=np.moveaxis(residual, 0, q_axis),
                         series={}, meta=meta, warnings=warnings, provenance=provenance)
