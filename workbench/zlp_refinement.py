"""Packet boundary for bounded local fitting and optional spline refinement."""
from dataclasses import asdict

import numpy as np

from .blocks.spectral_blocks import _scale_pearson_background
from .kernels.adaptive_background import Correction, SplineCorrection
from .kernels.count_correction import CountCorrection
from .kernels.local_pearson import LocalPearson
from .kernels.signal_regions import interval_mask
from .kernels.large_arrays import empty_output
from .kernels.spectral import _spectrum_tiles


def prepare_correction(selection, params, model):
    windows, editor, notes = selection
    if not windows or not params['refine']:
        return None
    settings = Correction(params['spline_nodes'], params['spline_smooth'], params['spline_ridge'],
                          params['spline_ratio'], params['negative_weight'] if params['guard_negative'] else 0.,
                          params['negative_sigma'], params['noise_level'],
                          params['monotone_weight'] if params['monotone_tail'] else 0.,
                          params['spline_steps'], params['quiet_weight'])
    args = editor['x'], windows, editor['protected'], editor['quiet'], settings
    if params['spline_loss'] == 'counts':
        upper = editor.get('upper', [])
        if upper:
            notes.append('单向上界区参与分组软约束，不是独立留出区；缺测或含负值的分组跳过。')
        return CountCorrection(*args, inclusive=model == 'pearson', upper=upper,
                               channels=params['upper_channels'], score_cap=params['count_score_cap'])
    if params['spline_loss'] != 'log':
        raise ValueError('未知的多点修正目标')
    return SplineCorrection(*args, inclusive=model == 'pearson')


def _record(shape, key, count):
    return {key: empty_output(shape + (count,)), 'success': empty_output(shape, bool),
            'limited': empty_output(shape, bool), 'attempted': 0}


def _store(record, tile, shape, key, pars, ok, hit, attempted):
    record[key][tile] = pars.reshape(shape + (pars.shape[-1],))
    record['success'][tile] = ok.reshape(shape)
    record['limited'][tile] = (hit & ok).reshape(shape)
    record['attempted'] += attempted


def _refine(raw, bg, residual, correction, floor, diag, profile, local, span):
    """E-last tiles. Never write a full uncorrected intermediate cube."""
    shape = raw.shape[:-1]
    records = {}
    if local is not None:
        records['local'] = _record(shape, 'parameters', 3)
    if correction is not None:
        records['correction'] = _record(shape, 'coefficients', correction.phi.shape[1])
    fit_mask = diag.get('fit_mask')
    for tile in _spectrum_tiles(raw.shape):
        source = raw[tile][..., span]
        bg_tile, net_tile = bg[tile], residual[tile]
        n = source.shape[-1]
        measured = np.asarray(source, dtype=np.float64).reshape(-1, n)
        attempted = int(np.isfinite(measured).any(axis=1).sum())
        if local is not None:
            adjusted, pars, ok, hit = local.fit(measured)
            _store(records['local'], tile, source.shape[:-1], 'parameters', pars, ok, hit, attempted)
        elif profile is not None:
            adjusted = _scale_pearson_background(measured, *profile)
        else:
            adjusted = bg_tile[..., span].reshape(-1, n)
        if correction is not None:
            mask = fit_mask[tile][..., span].reshape(-1, n) if fit_mask is not None else None
            adjusted, pars, ok, hit = correction.fit(measured, adjusted, floor, mask)
            _store(records['correction'], tile, source.shape[:-1], 'coefficients', pars, ok, hit, attempted)
        with np.errstate(over='ignore', invalid='ignore'):
            net = measured - adjusted
        bad = ~np.isfinite(net)
        adjusted[bad] = net[bad] = np.nan
        for dest, values in ((bg_tile, adjusted), (net_tile, net)):
            dest[..., :span.start] = np.nan
            dest[..., span] = values.reshape(source.shape)
            dest[..., span.stop:] = np.nan
        if 'background_valid' in diag:
            np.isfinite(bg_tile, out=diag['background_valid'][tile])
    return records


def refine_packet(raw, output, correction, model, params):
    axis = raw.axes.index('E')
    meta = dict(output.meta)
    report = meta.get('toolbox_zlp', {})
    floor = params['fixed_baseline'] if model == 'vacuum' else 0.
    main = report.get('main', {}).get('primary', {})
    views = {k: np.moveaxis(main[k], axis, -1) for k in ('fit_mask', 'background_valid') if k in main}
    profile = local = None
    if correction is not None:
        span = correction.span
    if model == 'pearson':
        energy = raw.axis_values('E')
        mask = interval_mask(energy, meta['pearson_windows'])
        if correction is None:
            ids = np.flatnonzero(mask)
            span = slice(ids[0], ids[-1] + 1)
        if params['local_fit'] != 'scale':
            local = LocalPearson(energy[span], mask[span], meta['pearson_info'], params)
        profile = meta['pearson_bg_1d'][span], mask[span]
        if raw.data.ndim > 1 or local is not None:
            shape = tuple(n for i, n in enumerate(raw.data.shape) if i != axis) + (raw.data.shape[axis],)
            output = raw.copy_with(data=np.moveaxis(empty_output(shape), -1, axis),
                                   background=np.moveaxis(empty_output(shape), -1, axis),
                                   series={k: empty_output(np.shape(v)) for k, v in raw.series.items()},
                                   meta=meta, warnings=output.warnings, provenance=output.provenance)
        else:
            # A 1-D base result may alias the diagnostics used by attached curves.
            meta['pearson_bg_1d'] = meta['pearson_bg_1d'].copy()
            meta['pearson_res_1d'] = meta['pearson_res_1d'].copy()
            profile = meta['pearson_bg_1d'][span], mask[span]
    fit = _refine(*(np.moveaxis(a, axis, -1) for a in (raw.data, output.background, output.data)),
                  correction, floor, views, profile if raw.data.ndim > 1 else None, local, span)
    series = {}
    for label, residual in output.series.items():
        curve = np.asarray(raw.series[label], dtype=np.float64)
        diag = report.get('series', {}).get(label, {}).get('primary', {})
        if curve.shape != (raw.data.shape[axis],):
            raise ValueError('附带谱与 E 轴不匹配')
        bg = empty_output(curve.shape) if profile is not None else diag['background']
        series[label] = _refine(curve, bg, residual, correction, floor, diag, profile, local, span)
    if report:
        for item in (report['main'], *report['series'].values()):
            primary = item['primary']
            item['base_fit'] = {key: primary.pop(key) for key in ('parameters', 'r2', 'mse', 'boundary', 'success', 'failure_reason')}
        for item, corrected in [(report['main'], fit), *((report['series'][k], v) for k, v in series.items())]:
            item['primary']['success'] = corrected['correction']['success']
    warnings = list(output.warnings)
    provenance = list(output.provenance)
    for key, record in fit.items():
        if key == 'local':
            settings = {k: params[k] for k in ('local_fit', 'local_steps', 'local_shift_ch', 'local_width_ratio', 'neg_penalty')}
            settings['columns'] = ('height', 'shift_channels', 'width_ratio')
            label = '局部拟合'
            provenance.append('local_pearson_v1')
        else:
            settings = dict(asdict(correction.cfg), loss=params['spline_loss'])
            if isinstance(correction, CountCorrection):
                settings.update(upper_windows=meta['window_editor'].get('upper', []),
                                upper_channels=params['upper_channels'], score_cap=correction.score_cap)
            label = '多点修正'
            provenance.append('bounded_count_spline_v1' if isinstance(correction, CountCorrection) else 'bounded_log_spline_v1')
        companions = {k: r[key] for k, r in series.items()}
        meta['zlp_fit'][key] = dict(settings=settings, main=record, series=companions,
                                    axes=[a for a in raw.axes if a != 'E'], span=(span.start, span.stop))
        for name, item in [('数据', record), *companions.items()]:
            failed = item['attempted'] - np.count_nonzero(item['success'])
            hit = np.count_nonzero(item['limited'])
            if failed:
                warnings.append(f'{name} · {failed} 条谱{label}失败（检查基础模型、锚点、计数及噪声支持），保留 NaN')
            if hit:
                warnings.append(f'{name} · {hit} 条谱{label}触限，请复核基础函数或拟合窗')
    meta['unavailable'] = not fit['correction' if correction else 'local']['success'].any()
    return output.copy_with(meta=meta, warnings=warnings, provenance=provenance)
