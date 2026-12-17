"""Positive-loss controls on the exact q set and windows of the primary fit.

The main fit stays position × q × E for the linked viewer. The alternative
order and the single-power control never replace a channel in that grid.
"""
import numpy as np

from .kernels.q_core import strict_mean
from .kernels.toolbox_background import SOLVER_DEFAULTS
from .zlp_controls import solver_name
from .plotting import make_spectra_figure
from .zlp_toolbox import compute_background


def _strict_q_mean(pkt, data):
    return strict_mean(data, pkt.axes.index('q'))


def review(pkt, result, params, selection):
    core = pkt.meta.get('q_core_band')
    if not core or not core['keep_q'] or 'q' not in pkt.axes:
        raise ValueError('顺序复核需要紧接零峰核心选段并保留 q 轴')
    if params.get('background_scope', 'all') != 'all' or params.get('refine'):
        raise ValueError('顺序复核只比较已选全段、未修正的正侧组合；请在上游选 q')
    windows, editor, _ = selection
    if not windows:
        return result  # manual template is waiting for the user's windows
    primary = editor['primary']
    if (len(primary) != 2 or params.get('window_mode') != 'manual'
            or primary[0][1] >= primary[1][0] or primary[0][0] <= core['half_mev']
            or primary[1][1] > core['support_mev'] or len(windows) != 2):
        raise ValueError('复核需手动指定由近到远、分开且位于核心外和共同覆盖内的两段正能锚窗')
    axes = [a for a in pkt.axes if a != 'q']
    averaged = pkt.copy_with(data=_strict_q_mean(pkt, pkt.data), axes=axes,
                             coords={k:v for k,v in pkt.coords.items() if k != 'q'},
                             masks={}, haadf=None, series={}, background=None, warnings=[])
    # Reuse the exact support (including exclusions), not an independently
    # discovered fit on the averaged spectrum.
    pooled = compute_background(averaged, params, {}, method='power-mixture', selection=selection)
    single_params = {**params, **{k:params[solver_name('power', k)] for k in SOLVER_DEFAULTS.get('power', {})}}
    single = compute_background(averaged, single_params, {}, method='power', selection=selection)
    info = result.meta['toolbox_zlp']['main']['primary']
    success_axis = result.meta['toolbox_zlp']['fit_axes'].index('q')
    complete = np.all(info['success'], axis=success_axis)
    pooled_info = pooled.meta['toolbox_zlp']['main']['primary']
    single_info = single.meta['toolbox_zlp']['main']['primary']
    stats = dict(axes=axes, raw=averaged.data, mean_then_fit=pooled.data,
                 fit_then_mean=_strict_q_mean(pkt, result.data), single=single.data,
                 pooled_background=pooled.background, complete=complete,
                 pooled_ok=pooled_info['success'], single_ok=single_info['success'],
                 pooled_boundary=pooled_info['boundary'], single_boundary=single_info['boundary'],
                 pooled_reason=pooled_info['failure_reason'], single_reason=single_info['failure_reason'],
                 physical_acceptance=False)
    result.meta['zlp_fit']['wing_review'] = stats
    result.warnings.extend(f'先均后扣：{note}' for note in pooled.warnings)
    result.warnings.extend(f'单幂对照：{note}' for note in single.warnings)
    if not complete.all():
        result.warnings.append('部分位置逐 q 拟合不全，先扣后均保持缺测，不对成功子集重加权。')
    result.warnings.append('两种顺序及单幂均须复核；仅在一种顺序下出现的弱峰不能独立确证。')
    return result


def render_review(pkt, review):
    core = pkt.meta['q_core_band']
    lo, hi = core['selected']
    metrics = {'输入 q 范围':f'[{lo}, {hi})', '位置数':int(review['complete'].size),
               '逐 q 完整位置':int(review['complete'].sum()),
               '先均后扣成功':int(review['pooled_ok'].sum()),
               '先均后扣触边':int(review['pooled_boundary'].sum()),
               '单幂成功':int(review['single_ok'].sum())}
    axes = review['axes']
    def trace(arr):
        # The same positions contribute to every comparison. Even one failed
        # fit masks its aggregate rather than silently changing the sample.
        for ax in reversed([i for i,a in enumerate(axes) if a != 'E']):
            arr = strict_mean(arr, ax)
        return arr
    curves = {label:trace(review[key]) for label,key in (
        ('先均后扣','mean_then_fit'), ('先扣后均','fit_then_mean'), ('单幂 · 先均后扣','single'))}
    if not any(np.isfinite(c).any() for c in curves.values()):
        return [], metrics
    fig = make_spectra_figure(pkt.axis_values('E'), curves, slot_id='wing_orders',
        title=f'正能翼 · q [{lo}, {hi}) · 全位置严格均值', e_label=pkt.axis_label('E'),
        e_range=tuple(v/pkt.meta['toolbox_zlp']['energy_to_mev'] for v in
                      (pkt.meta['window_editor']['primary'][0][0], pkt.meta['window_editor']['primary'][1][1])),
        export_name='扣底顺序')
    if fig.data_arrays:
        for key in ('raw','mean_then_fit','fit_then_mean','single','pooled_background',
                    'complete','pooled_ok','single_ok','pooled_boundary','single_boundary'):
            fig.data_arrays[key] = np.asarray(review[key])
        for a in axes:
            fig.data_arrays['axis_'+a] = pkt.axis_values(a)
        fig.data_arrays['selected_q'] = pkt.axis_values('q')
        fig.data_description.update(wing_axes=axes, input_q_range=[lo,hi], physical_acceptance=False)
    return [fig], metrics
