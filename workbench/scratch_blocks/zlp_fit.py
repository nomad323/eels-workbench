"""One window-fit entry point. Legacy IDs remain executable, not new menu items."""
import numpy as np

from ..block_spec import BlockDefinition
from ..blocks.spectral_blocks import _compute_pearson_bg, _preview_pearson_bg, _render_pearson_bg
from ..kernels.toolbox_background import SOLVER_DEFAULTS
from ..vacuum_zlp import compute_vacuum
from ..zlp_controls import parameters, solver_name
from ..zlp_models import MODELS, UNIFIED, model_of
from ..zlp_q_profiles import fit_by_q
from ..zlp_refinement import prepare_correction, refine_packet
from ..zlp_selection import select_windows
from ..zlp_toolbox import compute_background, render_background


def compute(pkt, params, ctx):
    if pkt.meta.get('source_role') == 'alignment_reference':
        raise ValueError('零峰绑定只用于能量对齐，不作为拟合输入')
    model = model_of(UNIFIED, params)
    # Never interpret an upstream model as the current fit (including a paused result).
    clean = {k: v for k, v in pkt.meta.items() if not k.startswith('pearson_') and
             k not in ('zlp_fit', 'toolbox_zlp', 'pl_info', 'window_editor')}
    pkt = pkt.copy_with(meta=clean, background=None)
    selection = select_windows(pkt, params)
    correction = prepare_correction(selection, params, model)
    local = model == 'pearson' and params['local_fit'] != 'scale'
    if local and params['pearson_by_q'] and 'q' in pkt.axes and selection[0]:
        return fit_by_q(pkt, selection, lambda part, selected:
                        _compute_selected(part, params, ctx, model, selected, correction, local))
    return _compute_selected(pkt, params, ctx, model, selection, correction, local)


def _compute_selected(pkt, params, ctx, model, selection, correction, local):
    if model == 'pearson':
        if 'preview_source' in ctx:
            result = _preview_pearson_bg(ctx['preview_source'], pkt, params, pooled=ctx.get('preview_pool'), selection=selection)
        elif (local or correction is not None) and pkt.data.ndim > 1:
            # The finite pooled trace is already available from window discovery.
            trace = pkt.copy_with(data=selection[1]['y'], axes=['E'], haadf=None, masks={}, series={})
            result = _compute_pearson_bg(trace, params, ctx, selection=selection)
            if result.meta.get('unavailable'):
                result = pkt.copy_with(series={}, meta=result.meta, warnings=result.warnings)
        else:
            result = _compute_pearson_bg(pkt, params, ctx, selection=selection)
    elif model == 'vacuum':
        result = compute_vacuum(pkt, params, ctx, selection=selection)
    else:
        method = model
        if model == 'power':
            if params['power_mode'] not in ('single', 'mixture'):
                raise ValueError('未知幂律形式')
            if params['power_mode'] == 'mixture':
                method = 'power-mixture'
        overrides = {k: params[solver_name(model, k)] for k in SOLVER_DEFAULTS.get(method, {})}
        result = compute_background(pkt, {**params, **overrides}, ctx, method=method, selection=selection)
    result.meta['zlp_fit'] = dict(model=model, physical_acceptance=False)
    if (model == 'power' and params['power_mode'] == 'mixture' and params.get('wing_review')
            and not ctx.get('local_fit_preview') and selection[0]):
        from ..wing_review import review
        result = review(pkt, result, params, selection)
    if (local or correction is not None) and not result.meta.get('unavailable'):
        result = refine_packet(pkt, result, correction, model, params)
    return result


def render(pkt, params, ctx):
    report = pkt.meta['zlp_fit']
    model = report['model']
    if 'correction' not in report and 'local' not in report:
        renderer = _render_pearson_bg if model == 'pearson' else render_background
        figures, metrics, status, reason = renderer(pkt, params, ctx)
    else:
        figures, reason = [], '; '.join(pkt.warnings)
        status = 'needs_review' if reason or pkt.meta.get('unavailable') else 'ok'
        metrics = {}
        for key, label in [('local', '局部拟合'), ('correction', '多点修正')]:
            if key not in report:
                continue
            fit = report[key]['main']
            metrics[label] = f"{np.count_nonzero(fit['success'])}/{fit['attempted']}"
            metrics['局部触边' if key == 'local' else '倍率触限'] = int(fit['limited'].sum())
            if key == 'correction':
                metrics['节点'] = fit['coefficients'].shape[-1]
    if model == 'pearson' and 'pearson_info' in pkt.meta:
        metrics['峰形 β'] = pkt.meta['pearson_info']['beta']
    metrics.update({'方法': MODELS[model][1], '保护区': len(pkt.meta['window_editor'].get('protected', [])), '物理确认': '未验证'})
    if pkt.meta.get('toolbox_zlp', {}).get('method') == 'power-mixture':
        metrics['方法'] = '正能侧非负幂律组合'
    if 'q_profiles' in report:
        metrics['方法'] = '按 q 定形 + 有界局部拟合'
        metrics['平顶 q 数'] = sum(item is not None and item['beta'] != 2. for item in report['q_profiles'])
    elif 'local' in report:
        metrics['方法'] = '均谱定形 + 有界局部拟合'
    if 'wing_review' in report:
        from ..wing_review import render_review
        controls, comparison = render_review(pkt, report['wing_review'])
        figures.extend(controls)
        metrics.update(comparison)
    return figures, metrics, status, reason


BLOCK_SPEC = BlockDefinition(
    block_id=UNIFIED, title='零峰拟合', category='zlp',
    summary='B(E)=基础函数 × exp(平滑修正)，默认不修正。已校零振动谱正能翼推荐 Power 非负组合与顺序复核。Pearson 可选逐谱峰心和峰宽、按 q 定形及广义平顶；支持保护区、自动避峰及多点约束。',
    requires_all_axes=['E'], params=parameters(), native_input=True,
    produces_desc='原谱、背景和有符号净谱；多点模式仅在拟合包络内有效。', compute_fn=compute, render_fn=render)
