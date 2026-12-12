"""Finite measured-band log-ratio thickness with a user-defined elastic window."""
import numpy as np

from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.plotting import make_image_figure, make_spectra_figure
from workbench.spectral_tools import band_edges, ev_axis, integral_plan, last_e, number, output_meta, window_ev


def compute(pkt, params, ctx):
    if pkt.background is not None or pkt.meta.get('kk_mode'):
        raise ValueError('测厚需含完整零峰和非弹性强度的低损谱；不能用已扣背底残差或去卷积/KK 结果')
    e = ev_axis(pkt)
    s = last_e(pkt, pkt.data)
    if e[0] > e[-1]:
        e, s = e[::-1], s[..., ::-1]
    if not e[0] < 0 < e[-1]:
        raise ValueError('请提供覆盖零点两侧的已校零低损谱')
    half = number(params['half_ev'], '零峰半宽')
    lam = number(params['lambda_nm'], 'λ')
    if min(lam, half) < 0:
        raise ValueError('零峰半宽和 λ 不能为负')
    if half == 0:
        return pkt.copy_with(meta={**output_meta(pkt), 'unavailable': True},
                             warnings=pkt.warnings + ['请指定零峰积分半宽 (eV)；尚未计算厚度。'])
    band = window_ev(params['total_ev']) or band_edges(e)
    if band[0] > -half or band[1] < half or band == (-half, half):
        raise ValueError('总能窗须覆盖且大于整个零峰窗')
    zero = integral_plan(e, (-half, half)).apply(s)
    total = integral_plan(e, band).apply(s)
    valid = np.isfinite(total) & np.isfinite(zero) & (zero > 0) & (total >= zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        tau = np.where(valid, np.log(total) - np.log(zero), np.nan)
    axes = [a for a in pkt.axes if a != 'E']
    failures = int(valid.size - np.count_nonzero(valid))
    warnings = pkt.warnings + ([f'{failures} 条谱缺测、I0 ≤ 0 或 It < I0；不裁成零厚度。'] if failures else [])
    report = dict(tau=tau, I0=zero, It=total, valid=valid, failures=failures, total_ev=band, lambda_nm=lam)
    return pkt.copy_with(data=np.asarray(tau * lam) if lam else tau, axes=axes, coords={a: c for a,c in pkt.coords.items() if a != 'E'},
                         kind='thickness', series={}, background=None, lowloss_ref=None, advisor_hints={}, warnings=warnings,
                         meta={**output_meta(pkt), 'logratio': report, 'intensity_unit': 'nm' if lam else 't/lambda'},
                         provenance=pkt.provenance + [f'finite_band_logratio:half_eV={half}:band={band}:lambda_nm={lam}'])


def render(pkt, params, ctx):
    if pkt.meta.get('unavailable'):
        return [], {}, 'needs_review', '; '.join(pkt.warnings)
    r = pkt.meta['logratio']
    # Never average thicknesses, frames or momenta for the preview. Keep full packet for downstream.
    view = [a for a in pkt.axes if a in ('x','y','z')][-2:] or pkt.axes[-2:]
    fixed = [a for a in pkt.axes if a not in view]
    k = tuple(slice(None) if a in view else 0 for a in pkt.axes)
    suffix = ' · ' + ', '.join(a+'=0' for a in fixed) if fixed else ''
    def figure(values, label, slot):
        data = values[k]
        if len(view) == 1:
            ax = view[0]
            fig = make_spectra_figure(pkt.axis_values(ax), {label: data}, slot_id=slot, title=label+suffix,
                                      e_label=pkt.axis_label(ax), y_label_override=label)
        elif len(view) == 2:
            y, x = view
            fig = make_image_figure(data, slot_id=slot, title=label+suffix, x_vals=pkt.axis_values(x), y_vals=pkt.axis_values(y),
                                    x_label=pkt.axis_label(x), y_label=pkt.axis_label(y), cmap='viridis')
        else:
            fig = make_image_figure(np.asarray(data).reshape(1,1), slot_id=slot, title=f'{label}: {data:.5g}',
                                    x_label='单谱', y_label='单谱', cmap='viridis')
        if fig.data_arrays:
            fig.data_arrays.update({key: np.atleast_1d(r[key][k]) for key in ('I0','It','valid')})
            fig.data_description['array_meanings'].update(I0='零峰窗计数', It='实测总窗计数', valid='log-ratio 有效域')
        return fig
    figures = [figure(r['tau'], '有限带表观 t/λ', 'relative_thickness')]
    if r['lambda_nm']:
        figures.append(figure(pkt.data, '条件厚度 (nm)', 'conditional_thickness_nm'))
    return figures, {'无效谱数': r['failures'], '总能窗 eV': str(r['total_ev']), '未测能尾': '未外推'}, \
        'needs_review' if pkt.warnings else 'ok', '; '.join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(show_local_eels=False,block_id='logratio_thickness', title='测厚 · Log-ratio', category='physics', requires_all_axes=['E'],
    summary='有限带表观 t/λ=ln(It/I0)。逐谱积分完整低损谱和零峰窗，移除 E 轴；仅给定独立 λ 时换算条件厚度 nm，不推断材质或修补未测能尾。',
    produces_desc='逐位置/逐帧/逐 q 的表观厚度；有 q 时不等同全收集角测厚', params=[
        ParamSpec('half_ev','零峰半宽 (eV，0=待指定)',kind='number',default=0.,min_val=0),
        ParamSpec('total_ev','总能窗 eV（起点..终点，空=全实测）',kind='text',default=''),
        ParamSpec('lambda_nm','平均自由程 λ (nm，0=只报 t/λ)',kind='number',default=0.,min_val=0)],
    native_input=True, compute_fn=compute, render_fn=render)
