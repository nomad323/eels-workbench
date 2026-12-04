"""Per-spectrum scientific normalization, not a display option."""
import numpy as np

from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.kernels.large_arrays import empty_output
from workbench.kernels.spectral import _spectrum_tiles
from workbench.spectral_tools import ev_axis, integral_plan, last_e, mean_figure, output_meta, window_ev


def compute(pkt, params, ctx):
    mode = params['method']
    if mode not in ('sum', 'peak', 'background_sum'):
        raise ValueError('未知归一化方式')
    bg = pkt.background
    if bg is not None and bg.shape != pkt.data.shape:
        raise ValueError('背景与主谱不同网格，不能同步归一化')
    if mode == 'background_sum' and bg is None:
        raise ValueError('背景积分归一化需要上游拟合背景，不会改用原谱')
    spectra = last_e(pkt, pkt.data)
    backgrounds = last_e(pkt, bg) if bg is not None else None
    source = backgrounds if mode == 'background_sum' else spectra
    bounds = window_ev(params['range_ev'])
    plan = select = None
    if bounds:
        e = ev_axis(pkt)
        if e[0] > e[-1]:
            e, source = e[::-1], source[..., ::-1]
        plan = integral_plan(e, bounds)
        if mode == 'peak':
            select = (bounds[0] <= e) & (e <= bounds[1])
            if not select.any():
                raise ValueError('峰值窗内无实测通道中心')
    data = empty_output(spectra.shape)
    back = empty_output(spectra.shape) if bg is not None else None
    factors = empty_output(spectra.shape[:-1])
    failures = 0
    for k in _spectrum_tiles(spectra.shape):
        s = source[k]
        if mode == 'peak':
            use = s if select is None else s[..., select]
            divisor = np.where(np.all(np.isfinite(use), axis=-1), np.max(use, axis=-1), np.nan)
        else:
            divisor = plan.apply(s) if plan else np.sum(s, axis=-1, dtype=np.float64)
        valid = np.isfinite(divisor) & (divisor > 0)
        failures += int(valid.size - np.count_nonzero(valid))
        factors[k] = divisor
        denom = np.where(valid, divisor, np.nan)[..., None]
        def normalize(values):
            with np.errstate(invalid='ignore', over='ignore'):
                result = np.divide(values, denom, dtype=np.float64)
            return np.where(np.isfinite(result), result, np.nan)
        data[k] = normalize(spectra[k])
        if back is not None:
            back[k] = normalize(backgrounds[k])
    axis = pkt.axes.index('E')
    notes = [f'{failures} 条谱分母缺测、非有限或非正，保留整谱 NaN。'] if failures else []
    return pkt.copy_with(data=np.moveaxis(data, -1, axis), background=np.moveaxis(back, -1, axis) if back is not None else None,
                         series={}, advisor_hints={}, meta={**output_meta(pkt), 'normalization_factor': factors,
                         'intensity_unit': 'relative', 'normalization_failed': failures}, warnings=pkt.warnings + notes,
                         provenance=pkt.provenance + [f'spectrum_normalize:{mode}:{bounds}'])


def render(pkt, params, ctx):
    fig = mean_figure(pkt, 'normalized_spectrum', '归一化谱', '相对强度')
    return [fig], {'失败谱数': pkt.meta['normalization_failed'], '分母方式': params['method']}, \
        'needs_review' if pkt.warnings else 'ok', '; '.join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(block_id='spectrum_normalize', title='归一化', category='integrate', requires_all_axes=['E'],
    summary='每条谱除以自身积分、正峰高或拟合背景积分，可指定能窗；同步缩放背景，保留负值。改变科学数组而非显示权重，不代表绝对剂量标定。',
    produces_desc='保留所有轴的相对强度谱', params=[
        ParamSpec('method', '分母', kind='select', default='sum', options=[{'value': k, 'label': v} for k, v in
                  [('sum','原谱积分'), ('peak','原谱正峰高'), ('background_sum','拟合背景积分')]]),
        ParamSpec('range_ev', '能窗 eV（起点..终点，空=全谱）', kind='text', default='')],
    native_input=True, compute_fn=compute, render_fn=render)
