"""Select a common q band from calibrated elastic intensity, before fitting."""
import numpy as np

from ..block_spec import BlockDefinition, ParamSpec
from ..fit_windows import energy_mev
from ..kernels.npy_io import AxisCoord
from ..kernels.packet_grid import integer, transform_companions
from ..kernels.q_core import core_band, strict_mean
from ..plotting import make_spectra_figure
from ..spectral_tools import number, output_meta


def compute(pkt, params, ctx):
    if ('q' not in pkt.axes or 'E' not in pkt.axes
            or len(pkt.axes) != len(set(pkt.axes)) or len(pkt.axes) != pkt.data.ndim
            or not pkt.data.size):
        raise ValueError('需要实测 q、E 命名轴，且每个轴非空')
    if pkt.meta.get('source_role') == 'alignment_reference' or pkt.background is not None:
        raise ValueError('请用已校零、未扣背底的主样品计数，不使用参考或已拟合结果')
    if not (pkt.meta.get('zlp_axis_rezeroed') or params['verified_zero'] is True):
        raise ValueError('须先校零；仅在已核对输入的绝对零点后勾选外部校零')
    e, _ = energy_mev(pkt)
    axis = pkt.axes.index('q')
    n = pkt.data.shape[axis]
    coord = pkt.coords.get('q', AxisCoord())
    q = coord.values(n)
    if (len(q) != n or not np.isfinite(q).all() or not coord.scale
            or (coord.indices is not None and not np.all(np.diff(coord.indices) == 1))):
        raise ValueError('q 网格有缺口或标尺无效，不能跨缺口选连续段')
    if len(e) != pkt.data.shape[pkt.axes.index('E')] or pkt.coords['E'].indices is not None:
        raise ValueError('需要连续的实测 E 网格')
    half = number(params['core_half_mev'], '核心半宽')
    limit = number(params['support_mev'], '覆盖上限')
    fraction = number(params['core_fraction'], '核心比例')
    start, stop, peak, trace, eligible = core_band(
        pkt.data, axis, pkt.axes.index('E'), e, half_width=half, fraction=fraction,
        support=limit, valid=pkt.meta.get('zlp_valid'))
    count = integer(params['parts'], '等分数', 1)
    index = integer(params['part'], '子段序号')
    if count > stop-start or index > count:
        raise ValueError('等分数不能超过选段通道数，子段序号须为 0 或 1…等分数')
    lo, hi = start, stop
    if index:
        # Match array_split: any remainder goes to the leading groups.
        size, extra = divmod(stop-start, count)
        lo = start + (index-1)*size + min(index-1, extra)
        hi = lo + size + int(index <= extra)
    keep = params['keep_q']
    if not isinstance(keep, bool):
        raise ValueError('保留 q 须为布尔值')

    def project(array, axes, mask):
        if 'q' not in axes:
            return array
        i = axes.index('q')
        view = array[(slice(None),)*i + (slice(lo, hi),)]
        if keep:
            return view
        return np.all(view, axis=i) if mask else strict_mean(view, i)

    haadf, masks, _ = transform_companions(pkt, project)
    axes = [a for a in pkt.axes if keep or a != 'q']
    coords = {k: v for k, v in pkt.coords.items() if k in axes}
    if keep:
        coords['q'] = coord.selected(n, slice(lo,hi))
    info = dict(full=[start,stop], selected=[lo,hi], peak=peak, core=trace,
                eligible=eligible, fraction=fraction, half_mev=half, support_mev=limit,
                source_q=q, unit=coord.unit, keep_q=keep, physical_acceptance=False)
    notes = ['强核心选段只反映散射强度，不代表相同绝对动量。']
    if pkt.series:
        notes.append('附带谱没有 q 索引，不随选段输出。')
    if not eligible.all():
        notes.append(f'{n-int(eligible.sum())} 个 q 未通过校零或共同计数支持检查。')
    how = 'keep' if keep else 'mean'
    return pkt.copy_with(data=project(pkt.data, pkt.axes, False), axes=axes, coords=coords,
                         kind=pkt.kind if keep else 'spectrum_1d' if axes == ['E'] else 'eels_cube',
                         modality=pkt.modality if keep else 'EELS', haadf=haadf, masks=masks, series={},
                         meta={**output_meta(pkt), 'q_core_band':info, 'zlp_axis_rezeroed':True},
                         warnings=[*pkt.warnings,*notes],
                         provenance=[*pkt.provenance, f'q_core_band[{lo}:{hi}] {how}'])


def render(pkt, params, ctx):
    b = pkt.meta['q_core_band']
    lo, hi = b['selected']
    x = np.arange(len(b['core']))
    fig = make_spectra_figure(x, {'共同有效核心':np.where(b['eligible'],b['core'],np.nan)},
        e_label='q 输入通道 (ch)', slot_id='q_core_trace', title='零峰核心 · q 选段',
        shaded_windows=[(lo-.5,hi-.5,'#347F93')], export_name='核心选段')
    if fig.data_arrays:
        fig.data_arrays.update(source_q=b['source_q'], eligible=b['eligible'],
                               selected=(x>=lo)&(x<hi))
    metrics = {'核心最大值通道':b['peak'], '输入 q 范围':f'[{lo}, {hi})',
               '输出':'保留 q' if b['keep_q'] else '等权均值', '通道数':hi-lo}
    return [fig], metrics, 'needs_review', '; '.join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(
    block_id='q_core_band', title='零峰核心选段 · q', category='integrate',
    summary='以实测弹性核心的连续强度段选 q，可等分复核；保留 q 或只消去 q 做严格等权均值，不按候选峰选段。',
    requires_all_axes=['q','E'], native_input=True,
    params=[
        ParamSpec('verified_zero','已核实外部校零',kind='checkbox',default=False,
                  description='仅对已校零的输入启用；不会移动能量轴。'),
        ParamSpec('core_half_mev','核心半宽 (meV)',kind='number',default=5.,min_val=0.),
        ParamSpec('core_fraction','相对最高强度的下限',kind='number',default=.25,min_val=0.,max_val=1.),
        ParamSpec('support_mev','要求正侧完整覆盖至 (meV)',kind='number',default=140.,min_val=0.),
        ParamSpec('keep_q','保留 q 轴（供两种扣底顺序复核）',kind='checkbox',default=True),
        ParamSpec('parts','等分数',kind='number',default=1,min_val=1,step=1),
        ParamSpec('part','子段序号（0 全段；从 1 开始）',kind='number',default=0,min_val=0,step=1),
    ], compute_fn=compute, render_fn=render)
