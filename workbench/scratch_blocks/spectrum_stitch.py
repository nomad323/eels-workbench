"""Two-branch finite-band energy stitching. No project runtime/data dependency."""
import numpy as np
from scipy.sparse import csr_matrix

from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.fit_windows import pooled_spectrum
from workbench.kernels.large_arrays import empty_output
from workbench.kernels.npy_io import AxisCoord
from workbench.kernels.spectral import _spectrum_tiles
from workbench.kernels.vacuum_background import strict_interp
from workbench.plotting import make_spectra_figure
from ..kernels.packet_grid import integer
from workbench.spectral_tools import band_edges, ev_axis, last_e, mean_figure, number, output_meta


def _grid_check(p, r):
    axes = [a for a in p.axes if a != 'E']
    if 'E' not in r.axes or set(r.axes) != set(p.axes):
        raise ValueError('拼谱的非 E 命名轴须相同；请先积分或配准')
    for a in axes:
        pc, rc = p.coords.get(a), r.coords.get(a)
        if pc != rc or p.data.shape[p.axes.index(a)] != r.data.shape[r.axes.index(a)]:
            raise ValueError(f'{a} 网格不一致；拼谱不做空间、帧或动量配准')
    if set(p.masks) != set(r.masks) or any(not np.array_equal(p.masks[k], r.masks[k]) for k in p.masks):
        raise ValueError('分支掩膜不同；请先选择相同支持域')
    if p.meta.get('intensity_unit') != r.meta.get('intensity_unit'):
        raise ValueError('两路强度口径不一致，请先统一归一化方法')
    if (p.background is None) != (r.background is None):
        raise ValueError('一路含拟合背景另一路没有；不能混拼净残差与原谱')
    for pkt in (p,r):
        if pkt.background is not None and pkt.background.shape != pkt.data.shape:
            raise ValueError('背景与科学数组须在同一网格')
        if pkt.meta.get('source_role') == 'alignment_reference':
            raise ValueError('校零绑定不提供拼谱强度')


def _guide(pkt):
    e = ev_axis(pkt)
    raw = pooled_spectrum(pkt)
    step = abs((e[-1]-e[0]) / (len(e)-1))
    if e[0] > e[-1]:
        e, raw = e[::-1], raw[::-1]
    return e, raw / step, step


def _fit(a, y, b, v, step, params):
    bound = number(params['search_ev'], '自动能移范围')
    trials = integer(params['shift_trials'], '位移采样数', 3)
    minimum = integer(params['min_pairs'], '最少重叠点', 2)
    if bound == -1:  # default, in channels rather than a borrowed experimental eV setting
        overlap = min(a[-1], b[-1]) - max(a[0], b[0])
        bound = min(step, max(0., (overlap - (minimum-1)*step)/2))
    if bound < 0 or trials % 2 == 0 or trials > 101:
        raise ValueError('位移范围须非负或 -1（自动一通道），采样数须为 3–101 的奇数')
    # Fixed comparison support for every trial: moving out of range must not improve the score.
    lo, hi = max(a[0], b[0]+bound), min(a[-1], b[-1]-bound)
    if hi <= lo:
        return None
    x = np.arange(int(np.floor((hi-lo)/step))+1) * step + lo
    target = strict_interp(a, y, x)
    shifts = sorted(np.linspace(-bound, bound, trials), key=abs) if bound else [0.]
    keep = np.isfinite(target)
    for shift in shifts:
        keep &= np.isfinite(strict_interp(b, v, x-shift))
    if np.count_nonzero(keep) < minimum:
        return None
    x, target = x[keep], target[keep]
    best = None
    for shift in shifts:
        ref = strict_interp(b, v, x-shift)
        power = ref @ ref
        scale = (ref @ target) / power if power > 0 else np.nan
        if not np.isfinite(scale) or scale <= 0:
            continue
        residual = target - scale * ref
        mse = np.mean(residual**2)
        if np.isfinite(mse) and (best is None or mse < best[0]):
            # For equally good seams, prefer the middle of the supported overlap.
            mid = (x[0]+x[-1])/2
            j = np.lexsort((np.abs(x-mid), np.abs(residual)))[0]
            best = mse, float(shift), float(scale), float(x[j]), len(x)
    return best


def _weights(e, edges, pieces):
    """Sparse overlap lengths / native bin width. Never multiply unrelated NaNs by zero."""
    low, high = band_edges(e)
    native = np.linspace(low, high, len(e)+1)
    de = (high-low)/len(e)
    rows, cols, vals = [], [], []
    for lo, hi in pieces:
        # Break each owned interval at both grids' boundaries; O(Nsrc + Ndst), not a dense kernel.
        cuts = np.unique(np.concatenate(([lo,hi], native[(native>lo)&(native<hi)], edges[(edges>lo)&(edges<hi)])))
        width = np.diff(cuts)
        good = width > np.finfo(float).eps * max(abs(low), abs(high), abs(edges[-1]), abs(edges[0])) * 8
        mid = (cuts[:-1]+width/2)[good]
        rows.extend(np.searchsorted(edges, mid, side='right')-1)
        cols.extend(np.searchsorted(native, mid, side='right')-1)
        vals.extend(width[good]/de)
    return csr_matrix((vals, (rows,cols)), shape=(len(edges)-1,len(e)))


def _merge(p, r, wa, wb, gain, attr):
    a = last_e(p, getattr(p,attr))
    order = [r.axes.index(ax) for ax in p.axes if ax != 'E'] + [r.axes.index('E')]
    b = np.transpose(getattr(r,attr), order)
    if p.coords['E'].scale < 0: a = a[..., ::-1]
    if r.coords['E'].scale < 0: b = b[..., ::-1]
    out = empty_output((*a.shape[:-1],wa.shape[0]))
    for k in _spectrum_tiles((*a.shape[:-1], max(a.shape[-1], b.shape[-1], out.shape[-1]))):
        aa, bb = a[k], b[k]
        merged = wa @ aa.reshape(-1,aa.shape[-1]).T + gain * (wb @ bb.reshape(-1,bb.shape[-1]).T)
        out[k] = np.where(np.isfinite(merged), merged, np.nan).T.reshape((*aa.shape[:-1],wa.shape[0]))
    return np.moveaxis(out, -1, p.axes.index('E'))


def compute(pkt, params, ctx):
    ref_id = params['ref_node_id']
    if pkt.meta.get('source_role') == 'alignment_reference':
        raise ValueError('校零绑定不提供拼谱强度')
    if not ref_id:
        return pkt.copy_with(meta={**output_meta(pkt), 'unavailable': True},
                             warnings=pkt.warnings + ['请选择第二路谱分支。'])
    ref = ctx.get('node_packets', {}).get(ref_id)
    if ref is None:
        raise ValueError('第二路谱不可用')
    if ref.meta.get('source_role') == 'alignment_reference':
        raise ValueError('校零绑定不提供拼谱强度')
    a, y, da = _guide(pkt)
    b, v, db = _guide(ref)
    mode = params['stitch_mode']
    diag = dict(a=a, y=y, b=b, v=v, shift=0., gain=1., join=None, metrics={})
    meta = {**output_meta(pkt), 'stitch': diag}
    warnings = list(dict.fromkeys(pkt.warnings + ref.warnings))
    provenance = pkt.provenance + [f'spectrum_stitch:{mode}:ref={ref_id} ({ref.sample_id})']
    if pkt.data.ndim > 1 or ref.data.ndim > 1:
        warnings.append('预览及自动匹配使用各路有效均谱；请核对配准、采集口径及各能量的有效像素是否相同。')
    def overlay(reason):
        return pkt.copy_with(series={}, meta={**meta, 'unavailable': True}, warnings=warnings+[reason], provenance=provenance)

    if mode == 'manual':
        diag.update(shift=number(params['shift_ev'],'第二路位移'), gain=number(params['gain'],'第二路倍率'))
        if diag['gain'] <= 0:
            raise ValueError('第二路倍率须为正')
        join_pct = number(params['join_pct'], '手动接缝位置')
        if not 0 <= join_pct <= 100:
            raise ValueError('手动接缝须在当前重叠范围的 0–100% 内')
        meta['stitch_editor'] = {**editor_state(diag), 'join_pct': join_pct}
    elif mode == 'auto':
        if max(a[0],b[0]) >= min(a[-1],b[-1]):
            return overlay('两谱无共同采样能区：按原标尺同时展示，不填隙或自动移谱。')
        _grid_check(pkt, ref)
        fit = _fit(a,y,b,v,max(da,db),params)
        if fit is None:
            return overlay('重叠区共同有效点不足或无法得到正倍率；显示两条原谱，不生成拼谱。')
        mse, diag['shift'], diag['gain'], diag['join'], n = fit
        diag['metrics'] = {'重叠配对数': n, '重叠 RMSE（强度/eV）': float(np.sqrt(mse))}
    else:
        raise ValueError('未知拼谱模式')
    b = b + diag['shift']
    if not np.isfinite(b).all() or np.any(np.diff(b) <= 0):
        raise ValueError('位移过大：无法用浮点坐标分辨第二路能量通道')
    lo, hi = max(a[0], b[0]), min(a[-1], b[-1])
    if lo >= hi:
        return overlay('两谱无共同采样能区：同时展示两段，不补缺口、不生成连续谱。')
    if mode == 'manual':
        _grid_check(pkt, ref)
        diag['join'] = lo + (hi-lo)*join_pct/100
    join = diag['join']
    al, ar = band_edges(a); bl, br = band_edges(b)
    left, right = min(al, bl), max(ar, br)
    # Packet coordinates are affine. Use full output bins only, never silently upsample to the finest grid.
    step = max(da, db)
    size = int(np.floor(np.nextafter((right-left)/step, np.inf)))
    if size < 2:
        return overlay('共同网格不足两个完整输出通道；只显示两路输入。')
    edges = left + step*np.arange(size+1)
    cuts = np.unique(np.clip([left,al,ar,bl,br,join,edges[-1]], left, edges[-1]))
    pieces = [[],[]]
    for l,h in zip(cuts,cuts[1:]):
        m = (l+h)/2
        has_a, has_b = al <= m <= ar, bl <= m <= br
        first = has_a and (not has_b or ((m < join) == (al <= bl)))
        pieces[0 if first else 1].append((l,h))
    wa, wb = _weights(a,edges,pieces[0]), _weights(b,edges,pieces[1])
    data = _merge(pkt, ref, wa, wb, diag['gain'], 'data')
    bg = _merge(pkt, ref, wa, wb, diag['gain'], 'background') if pkt.background is not None else None
    coords = pkt.copy_with().coords
    coords['E'] = AxisCoord(step, left+step/2, 'eV')
    diag['metrics'].update({'输出步长 eV': step, '高端未纳入尾宽 eV': max(0.,right-edges[-1])})
    return pkt.copy_with(data=data, coords=coords, background=bg, series={}, lowloss_ref=None, advisor_hints={},
                         meta=meta, warnings=warnings, provenance=provenance)


def editor_state(diag):
    """Bounded display-only traces; skip-bucket NaNs still break the drawn path."""
    def trace(e, y):
        indices = np.unique(np.linspace(0, len(e)-1, min(len(e), 800), dtype=int))
        vals = [float(y[i]) if np.all(np.isfinite(y[j:i+1])) else None for j,i in zip(np.r_[0,indices[:-1]+1], indices)]
        return {'x': e[indices].tolist(), 'y': vals}
    return {'primary': trace(diag['a'],diag['y']), 'second': trace(diag['b'],diag['v']),
            'shift':diag['shift'], 'gain':diag['gain']}


def render(pkt, params, ctx):
    d = pkt.meta.get('stitch')
    if d is None:
        return [], {}, 'needs_review', '; '.join(pkt.warnings)
    a, b = d['a'], d['b']+d['shift']
    x = np.union1d(a,b)
    curves = {'主谱': strict_interp(a,d['y'],x), '第二路': strict_interp(b,d['v'],x)*d['gain']}
    fig = make_spectra_figure(x, curves, slot_id='stitch_inputs', title='拼谱对照 · 两路有效均谱',
                              e_label='能量损失 (eV)', y_label_override='强度 / eV')
    figures = [fig]
    if not pkt.meta.get('unavailable'):
        figures.append(mean_figure(pkt,'stitched_spectrum','拼接结果','强度 / 输出通道'))
    metrics = {**d['metrics'], '倍率':d['gain'], '位移 eV':d['shift'], '接缝 eV':d['join']}
    return figures, metrics, 'needs_review' if pkt.warnings else 'ok', '; '.join(pkt.warnings)


BLOCK_SPEC = BlockDefinition(show_local_eels=False,block_id='spectrum_stitch', title='拼谱', category='integrate', requires_all_axes=['E'],
    summary='选择第二路已配准的谱。手动拖动第二条谱（横向能移、纵向倍率）；自动在共同实测能区最小化均谱密度差。无重叠仅同时展示，不填隙。以较粗步长按通道重叠份额拼接，输出每通道强度。',
    produces_desc='保留非能量轴；无重叠或匹配失败仅供对照，不传递伪拼谱', params=[
        ParamSpec('ref_node_id','第二路谱分支',kind='node_ref',default=''),
        ParamSpec('stitch_mode','拼谱模式',kind='select',default='auto',options=[{'value':'auto','label':'自动 · 重叠最小二乘'},{'value':'manual','label':'手动 · 拖动第二路'}]),
        ParamSpec('shift_ev','手动能移 (eV)',kind='number',default=0.),
        ParamSpec('gain','手动强度倍率 (>0)',kind='number',default=1.,min_val=0),
        ParamSpec('join_pct','手动接缝（重叠范围 %）',kind='number',default=50.,min_val=0,max_val=100),
        ParamSpec('search_ev','搜索 ±eV（−1=自动一通道，0=固定）',kind='number',default=-1.,min_val=-1),
        ParamSpec('shift_trials','位移采样数 (奇数)',kind='number',default=21,min_val=3,max_val=101,step=2,advanced=True),
        ParamSpec('min_pairs','最少重叠配对点',kind='number',default=3,min_val=2,step=1,advanced=True)],
    native_input=True, compute_fn=compute, render_fn=render)
