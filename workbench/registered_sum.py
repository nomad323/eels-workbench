"""HAADF-guided group reductions; stream members, never an aligned input volume."""
from itertools import product
import math

import numpy as np

from .fit_jobs import fit_checkpoint

from . import spectral_registration as reg
from .block_spec import ParamSpec
from .kernels.large_arrays import empty_output
from .kernels.packet_grid import companion_axes, transformed_meta


def enabled(params):
    value = params.get('register_members', False)
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError('聚合前配准开关须为布尔值')
    return value


def controls(temporal=False, *, label='聚合前校准 ZLP / 配准谱', description=None, default=False):
    time_params = [
        ParamSpec("reference_frame", "跨 t 配准参考帧", kind="number", default=0, min_val=0, step=1, advanced=True),
        ParamSpec("spatial_align_axes", "跨 t 空间配准方向", kind="select", default="both", advanced=True, options=[
            {"value": "both", "label": "双向平移 (x + y)"},
            {"value": "x", "label": "仅 x 方向平移 (固定 y=0)"},
            {"value": "y", "label": "仅 y 方向平移 (固定 x=0)"},
            {"value": "none", "label": "不平移空间网格 (dx=0, dy=0)"}]),
        ParamSpec("max_shift", "跨 t 空间搜索半径 (px；−1 自动)", kind="number", default=-1, min_val=-1, step=1, advanced=True,
                  description="各轴上限为对应输入轴像素数的一半（向下取整）；非负值可进一步缩小上限。"),
    ] if temporal else []
    return [ParamSpec('register_members', label, kind='checkbox', default=default,
                      description=description or '默认用 Pseudo-Voigt 泊松最大似然 + 4D 亮场解耦消除组内 ZLP 漂移（互相关作为备用方法）；合并不同物理位置或高损谱前请确认。'),
            *reg.registration_params(), *time_params]


class _Field:
    """One named input/output; totals and exposure counts for ONE output cell."""
    def __init__(self, array, axes, loc, shape, dropped, roi, mask=False, keep_counts=False):
        self.array = array
        self.axes = axes
        self.index = tuple(None if a in ('q', 'E') else loc.index(a) for a in axes)
        payload = [a for a in axes if a in ('q', 'E')]
        self.transpose = payload == ['E', 'q']
        if self.transpose:
            payload.reverse()
        self.has_q = 'q' in payload
        self.roi = roi if self.has_q else slice(None)
        self.reduce = tuple(i for i,a in enumerate(payload) if a in dropped)
        self.payload = [a for a in payload if a not in dropped]
        sizes = dict(zip(axes, array.shape))
        if self.has_q:
            sizes['q'] = len(range(*roi.indices(sizes['q'])))
        self.num_bins = math.prod(sizes[a] for a in payload if a in dropped)
        self.tail = tuple(sizes[a] for a in self.payload)
        self.out = empty_output(shape + self.tail, bool if mask else np.float64)
        self.counts_out = empty_output(shape + self.tail, np.float64) if keep_counts else None
        self.mask = mask

    def get(self, pos):
        a = np.asarray(self.array[tuple(slice(None) if i is None else pos[i] for i in self.index)])
        return a.T if self.transpose else a

    def start(self):
        self.total = np.zeros(self.tail)
        self.count = np.zeros(self.tail, np.intp)

    def add(self, a):
        if self.has_q:
            a = a[self.roi]
        good = np.isfinite(a) & a.astype(bool) if self.mask else np.isfinite(a)
        self.count += good.sum(axis=self.reduce)
        if not self.mask:
            self.total += np.sum(a, axis=self.reduce, where=good, dtype=np.float64)

    def finish(self, cell, members, strict, mean):
        valid = self.count == members*self.num_bins if strict else self.count > 0
        if self.counts_out is not None:
            self.counts_out[cell] = np.where(valid, self.count.astype(np.float64), 0.0)
        if self.mask:
            self.out[cell] = valid
        elif mean:
            self.out[cell] = np.divide(self.total, self.count, out=np.full(self.tail, np.nan), where=valid)
        else:
            self.out[cell] = np.where(valid, self.total, np.nan)

    def result(self, loc, axes, dropped, *, counts=False):
        # A shared spatial HAADF must stay static, not become plausible-looking
        # measured t frames after pooling. A q mask can depend on local warps.
        keep = [a for a in loc if a not in dropped and (a in self.axes or self.has_q)]
        key = tuple(slice(None) if a in keep else 0 for a in loc)
        names = keep + self.payload
        src = self.counts_out if counts else self.out
        return np.asarray(src[key]).transpose([names.index(a) for a in axes if a in names])


def reduce_groups(pkt, factors, dropped, roi, mode, params, coords, membership=None, *, return_counts=False):
    """Group by existing spatial membership; HAADF intensity is not a new spatial warp.

    t, when present here, is retained independently. An integration consuming t
    must first register *images* via frame_stack, not pretend time is a pixel.
    """
    if mode not in ('mean_valid', 'sum_valid', 'sum', 'mean'):
        raise ValueError('未知的配准聚合方式')
    if 'E' not in pkt.axes:
        raise ValueError('聚合前谱配准需要含 E 轴的 EELS 数据；普通聚合可关闭配准。')
    cfg = reg.settings(pkt, params)
    if pkt.haadf is None and cfg['method'] == 'cross_correlation':
        raise ValueError('互相关配准聚合需要同网格 HAADF 与 EELS；可切换为 Pseudo-Voigt 分布配准或关闭配准。')
    if pkt.background is not None and pkt.background.shape != pkt.data.shape:
        raise ValueError('背景网格不匹配，不能同步配准聚合')
    loc = [a for a in pkt.axes if a not in ('q', 'E')]
    sizes = tuple(pkt.data.shape[pkt.axes.index(a)] for a in loc)
    steps = tuple(factors.get(a, 1) for a in loc)
    shape = tuple(n//f for n,f in zip(sizes, steps))
    members = math.prod(steps)
    strict, mean = mode in ('mean', 'sum'), mode in ('mean', 'mean_valid')
    def field(array, names, mask=False, keep_counts=False):
        return _Field(array, names, loc, shape, dropped, roi, mask, keep_counts)
    signal = field(pkt.data, pkt.axes, keep_counts=return_counts)
    guide = None
    if pkt.haadf is not None:
        hn = companion_axes(pkt, pkt.haadf, 'HAADF')
        if any(a not in hn for a in loc if a != 't'):
            raise ValueError('HAADF 与 EELS 位置网格不匹配，不能配准聚合')
        guide = field(pkt.haadf, hn)
    bg = field(pkt.background, pkt.axes) if pkt.background is not None else None
    masks = {name: field(a, companion_axes(pkt, a, name), True) for name,a in pkt.masks.items()}
    fields = [signal, *([guide] if guide else []), *masks.values()] + ([bg] if bg else [])
    member = (field(membership, [a for a in pkt.axes if a != 'E'], True)
              if membership is not None else None)
    matched = shared = rejected = empty_groups = 0
    multi_group = strict_missing = False
    q_range = [np.inf, -np.inf]
    for cell in np.ndindex(shape):
        ranges = [range(c*f, (c+1)*f) for c,f in zip(cell, steps)]
        ref = None
        for pos in product(*ranges):
            fit_checkpoint()
            raw_cand = signal.get(pos)
            h = np.isfinite(guide.get(pos)) if guide is not None else np.isfinite(raw_cand).any(axis=-1)
            if member is not None:
                h = h & member.get(pos)
            if np.any(h):
                candidate = reg.reference(raw_cand, cfg, h)
                if candidate.groups or candidate.fallback_groups:
                    ref, anchor = candidate, pos
                    break
        if ref is None:
            empty_groups += 1
        for f in fields:
            f.start()
        participating = 0
        for pos in product(*ranges):
            fit_checkpoint()
            take = member.get(pos) if member is not None else None
            if take is not None and not take.any():
                continue
            participating += 1
            raw = signal.get(pos)
            h = guide.get(pos) if guide is not None else np.where(np.isfinite(raw).any(axis=-1), 1.0, np.nan)
            if take is not None:
                raw = np.where(take[..., None], raw, np.nan)
            dq = None
            if ref is None or not np.isfinite(h).any():
                delta = np.full(raw.shape[:-1], np.nan)
                if cfg['q_status'] == 'bidirectional':
                    dq = np.array(np.nan)
            elif pos == anchor:
                delta = np.where(ref.use, 0., np.nan)
            else:
                band = np.where(np.isfinite(h)[..., None], raw, np.nan)
                dq, delta, _, inherited = reg.match(ref, band, cfg)
                shared += inherited
                matched += np.isfinite(delta).sum()
                if dq is not None and np.isfinite(dq):
                    q_range = [min(q_range[0], float(dq)), max(q_range[1], float(dq))]
            rejected += reg.uninbounds_q_rejected(delta, dq)
            signal.add(reg.apply(raw, dq, delta))
            if bg:
                b = bg.get(pos)
                bg.add(reg.apply(np.where(take[..., None], b, np.nan) if take is not None else b, dq, delta))
            for f in ([guide] if guide else []) + list(masks.values()):
                a = f.get(pos)
                if dq is not None and f.has_q:
                    if f.mask:
                        a = np.where(a, 1., np.nan)
                    a = reg.sample_q(a[..., None], dq)[..., 0]
                f.add(a)
        multi_group |= participating > 1
        strict_missing |= strict and np.any(signal.count < members * signal.num_bins)
        for f in fields:
            f.finish(cell, members, strict, mean)
    if multi_group and not matched:
        raise ValueError('聚合前 q/E 配准没有成功匹配的谱对；请检查 q 轮廓、ZLP 窗和支持域。')
    warnings = list(pkt.warnings)
    if cfg['q_status'] == 'too_short':
        warnings.append('q 轴不足 4 个通道，q 未校正，仅做 E 配准。')
    if strict_missing:
        warnings.append('配准合并后非共同通道保留 NaN；掩膜仅保留全部贡献像素的共同覆盖。')
    if rejected or empty_groups:
        warnings.append(f'配准聚合：{rejected} 条成员谱未匹配，{empty_groups} 组无可用参考；按所选聚合支持域处理。')
    method_id = 'voigt_poisson_mle_4d' if cfg['method'] == 'voigt_mle' else 'located_zlp_band_ncc'
    info = dict(method=method_id, zlp_method=cfg['method'], q_mode=cfg['q_mode'],
                reference='first_supported_member', settings=cfg,
                matched=int(matched), shared_position_shift=shared, rejected=int(rejected), empty_groups=empty_groups,
                sample_q_range_ch=q_range if np.isfinite(q_range[0]) else None)
    axes = [a for a in pkt.axes if a not in dropped]
    def result(f):
        return f.result(loc, axes, dropped)
    out_pkt = pkt.copy_with(data=result(signal), axes=axes, coords={a:c for a,c in coords.items() if a in axes},
                            haadf=result(guide) if guide is not None else None, background=result(bg) if bg else None,
                            masks={name:result(f) for name,f in masks.items()}, series={},
                            meta={**transformed_meta(pkt), 'registered_sum':info}, warnings=warnings,
                            provenance=pkt.provenance + [f'registered_group_{mode}_{factors}'])
    return (out_pkt, signal.result(loc, axes, dropped, counts=True)) if return_counts else out_pkt
