"""Shared registration of HAADF-selected spectral pairs (last axes [q,] E).

The ZLP window determines offsets only. Full data and backgrounds retain their
original channel count; q-resolved masks use the very same q sampling offsets.
"""
from dataclasses import dataclass

import numpy as np
from .kernels import zlp_band

from .block_spec import ParamSpec
from .kernels.spectral import align_energy
from .kernels.spectral_ncc import match_windows
from .scratch_blocks.spatial_crop import integer


def registration_params():
    return [
        ParamSpec('zlp_center_ch', 'ZLP 窗中心 (ch；−1 按标尺零点)', kind='number', default=-1, min_val=-1, step=1),
        ParamSpec('zlp_halfwidth_ch', '参考 ZLP 窗半宽 (ch；−1 自动识别)', kind='number', default=-1, min_val=-1, step=1),
        ParamSpec('zlp_band_floor_ch', '自动 ZLP 窗最小半宽 (ch)', kind='number', default=16, min_val=1, step=1, advanced=True),
        ParamSpec('zlp_detection_snr', '峰高 / 带外稳健噪声下限', kind='number', default=4, min_val=0, step=1, advanced=True),
        ParamSpec('zlp_band_fraction', 'ZLP 包络相对高度', kind='number', default=.12, min_val=.01, max_val=.9, step=.01, advanced=True),
        ParamSpec('zlp_local_radius_ch', '粗定位后逐谱细搜半径 (ch)', kind='number', default=5, min_val=0, step=1, advanced=True),
        ParamSpec('zlp_weak_fraction', '弱 q 谱共用位置能移（相对峰高；0 禁用）', kind='number', default=.08, min_val=0, max_val=1, step=.01, advanced=True),
        ParamSpec('zlp_shared_ncc', '共用位置能移所需 NCC', kind='number', default=.7, min_val=0, max_val=1, step=.05, advanced=True),
        ParamSpec('q_max_shift_ch', 'q 双向浮动半径 (ch；0 固定 q)', kind='number', default=20, min_val=0, step=1),
        ParamSpec('zlp_max_shift_ch', '最大 ZLP 相对能移 (ch；−1 同 500)', kind='number', default=500, min_val=-1, max_val=500, step=1, advanced=True),
        ParamSpec('zlp_min_ncc', '谱对最低互相关', kind='number', default=.15, min_val=0, max_val=1, step=.05, advanced=True),
        ParamSpec('zlp_min_channels', 'E 最少共同通道数', kind='number', default=5, min_val=3, step=1, advanced=True),
        ParamSpec('zlp_min_overlap', '谱对最低有效重叠比例', kind='number', default=.35, min_val=.01, max_val=1, step=.05, advanced=True),
        ParamSpec('zlp_subchannel', 'q/E 亚通道细化', kind='checkbox', default=True, advanced=True,
                  description='仅在相邻实测通道支持且 NCC 提高时细化，否则保留可靠的整数解。')]


def settings(pkt, params):
    p = {s.name: s.default for s in registration_params()}
    p.update(params)
    energy = pkt.axis_values('E')
    coord = pkt.coords.get('E')
    center = integer(p['zlp_center_ch'], 'ZLP 中心通道', -1)
    if coord and (coord.indices is not None or not np.isfinite(coord.scale) or coord.scale == 0):
        raise ValueError('ZLP 互相关需要原等距能量通道坐标，谱强度可缺测')
    manual = center != -1
    if not manual:
        if not (coord and coord.unit in ('eV', 'meV') and energy.min() <= 0 <= energy.max()):
            raise ValueError('不能从当前标尺确定 ZLP 窗，请指定 ZLP 中心通道；无零峰数据可关闭配准。')
        center = int(np.argmin(np.abs(energy)))
    width = integer(p['zlp_halfwidth_ch'], 'ZLP 互相关窗半宽', -1)
    if width == 0:
        raise ValueError('ZLP 窗半宽须为正数或 −1（自动识别）')
    channels = integer(p['zlp_min_channels'], 'ZLP 最少共同通道数', 3)
    if center >= energy.size or energy.size < channels or (width > 0 and 2*width+1 < channels):
        raise ValueError('ZLP 互相关窗无效或通道不足，请检查窗中心、半宽和最少共同通道数。')
    if not isinstance(p['zlp_subchannel'], (bool, np.bool_)):
        raise ValueError('亚通道细化须为布尔值')
    def fraction(key, minimum, maximum=1):
        value = float(p[key])
        if isinstance(p[key], bool) or not minimum <= value <= maximum:
            raise ValueError(f'{key} 须在 {minimum}–{maximum} 范围内')
        return value
    limit = integer(p['zlp_max_shift_ch'], '最大 ZLP 帧间能移', -1)
    if limit > 500:
        raise ValueError('ZLP 相对能移上限不能超过 500 通道')
    ncc = dict(limit=500 if limit == -1 else limit, min_channels=channels,
               min_overlap=fraction('zlp_min_overlap', .01), min_ncc=fraction('zlp_min_ncc', 0),
               subchannel=p['zlp_subchannel'])
    q_limit = integer(p['q_max_shift_ch'], 'q 浮动半径')
    nq = pkt.data.shape[pkt.axes.index('q')] if 'q' in pkt.axes else 0
    q_status = 'off' if not q_limit else 'absent' if not nq else 'too_short' if nq < 4 else 'bidirectional'
    qc = pkt.coords.get('q')
    if q_status == 'bidirectional' and qc and (qc.indices is not None or not np.isfinite(qc.scale) or qc.scale == 0):
        raise ValueError('q 位移需要原等距 q 网格，不跨坐标缺口插值；可明确固定 q。')
    return dict(center=center, manual_center=manual, width=width, ncc=ncc,
                band_floor=integer(p['zlp_band_floor_ch'], '自动 ZLP 窗最小半宽', 1),
                detection_snr=integer(p['zlp_detection_snr'], 'ZLP 包络最低信噪比'),
                band_fraction=fraction('zlp_band_fraction', .01, .9), locator_overlap=max(.5,ncc['min_overlap']),
                local_radius=integer(p['zlp_local_radius_ch'], 'ZLP 细搜半径'),
                has_q=bool(nq), q_limit=q_limit, q_status=q_status,
                weak_fraction=fraction('zlp_weak_fraction', 0), shared_ncc=fraction('zlp_shared_ncc', 0))


def sample_q(a, shift):
    """out[...,q,E] = input[...,q+shift,E]; no extrapolation/NaN bridging."""
    if shift is None or np.all(shift == 0):
        return a
    nq = a.shape[-2]
    shift = np.where(np.isfinite(shift), shift, -nq-1.)
    lower = np.floor(shift).astype(np.intp)
    if np.all(shift == lower.flat[0]):
        k = int(lower.flat[0])
        out = np.full(a.shape, np.nan)
        lo, hi = max(0, -k), min(nq, nq-k)
        if hi > lo:
            out[..., lo:hi, :] = a[..., lo+k:hi+k, :]
        return out
    j = np.arange(nq) + lower[..., None]
    def gather(k):
        v = np.take_along_axis(a, k.clip(0, nq-1)[..., None], axis=-2).astype(np.float64, copy=False)
        v[(k < 0) | (k >= nq)] = np.nan
        v[~np.isfinite(v)] = np.nan
        return v
    left = gather(j)
    frac = (shift-lower)[..., None, None]
    if np.any(frac > 0):
        right = gather(j+1)
        left *= 1-frac
        left += np.where(frac > 0, right, 0.) * frac
    return left


def q_profile(band):
    finite = np.isfinite(band)
    count = finite.sum(axis=-1)
    total = np.sum(band, axis=-1, where=finite, dtype=np.float64)
    return np.divide(total, count, out=np.full(count.shape, np.nan), where=count > 0)


@dataclass
class Reference:
    use: np.ndarray
    groups: dict


def _positions(a, cfg):
    return a if cfg['has_q'] and a.shape[-2] >= 4 else a[..., None, :]


def _trace(a):
    return a[0] if len(a) == 1 else q_profile(a.T)


def reference(data, config, eligible=True):
    grid = _positions(data, config)
    enabled = np.broadcast_to(eligible, data.shape[:-1]).reshape(grid.shape[:-1])
    use = np.zeros(grid.shape[:-1], bool)
    groups = {}
    for pos in np.ndindex(grid.shape[:-2]):
        if not enabled[pos].any():
            continue
        a = grid[pos]
        trace = _trace(a if enabled[pos].all() else np.where(enabled[pos][:,None], a, np.nan))
        bounds = zlp_band.template(trace, config)
        if bounds is None:
            continue
        lo, hi = bounds
        band = a[:,lo:hi]
        valid = np.isfinite(band)
        take = enabled[pos] & (valid.sum(axis=-1) >= config['ncc']['min_channels'])
        if len(a) == 1 or not config['weak_fraction']:
            take &= np.max(np.where(valid, band, -np.inf), axis=-1) > np.min(np.where(valid, band, np.inf), axis=-1)
        if not take.any():
            continue
        profile = np.where(enabled[pos], q_profile(band), np.nan) if config['q_status'] == 'bidirectional' else None
        if profile is not None:
            v = profile[np.isfinite(profile)]
            if len(v) < 3 or not np.ptp(v):
                continue
        groups[pos] = (lo, trace[lo:hi], band[take], profile)
        use[pos] = take
    return Reference(use.reshape(data.shape[:-1]), groups)


def _weak_rows(a, fraction):
    finite = np.isfinite(a)
    span = np.max(np.where(finite,a,-np.inf),axis=1) - np.min(np.where(finite,a,np.inf),axis=1)
    return (span >= 0) & (span <= fraction*max(0.,span.max()))


def match(ref, data, config):
    grid = _positions(data, config)
    delta = np.full(grid.shape[:-1], np.nan)
    use = ref.use.reshape(delta.shape)
    scores = np.full_like(delta, np.nan)
    dq = np.full(grid.shape[:-2], np.nan) if config['q_status'] == 'bidirectional' else None
    opts = config['ncc']
    shared = 0
    for pos,(lo, trace, rows, profile) in ref.groups.items():
        a = grid[pos]
        start = zlp_band.locate(trace, _trace(a), lo, config)
        if start is None:
            continue
        coarse = start-lo
        band = zlp_band.crop(a, start, len(trace))
        if profile is not None:
            shifts, _ = match_windows(profile[None], q_profile(band)[None], **{**opts, 'limit':config['q_limit'], 'min_channels':3})
            if not np.isfinite(shifts[0]):
                continue
            dq[pos] = shifts[0]
            band = sample_q(band, dq[pos])
        moving = band[use[pos]]
        fine = {**opts, 'limit':config['local_radius']}
        weak = np.zeros(len(rows), bool)
        residual, quality = np.full(len(rows),np.nan), np.full(len(rows),np.nan)
        if len(rows) > 1 and config['weak_fraction']:
            weak = _weak_rows(rows, config['weak_fraction']) & _weak_rows(moving, config['weak_fraction'])
            if weak.any():
                # The position model is measured on the same paired q rows, not
                # an unreported zero shift. Never extrapolate into a missing row.
                pair = np.isfinite(rows) & np.isfinite(moving)
                r, m = (_trace(np.where(pair,v,np.nan))[None] for v in (rows,moving))
                dr, score = match_windows(r,m, **{**fine,'min_ncc':max(opts['min_ncc'],config['shared_ncc'])})
                if np.isfinite(dr[0]) and abs(coarse+dr[0]) <= opts['limit']:
                    k = int(np.floor(dr[0])); f = dr[0]-k
                    support = np.isfinite(zlp_band.crop(moving,k,len(trace))) & np.isfinite(rows)
                    if f > 1e-10:
                        support &= np.isfinite(zlp_band.crop(moving,k+1,len(trace)))
                    count = np.maximum(np.isfinite(rows).sum(1),np.isfinite(moving).sum(1))
                    weak &= support.sum(1) >= np.maximum(opts['min_channels'],opts['min_overlap']*count)
                    residual[weak], quality[weak] = dr[0], score[0]
                    shared += int(weak.sum())
                else:
                    weak[:] = False
        if not weak.all():
            residual[~weak], quality[~weak] = match_windows(rows[~weak], moving[~weak], **fine)
        total = coarse + residual
        allowed = np.abs(total) <= opts['limit']
        delta[pos][use[pos]] = np.where(allowed, total, np.nan)
        scores[pos][use[pos]] = np.where(allowed, quality, np.nan)
    return dq, delta.reshape(data.shape[:-1]), scores[np.isfinite(scores)], shared


def apply(a, q_shift, delta):
    finite = np.isfinite(delta)
    values = delta[finite]
    if not values.size:
        return np.full(a.shape, np.nan)
    moved = sample_q(a, q_shift)
    # Common integer translations need only contiguous slices, not an index
    # array per energy bin. Preserve individual failed rows and edge support.
    k = int(values[0])
    if np.all(values == k):
        n = a.shape[-1]
        lo, hi = max(0, -k), min(n, n-k)
        out = np.full(a.shape, np.nan)
        if lo < hi:
            part = moved[..., lo+k:hi+k]
            np.copyto(out[..., lo:hi], part, where=finite[..., None] & np.isfinite(part))
        return out
    return align_energy(moved, delta, 0.)
