"""Shared registration of spectral pairs (last axes [q,] E).

Primary method (`voigt_mle`, default):
  1. Pools bright-field / Bragg elastic q rows so dark-field q noise never dilutes the ZLP.
  2. Fits sub-channel ZLP centers via Masked Pseudo-Voigt Poisson Maximum Likelihood (handles
     sparse 0/1/2-count shot noise and flat-top detector saturation clipping).
  3. Transfers exposure drift across all supported q channels in 4D-EELS (`shared` mode) so
     off-Bragg phonon dispersions are never flattened or turned into NaN.

Backup method (`cross_correlation`):
  Masked 1-D normalized cross-correlation inside the located elastic band (`located_zlp_band_ncc`).
"""
from dataclasses import dataclass

import numpy as np
from .fit_jobs import fit_checkpoint
from .kernels import zlp_band
from .kernels import zlp_distribution as zdist

from .block_spec import ParamSpec
from .kernels.spectral import align_energy
from .kernels.spectral_ncc import match_windows
from .scratch_blocks.spatial_crop import integer


ZLP_METHODS = {
    'voigt_mle': 'Pseudo-Voigt 泊松最大似然 + 4D 解耦 (默认)',
    'cross_correlation': '局部 ZLP 带互相关 (备用)',
}

ZLP_Q_MODES = {
    'shared': '同帧全 q 共享亮场能移 (4D 小会聚角推荐)',
    'per_q': '强 q 独立定心 + 弱 q 共享亮场能移',
}


def registration_params():
    return [
        ParamSpec(
            'zlp_method', 'ZLP 配准算法', kind='select', default='voigt_mle',
            options=[{'value': k, 'label': v} for k, v in ZLP_METHODS.items()],
            description='默认用 Pseudo-Voigt 泊松最大似然拟合亮场弹性核并跨 q 解耦传递能移；互相关保留为备用方法。',
        ),
        ParamSpec(
            'zlp_q_mode', '动量 q 能移耦合', kind='select', default='shared',
            options=[{'value': k, 'label': v} for k, v in ZLP_Q_MODES.items()],
            description='小会聚角 4D-EELS 中偏轴暗场 q 无直射零峰，共享同帧亮场能移可避免误对齐声子色散或产生 NaN。',
        ),
        ParamSpec('zlp_center_ch', 'ZLP 窗中心 (ch；−1 按标尺零点)', kind='number', default=-1, min_val=-1, step=1),
        ParamSpec('zlp_halfwidth_ch', '参考 ZLP 窗半宽 (ch；−1 自动识别)', kind='number', default=-1, min_val=-1, step=1),
        ParamSpec('q_max_shift_ch', 'q 双向浮动半径 (ch；0 固定 q)', kind='number', default=20, min_val=0, step=1),
        ParamSpec('zlp_bf_fraction', '亮场弹性 q 聚合相对阈值', kind='number', default=.15, min_val=.01, max_val=.95, step=.01, advanced=True),
        ParamSpec('zlp_fit_fwhm_factor', '分布拟合核半宽 (倍 FWHM)', kind='number', default=1.35, min_val=.5, max_val=4., step=.05, advanced=True),
        ParamSpec('zlp_auto_desaturate', '自动掩膜过曝平顶像素', kind='checkbox', default=True, advanced=True,
                  description='自动识别零峰顶部连续削顶平台，仅用两侧未饱和翼部反推真实峰心。'),
        ParamSpec('zlp_sat_threshold', '显式饱和计数上限 (0 仅自动识别)', kind='number', default=0., min_val=0., step=100., advanced=True),
        ParamSpec('zlp_min_r2', '分布拟合最低优度 R²', kind='number', default=.25, min_val=0., max_val=.99, step=.05, advanced=True),
        ParamSpec('zlp_q_smile_deg', '消 q 积分前非等色弯曲校正阶数 (0 关闭)', kind='number', default=2, min_val=0, max_val=4, step=1, advanced=True,
                  description='仅在积分消除 q 轴且含多个弹性 q 锚点时，用正则化低阶多项式拉直谱仪 Smile 弯曲。'),
        ParamSpec('zlp_ncc_fallback', '分布未检出时自动回退互相关备用', kind='checkbox', default=False, advanced=True,
                  description='开启后，若某位置无连续单峰分布（如离散尖峰簇），则自动调用互相关备用方法。'),
        ParamSpec('zlp_band_floor_ch', '自动 ZLP 窗最小半宽 (ch)', kind='number', default=16, min_val=1, step=1, advanced=True),
        ParamSpec('zlp_detection_snr', '峰高 / 带外稳健噪声下限', kind='number', default=4, min_val=0, step=1, advanced=True),
        ParamSpec('zlp_band_fraction', 'ZLP 包络相对高度', kind='number', default=.12, min_val=.01, max_val=.9, step=.01, advanced=True),
        ParamSpec('zlp_local_radius_ch', '粗定位后逐谱细搜半径 (ch)', kind='number', default=5, min_val=0, step=1, advanced=True),
        ParamSpec('zlp_weak_fraction', '弱 q 谱共用位置能移（相对峰高；0 禁用）', kind='number', default=.08, min_val=0, max_val=1, step=.01, advanced=True),
        ParamSpec('zlp_shared_ncc', '共用位置能移所需 NCC', kind='number', default=.7, min_val=0, max_val=1, step=.05, advanced=True),
        ParamSpec('zlp_max_shift_ch', '最大 ZLP 相对能移 (ch；−1 同 500)', kind='number', default=500, min_val=-1, max_val=500, step=1, advanced=True),
        ParamSpec('zlp_min_ncc', '谱对最低互相关 (备用)', kind='number', default=.15, min_val=0, max_val=1, step=.05, advanced=True),
        ParamSpec('zlp_min_channels', 'E 最少共同通道数', kind='number', default=5, min_val=3, step=1, advanced=True),
        ParamSpec('zlp_min_overlap', '谱对最低有效重叠比例', kind='number', default=.35, min_val=.01, max_val=1, step=.05, advanced=True),
        ParamSpec('zlp_subchannel', 'q/E 亚通道细化', kind='checkbox', default=True, advanced=True,
                  description='分布拟合默认输出连续亚通道中心；关闭则量化到最近整数通道。'),
    ]


def settings(pkt, params):
    p = {s.name: s.default for s in registration_params()}
    p.update(params)
    method = str(p['zlp_method'])
    if method not in ZLP_METHODS:
        raise ValueError(f'未知 ZLP 配准算法: {method}')
    q_mode = str(p['zlp_q_mode'])
    if q_mode not in ZLP_Q_MODES:
        raise ValueError(f'未知动量 q 能移耦合模式: {q_mode}')
    for bkey in ('zlp_subchannel', 'zlp_auto_desaturate', 'zlp_ncc_fallback'):
        if not isinstance(p[bkey], (bool, np.bool_)):
            raise ValueError(f'{bkey} 须为布尔值')

    energy = pkt.axis_values('E')
    coord = pkt.coords.get('E')
    center = integer(p['zlp_center_ch'], 'ZLP 中心通道', -1)
    if coord and (coord.indices is not None or not np.isfinite(coord.scale) or coord.scale == 0):
        raise ValueError('ZLP 配准需要原等距能量通道坐标，谱强度可缺测')
    manual = center != -1
    if not manual:
        if not (coord and coord.unit in ('eV', 'meV') and energy.min() <= 0 <= energy.max()):
            raise ValueError('不能从当前标尺确定 ZLP 窗，请指定 ZLP 中心通道；无零峰数据可关闭配准。')
        center = int(np.argmin(np.abs(energy)))
    width = integer(p['zlp_halfwidth_ch'], 'ZLP 窗半宽', -1)
    if width == 0:
        raise ValueError('ZLP 窗半宽须为正数或 −1（自动识别）')
    channels = integer(p['zlp_min_channels'], 'ZLP 最少共同通道数', 3)
    if center >= energy.size or energy.size < channels or (width > 0 and 2 * width + 1 < channels):
        raise ValueError('ZLP 窗无效或通道不足，请检查窗中心、半宽和最少共同通道数。')

    def fraction(key, minimum, maximum=1.0):
        if isinstance(p[key], bool):
            raise ValueError(f'{key} 须为数值')
        value = float(p[key])
        if not np.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f'{key} 须在 {minimum}–{maximum} 范围内')
        return value

    sat_threshold = float(p['zlp_sat_threshold'])
    if isinstance(p['zlp_sat_threshold'], bool) or not np.isfinite(sat_threshold) or sat_threshold < 0:
        raise ValueError('zlp_sat_threshold 须为非负有限数值')
    smile_deg = integer(p['zlp_q_smile_deg'], '非等色弯曲校正阶数', 0)
    if smile_deg > 4:
        raise ValueError('zlp_q_smile_deg 须在 0–4 范围内')

    limit = integer(p['zlp_max_shift_ch'], '最大 ZLP 帧间能移', -1)
    if limit > 500:
        raise ValueError('ZLP 相对能移上限不能超过 500 通道')
    ncc = dict(
        limit=500 if limit == -1 else limit,
        min_channels=channels,
        min_overlap=fraction('zlp_min_overlap', .01),
        min_ncc=fraction('zlp_min_ncc', 0),
        subchannel=bool(p['zlp_subchannel']),
    )
    q_limit = integer(p['q_max_shift_ch'], 'q 浮动半径')
    nq = pkt.data.shape[pkt.axes.index('q')] if 'q' in pkt.axes else 0
    q_status = 'off' if not q_limit else 'absent' if not nq else 'too_short' if nq < 4 else 'bidirectional'
    qc = pkt.coords.get('q')
    if q_status == 'bidirectional' and qc and (qc.indices is not None or not np.isfinite(qc.scale) or qc.scale == 0):
        raise ValueError('q 位移需要原等距 q 网格，不跨坐标缺口插值；可明确固定 q。')
    return dict(
        method=method,
        q_mode=q_mode,
        center=center,
        manual_center=manual,
        width=width,
        ncc=ncc,
        bf_fraction=fraction('zlp_bf_fraction', .01, .95),
        fit_fwhm_factor=fraction('zlp_fit_fwhm_factor', .5, 4.0),
        auto_desaturate=bool(p['zlp_auto_desaturate']),
        sat_threshold=sat_threshold,
        min_r2=fraction('zlp_min_r2', 0., .99),
        q_smile_deg=smile_deg,
        ncc_fallback=bool(p['zlp_ncc_fallback']),
        band_floor=integer(p['zlp_band_floor_ch'], '自动 ZLP 窗最小半宽', 1),
        detection_snr=integer(p['zlp_detection_snr'], 'ZLP 包络最低信噪比'),
        band_fraction=fraction('zlp_band_fraction', .01, .9),
        locator_overlap=max(.5, ncc['min_overlap']),
        local_radius=integer(p['zlp_local_radius_ch'], 'ZLP 细搜半径'),
        has_q=bool(nq),
        q_limit=q_limit,
        q_status=q_status,
        weak_fraction=fraction('zlp_weak_fraction', 0),
        shared_ncc=fraction('zlp_shared_ncc', 0),
    )


def sample_q(a, shift):
    """out[...,q,E] = input[...,q+shift,E]; no extrapolation/NaN bridging."""
    if shift is None or np.all(shift == 0):
        return a
    nq = a.shape[-2]
    shift = np.where(np.isfinite(shift), shift, -nq - 1.)
    lower = np.floor(shift).astype(np.intp)
    if np.all(shift == lower.flat[0]):
        k = int(lower.flat[0])
        out = np.full(a.shape, np.nan)
        lo, hi = max(0, -k), min(nq, nq - k)
        if hi > lo:
            out[..., lo:hi, :] = a[..., lo + k:hi + k, :]
        return out
    j = np.arange(nq) + lower[..., None]

    def gather(k):
        v = np.take_along_axis(a, k.clip(0, nq - 1)[..., None], axis=-2).astype(np.float64, copy=False)
        v[(k < 0) | (k >= nq)] = np.nan
        v[~np.isfinite(v)] = np.nan
        return v

    left = gather(j)
    frac = (shift - lower)[..., None, None]
    if np.any(frac > 0):
        right = gather(j + 1)
        left *= 1 - frac
        left += np.where(frac > 0, right, 0.) * frac
    return left


def inbounds_q_rows(dq: np.ndarray | None, mask: np.ndarray, nq: int) -> int:
    """Count (pos, q) pairs within [0, nq) after non-cyclic sample_q.

    Positions with NaN dq (failed registration) keep their full nq quota so
    failed matches always surface as valid < in_q_bounds.
    """
    m = np.asarray(mask, dtype=bool)
    if dq is None:
        return int(m.sum()) * int(nq)
    vals = np.asarray(dq, dtype=np.float64)[m]
    ok = np.isfinite(vals)
    total = int((~ok).sum()) * int(nq)
    if not ok.any():
        return total
    v = vals[ok]
    lo_q = np.floor(v).astype(np.int64)
    hi_off = lo_q + (v > lo_q).astype(np.int64)
    counts = np.maximum(0, np.minimum(nq, nq - hi_off) - np.maximum(0, -lo_q))
    counts = np.where(counts > 0, counts, int(nq))
    return total + int(counts.sum())


def uninbounds_q_rejected(delta: np.ndarray, dq: np.ndarray | float | None) -> int:
    """Count failed spectra excluding non-cyclic q detector edge truncation."""
    if dq is None or delta.ndim != 1:
        return int((~np.isfinite(delta)).sum())
    s_arr = np.asarray(dq, dtype=np.float64)
    if s_arr.size != 1 or not np.isfinite(s_arr.flat[0]):
        return int((~np.isfinite(delta)).sum())
    s = float(s_arr.flat[0])
    nq = len(delta)
    lo_q = int(np.floor(s))
    hi_off = lo_q + (1 if s > lo_q else 0)
    q_start = max(0, -lo_q)
    q_stop = min(nq, nq - hi_off)
    if q_start >= q_stop:
        return nq
    return int((~np.isfinite(delta[q_start:q_stop])).sum())


def q_profile(band):
    finite = np.isfinite(band)
    count = finite.sum(axis=-1)
    total = np.sum(band, axis=-1, where=finite, dtype=np.float64)
    return np.divide(total, count, out=np.full(count.shape, np.nan), where=count > 0)


@dataclass
class Reference:
    use: np.ndarray
    groups: dict
    method_name: str = 'voigt_poisson_mle_4d'
    fallback_groups: dict | None = None


def _positions(a, cfg):
    return a if cfg['has_q'] and a.shape[-2] >= 4 else a[..., None, :]


def _trace(a):
    return a[0] if len(a) == 1 else q_profile(a.T)


def _weak_rows(a, fraction):
    finite = np.isfinite(a)
    span = np.max(np.where(finite, a, -np.inf), axis=1) - np.min(np.where(finite, a, np.inf), axis=1)
    return (span >= 0) & (span <= fraction * max(0., span.max()))


def _reference_ncc(grid, enabled, config):
    use = np.zeros(grid.shape[:-1], bool)
    groups = {}
    for pos in np.ndindex(grid.shape[:-2]):
        fit_checkpoint()
        if not enabled[pos].any():
            continue
        a = grid[pos]
        trace = _trace(a if enabled[pos].all() else np.where(enabled[pos][:, None], a, np.nan))
        bounds = zlp_band.template(trace, config)
        if bounds is None:
            continue
        lo, hi = bounds
        band = a[:, lo:hi]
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
    return use, groups


def _fit_voigt_cfg(trace, lo_s, hi_s, cfg, *, seed=None, prior_sigma=None, prior_eta=None):
    fit_checkpoint()
    return zdist.fit_zlp_voigt_1d(
        trace, lo_s, hi_s,
        seed_ch=seed,
        fixed_halfwidth=cfg['width'],
        band_floor=cfg['band_floor'],
        band_fraction=cfg['band_fraction'],
        min_channels=cfg['ncc']['min_channels'],
        detection_snr=float(cfg['detection_snr']),
        fit_fwhm_factor=cfg['fit_fwhm_factor'],
        auto_desaturate=cfg['auto_desaturate'],
        sat_threshold=cfg['sat_threshold'],
        prior_sigma=prior_sigma,
        prior_eta=prior_eta,
        min_r2=cfg['min_r2'],
    )


def _reference_voigt(grid, enabled, config):
    use = np.zeros(grid.shape[:-1], bool)
    groups = {}
    ne = grid.shape[-1]
    for pos in np.ndindex(grid.shape[:-2]):
        fit_checkpoint()
        if not enabled[pos].any():
            continue
        a = grid[pos]
        seed = float(config['center'])
        if config['manual_center'] and config['width'] > 0:
            lo_s = max(0, config['center'] - config['width'])
            hi_s = min(ne, config['center'] + config['width'] + 1)
        else:
            lo_s, hi_s = 0, ne

        seed_rad = config['width'] if config['width'] > 0 else max(config['band_floor'] * 2, 24)
        q_lo = max(0, int(round(seed)) - seed_rad)
        q_hi = min(ne, int(round(seed)) + seed_rad + 1)
        if len(a) == 1:
            bf_trace = a[0]
            ref_anchors = np.ones(1, dtype=bool)
            prom = np.array([1.0])
            fit = _fit_voigt_cfg(bf_trace, lo_s, hi_s, config, seed=seed)
        else:
            # Rank q rows near the expected ZLP seed first so off-Bragg high-E loss spikes
            # never masquerade as elastic bright-field rows. However, if the metadata E=0
            # origin is uncalibrated (actual ZLP sits hundreds of channels away), random
            # dark-noise counts near seed must NOT trap ref_anchors on empty off-axis q rows!
            bf_trace, ref_anchors, prom = zdist.pool_elastic_q(
                a, q_lo, q_hi,
                bf_fraction=config['bf_fraction'],
                min_channels=min(config['ncc']['min_channels'], max(3, q_hi - q_lo)),
                eligible_q=enabled[pos],
            )
            fit = _fit_voigt_cfg(bf_trace, lo_s, hi_s, config, seed=seed) if np.isfinite(bf_trace).any() else None
            need_full = fit is None
            if not need_full and not config['manual_center'] and (lo_s < q_lo or hi_s > q_hi):
                _, _, full_prom = zdist.pool_elastic_q(
                    a, lo_s, hi_s,
                    bf_fraction=config['bf_fraction'],
                    min_channels=config['ncc']['min_channels'],
                    eligible_q=enabled[pos],
                )
                if prom.max() < 0.05 * full_prom.max():
                    need_full = True
            if need_full:
                bf_trace, ref_anchors, prom = zdist.pool_elastic_q(
                    a, lo_s, hi_s,
                    bf_fraction=config['bf_fraction'],
                    min_channels=config['ncc']['min_channels'],
                    eligible_q=enabled[pos],
                )
                if not np.isfinite(bf_trace).any():
                    continue
                fit = _fit_voigt_cfg(bf_trace, lo_s, hi_s, config, seed=seed)
        if fit is None:
            continue

        lo, hi = fit.lo, fit.hi
        band = a[:, lo:hi]
        # Re-evaluate per-q prominence strictly inside the located elastic band [lo, hi)
        if len(a) > 1:
            bf_trace2, ref_anchors2, band_prom = zdist.pool_elastic_q(
                a, lo, hi,
                bf_fraction=config['bf_fraction'],
                min_channels=min(config['ncc']['min_channels'], max(3, hi - lo)),
                eligible_q=enabled[pos],
            )
            if np.isfinite(bf_trace2).any():
                fit2 = _fit_voigt_cfg(bf_trace2, lo_s, hi_s, config, seed=fit.center)
                if fit2 is not None:
                    fit = fit2
                    lo, hi = fit.lo, fit.hi
                    band = a[:, lo:hi]
                    ref_anchors = ref_anchors2
                    prom = band_prom
        valid = np.isfinite(band)
        take = enabled[pos] & (valid.sum(axis=-1) >= config['ncc']['min_channels'])
        if len(a) == 1 or not config['weak_fraction']:
            take &= np.max(np.where(valid, band, -np.inf), axis=-1) > np.min(np.where(valid, band, np.inf), axis=-1)
        if not take.any():
            continue

        profile = None
        if config['q_status'] == 'bidirectional':
            core_hw = max(2, int(np.ceil(2.0 * fit.sigma)))
            c_lo = max(0, int(np.floor(fit.center)) - core_hw)
            c_hi = min(ne, int(np.ceil(fit.center)) + core_hw + 1)
            profile = np.where(enabled[pos], q_profile(a[:, c_lo:c_hi]), np.nan)
            v = profile[np.isfinite(profile)]
            if len(v) < 3 or not np.ptp(v):
                continue

        row_fits = None
        if len(a) > 1 and (config['q_mode'] == 'per_q' or not config['weak_fraction']):
            row_fits = {}
            r_lo = max(0, int(np.floor(fit.center)) - config['local_radius'] - int(np.ceil(2.5 * fit.sigma)))
            r_hi = min(ne, int(np.ceil(fit.center)) + config['local_radius'] + int(np.ceil(2.5 * fit.sigma)) + 1)
            for idx_row, q_idx in enumerate(np.flatnonzero(take)):
                if prom[q_idx] > config['weak_fraction'] * max(prom.max(), 1e-12):
                    rf = _fit_voigt_cfg(a[q_idx], r_lo, r_hi, config, seed=fit.center,
                                        prior_sigma=fit.sigma, prior_eta=fit.eta)
                    if rf is not None:
                        row_fits[idx_row] = rf

        groups[pos] = (lo, np.empty(hi - lo), band[take], profile, fit, row_fits, ref_anchors)
        use[pos] = take
    return use, groups


def reference(data, config, eligible=True):
    grid = _positions(data, config)
    enabled = np.broadcast_to(eligible, data.shape[:-1]).reshape(grid.shape[:-1])
    if config.get('method', 'voigt_mle') == 'cross_correlation':
        use, groups = _reference_ncc(grid, enabled, config)
        return Reference(use.reshape(data.shape[:-1]), groups, method_name='located_zlp_band_ncc')

    use, groups = _reference_voigt(grid, enabled, config)
    fb_groups = None
    if config.get('ncc_fallback'):
        missing = enabled.any(axis=-1)
        for pos in groups:
            missing[pos] = False
        if missing.any():
            fb_use, fb_groups = _reference_ncc(grid, enabled & missing[..., None], config)
            use |= fb_use
    return Reference(
        use.reshape(data.shape[:-1]),
        groups,
        method_name='voigt_poisson_mle_4d',
        fallback_groups=fb_groups,
    )


def _match_ncc_groups(groups, grid, use, delta, scores, dq, config):
    opts = config['ncc']
    shared = 0
    for pos, group in groups.items():
        fit_checkpoint()
        lo, trace, rows, profile = group[:4]
        a = grid[pos]
        start = zlp_band.locate(trace, _trace(a), lo, config)
        if start is None:
            continue
        coarse = start - lo
        band = zlp_band.crop(a, start, len(trace))
        if profile is not None:
            shifts, _ = match_windows(profile[None], q_profile(band)[None], **{**opts, 'limit': config['q_limit'], 'min_channels': 3})
            if not np.isfinite(shifts[0]):
                continue
            dq[pos] = shifts[0]
            band = sample_q(band, dq[pos])
        moving = band[use[pos]]
        fine = {**opts, 'limit': config['local_radius']}
        weak = np.zeros(len(rows), bool)
        residual, quality = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
        if len(rows) > 1 and config['weak_fraction']:
            weak = _weak_rows(rows, config['weak_fraction']) & _weak_rows(moving, config['weak_fraction'])
            if weak.any():
                pair = np.isfinite(rows) & np.isfinite(moving)
                r, m = (_trace(np.where(pair, v, np.nan))[None] for v in (rows, moving))
                dr, score = match_windows(r, m, **{**fine, 'min_ncc': max(opts['min_ncc'], config['shared_ncc'])})
                if np.isfinite(dr[0]) and abs(coarse + dr[0]) <= opts['limit']:
                    k = int(np.floor(dr[0]))
                    f = dr[0] - k
                    support = np.isfinite(zlp_band.crop(moving, k, len(trace))) & np.isfinite(rows)
                    if f > 1e-10:
                        support &= np.isfinite(zlp_band.crop(moving, k + 1, len(trace)))
                    count = np.maximum(np.isfinite(rows).sum(1), np.isfinite(moving).sum(1))
                    weak &= support.sum(1) >= np.maximum(opts['min_channels'], opts['min_overlap'] * count)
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
    return shared


def _row_band_supported(rows, moving_full, shift_arr, lo, width, opts):
    """Verify finite measured overlap in the ZLP window before assigning a shift to each q row."""
    ref_ok = np.isfinite(rows)
    ref_counts = ref_ok.sum(axis=1)
    if len(rows) and np.isfinite(shift_arr[0]) and np.all(shift_arr == shift_arr[0]):
        sh = float(shift_arr[0])
        if abs(sh) > opts['limit'] + 1e-9:
            return np.zeros(len(rows), dtype=bool)
        k = int(np.floor(sh))
        f = sh - k
        m0_ok = np.isfinite(zlp_band.crop(moving_full, lo + k, width))
        sup = ref_ok & m0_ok
        mov_cnt = m0_ok.sum(axis=1)
        if f > 1e-10:
            m1_ok = np.isfinite(zlp_band.crop(moving_full, lo + k + 1, width))
            sup &= m1_ok
            mov_cnt = np.maximum(mov_cnt, m1_ok.sum(axis=1))
        req = np.maximum(opts['min_channels'], opts['min_overlap'] * np.maximum(ref_counts, mov_cnt))
        return sup.sum(axis=1) >= req

    out_ok = np.zeros(len(rows), dtype=bool)
    for idx in range(len(rows)):
        sh = shift_arr[idx]
        if not np.isfinite(sh) or abs(sh) > opts['limit'] + 1e-9:
            continue
        k = int(np.floor(sh))
        f = sh - k
        m0 = zlp_band.crop(moving_full[idx], lo + k, width)
        sup = ref_ok[idx] & np.isfinite(m0)
        mov_cnt = np.isfinite(m0).sum()
        if f > 1e-10:
            m1 = zlp_band.crop(moving_full[idx], lo + k + 1, width)
            sup &= np.isfinite(m1)
            mov_cnt = max(mov_cnt, np.isfinite(m1).sum())
        req = max(opts['min_channels'], opts['min_overlap'] * max(ref_counts[idx], mov_cnt))
        out_ok[idx] = sup.sum() >= req
    return out_ok


def match(ref, data, config):
    grid = _positions(data, config)
    delta = np.full(grid.shape[:-1], np.nan)
    use = ref.use.reshape(delta.shape)
    scores = np.full_like(delta, np.nan)
    dq = np.full(grid.shape[:-2], np.nan) if config['q_status'] == 'bidirectional' else None
    opts = config['ncc']

    if ref.method_name == 'located_zlp_band_ncc' or config.get('method') == 'cross_correlation':
        shared = _match_ncc_groups(ref.groups, grid, use, delta, scores, dq, config)
        return dq, delta.reshape(data.shape[:-1]), scores[np.isfinite(scores)], shared

    shared = 0
    ne = grid.shape[-1]
    unmatched_for_fallback = {}

    for pos, (lo, trace_stub, rows, profile, ref_fit, ref_row_fits, ref_anchors) in ref.groups.items():
        fit_checkpoint()
        a = grid[pos]
        band_w = len(trace_stub)
        guard = max(band_w // 2 + 6, int(np.ceil(3.5 * ref_fit.sigma)))
        lo_m = max(0, int(np.floor(ref_fit.center - opts['limit'] - guard)))
        hi_m = min(ne, int(np.ceil(ref_fit.center + opts['limit'] + guard)) + 1)

        if len(a) == 1:
            mov_bf = a[0]
        else:
            # Restrict moving bright-field pooling to the reference elastic q neighborhood
            # dilated by q_limit so off-Bragg inelastic features never hijack ZLP tracking.
            q_rad = config['q_limit'] if config['q_status'] == 'bidirectional' else 0
            if q_rad > 0 and not ref_anchors.all():
                anc_idx = np.flatnonzero(ref_anchors)
                q_grid = np.arange(len(a))[:, None]
                mov_eligible = np.any(np.abs(q_grid - anc_idx[None, :]) <= q_rad, axis=1)
            else:
                mov_eligible = ref_anchors
            mov_bf, _, _ = zdist.pool_elastic_q(
                a, lo_m, hi_m,
                bf_fraction=config['bf_fraction'],
                min_channels=opts['min_channels'],
                eligible_q=mov_eligible,
            )

        mov_fit = _fit_voigt_cfg(
            mov_bf, lo_m, hi_m, config,
            seed=None, prior_sigma=ref_fit.sigma, prior_eta=ref_fit.eta,
        )
        if mov_fit is None:
            if config.get('ncc_fallback'):
                unmatched_for_fallback[pos] = True
            continue

        pos_shift = mov_fit.center - ref_fit.center
        if not opts['subchannel']:
            pos_shift = float(np.round(pos_shift))
        if abs(pos_shift) > opts['limit'] + 1e-7:
            continue
        pos_shift = float(np.clip(pos_shift, -opts['limit'], opts['limit']))
        if abs(pos_shift - round(pos_shift)) <= 1e-9:
            pos_shift = float(round(pos_shift))

        work_a = a
        if profile is not None:
            core_hw = max(2, int(np.ceil(2.0 * mov_fit.sigma)))
            c_lo = max(0, int(np.floor(mov_fit.center)) - core_hw)
            c_hi = min(ne, int(np.ceil(mov_fit.center)) + core_hw + 1)
            mov_prof = q_profile(a[:, c_lo:c_hi])
            q_shift = zdist.estimate_q_profile_shift(
                profile, mov_prof, q_limit=config['q_limit'], subchannel=opts['subchannel'],
            )
            if not np.isfinite(q_shift):
                continue
            dq[pos] = q_shift
            work_a = sample_q(a, dq[pos])
            # Refine bright-field energy center on the q-aligned slice when dq != 0
            if abs(q_shift) > 1e-6 and len(work_a) > 1:
                mov_bf2, _, _ = zdist.pool_elastic_q(
                    work_a,
                    max(0, int(np.floor(mov_fit.center)) - band_w),
                    min(ne, int(np.ceil(mov_fit.center)) + band_w + 1),
                    bf_fraction=config['bf_fraction'],
                    min_channels=opts['min_channels'],
                    eligible_q=ref_anchors,
                )
                fit2 = _fit_voigt_cfg(
                    mov_bf2,
                    max(0, int(np.floor(mov_fit.center)) - band_w),
                    min(ne, int(np.ceil(mov_fit.center)) + band_w + 1),
                    config, seed=mov_fit.center, prior_sigma=ref_fit.sigma, prior_eta=ref_fit.eta,
                )
                if fit2 is not None:
                    cand_shift = fit2.center - ref_fit.center
                    if not opts['subchannel']:
                        cand_shift = float(np.round(cand_shift))
                    if abs(cand_shift) <= opts['limit'] + 1e-7:
                        mov_fit = fit2
                        pos_shift = float(np.clip(cand_shift, -opts['limit'], opts['limit']))
                        if abs(pos_shift - round(pos_shift)) <= 1e-9:
                            pos_shift = float(round(pos_shift))

        moving_rows = work_a[use[pos]]
        n_rows = len(rows)
        row_shifts = np.full(n_rows, np.nan)
        row_qual = np.full(n_rows, np.nan)
        q_score = float(min(ref_fit.r2, mov_fit.r2))

        if n_rows == 1:
            row_shifts[0] = pos_shift
            row_qual[0] = q_score
        else:
            mov_band_est = zlp_band.crop(moving_rows, int(np.round(lo + pos_shift)), band_w)
            weak = _weak_rows(rows, config['weak_fraction']) & _weak_rows(mov_band_est, config['weak_fraction']) if config['weak_fraction'] else np.zeros(n_rows, bool)

            if config['q_mode'] == 'shared' and config['weak_fraction'] > 0:
                row_shifts[:] = pos_shift
                row_qual[:] = q_score
            else:
                # 'per_q' mode or weak_fraction == 0 (strict independent per-q evidence)
                if config['weak_fraction'] > 0 and weak.any():
                    row_shifts[weak] = pos_shift
                    row_qual[weak] = q_score
                r_lo = max(0, int(np.floor(mov_fit.center)) - config['local_radius'] - int(np.ceil(2.5 * ref_fit.sigma)))
                r_hi = min(ne, int(np.ceil(mov_fit.center)) + config['local_radius'] + int(np.ceil(2.5 * ref_fit.sigma)) + 1)
                for idx_row in np.flatnonzero(~weak):
                    rf = ref_row_fits.get(idx_row) if ref_row_fits else None
                    if rf is None:
                        continue
                    mf = _fit_voigt_cfg(
                        moving_rows[idx_row], r_lo, r_hi, config,
                        seed=rf.center + pos_shift, prior_sigma=rf.sigma, prior_eta=rf.eta,
                    )
                    if mf is not None:
                        s_i = mf.center - rf.center
                        if not opts['subchannel']:
                            s_i = float(np.round(s_i))
                        if abs(s_i - pos_shift) <= config['local_radius'] + 1.0 and abs(s_i) <= opts['limit'] + 1e-7:
                            row_shifts[idx_row] = float(np.clip(s_i, -opts['limit'], opts['limit']))
                            row_qual[idx_row] = float(min(rf.r2, mf.r2))

            sup_ok = _row_band_supported(rows, moving_rows, row_shifts, lo, band_w, opts)
            row_shifts = np.where(sup_ok, row_shifts, np.nan)
            row_qual = np.where(sup_ok, row_qual, np.nan)
            if config['weak_fraction'] > 0:
                shared += int(np.sum(weak & sup_ok))
            delta[pos][use[pos]] = row_shifts
            scores[pos][use[pos]] = row_qual
            continue

        sup_ok = _row_band_supported(rows, moving_rows, row_shifts, lo, band_w, opts)
        delta[pos][use[pos]] = np.where(sup_ok, row_shifts, np.nan)
        scores[pos][use[pos]] = np.where(sup_ok, row_qual, np.nan)

    if config.get('ncc_fallback'):
        fb_candidates = dict(ref.fallback_groups or {})
        if unmatched_for_fallback:
            mask_unmatched = np.zeros(grid.shape[:-1], dtype=bool)
            for pos in unmatched_for_fallback:
                mask_unmatched[pos] = use[pos]
            _, extra = _reference_ncc(grid, mask_unmatched, config)
            fb_candidates.update(extra)
        if fb_candidates:
            shared += _match_ncc_groups(fb_candidates, grid, use, delta, scores, dq, config)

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
        lo, hi = max(0, -k), min(n, n - k)
        out = np.full(a.shape, np.nan)
        if lo < hi:
            part = moved[..., lo + k:hi + k]
            np.copyto(out[..., lo:hi], part, where=finite[..., None] & np.isfinite(part))
        return out
    return align_energy(moved, delta, 0.)
