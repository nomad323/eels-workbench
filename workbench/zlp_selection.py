"""One support decision for initial discovery, actual fits and previews."""
import numpy as np

from .fit_windows import _integer, parse_windows, resolve_windows
from .kernels.signal_regions import annotation_mask, exclude_regions, interval_mask, runs, signal_candidates
from .zlp_models import UNIFIED, model_of


def select_windows(pkt, params, *, diagnostics=True):
    model = model_of(UNIFIED, params)
    if params.get('window_mode') == 'legacy':
        raise ValueError('统一零峰拟合请使用绝对能量窗，不使用旧百分比窗')
    automatic = params.get('window_mode') == 'auto' and not parse_windows(params.get('primary_windows'))
    primary, editor, notes = resolve_windows(
        pkt, {**params, 'window_mode': 'default'} if automatic else params,
        positive_only=model == 'power', diagnostics=diagnostics or automatic)
    protected = parse_windows(params.get('protect_windows'), '信号保护区') or []
    quiet = (parse_windows(params.get('quiet_windows'), '零净谱区') or []) if params.get('refine') else []
    editor.update(protected=protected, quiet=quiet)
    if (params.get('refine') and params.get('spline_loss') == 'counts'
            and params.get('guard_negative') and params.get('negative_weight', 0.) > 0):
        editor['upper'] = parse_windows(params.get('upper_windows'), '单向上界') or []
    if not primary:
        return primary, editor, notes
    e = editor['x']
    if model == 'power' and any(a <= 0 for a, b in primary):
        raise ValueError('Power 只适用于正能侧；请调整主拟合窗或重新选择默认窗')
    if automatic:
        y = editor['y']
        smooth = _integer(params, 'auto_smooth_channels', 9, 5)
        mask = signal_candidates(e, y, smooth=smooth, sigma=float(params.get('auto_peak_sigma', 4.)),
                                 padding=_integer(params, 'auto_peak_padding', 3, 1),
                                 core=_integer(params, 'auto_elastic_half_channels', 5, 0))
        eligible = np.isfinite(y)
        for a, b in runs(eligible):
            if b - a < 2 * smooth:
                eligible[a:b] = False
        mask &= interval_mask(e, primary)
        step = np.median(abs(np.diff(e)))
        detected = [[float(min(e[a], e[b-1]) - step/2), float(max(e[a], e[b-1]) + step/2)] for a, b in runs(mask)]
        protected = protected + detected
        editor.update(mode='auto', detected=detected, algorithm='finite-run median + asinh + multi-scale DoG consensus')
        notes.append('自动保护为均谱候选，局部弱峰、宽峰或近零模式可能漏检；请复核橙色区间。')
    else:
        eligible = np.ones(len(e), bool)
    excluded = annotation_mask(e, protected) | ~eligible
    if automatic and model == 'power' and params.get('power_mode') != 'mixture':
        excluded |= editor['y'] <= 0
    bands = exclude_regions(e, primary, excluded, inclusive=model == 'pearson',
                            minimum=_integer(params, 'min_window_channels', 2, 1))
    editor.update(protected=protected, effective=bands, excluded=excluded)
    if automatic:
        editor['primary'] = bands
    if not bands:
        editor['reason'] = '避峰后没有足够连续的背景通道，请调整保护区或手动选窗'
        return None, editor, notes + [editor['reason']]
    if not automatic and bands != primary:
        notes.append('信号保护区优先；仅使用主窗内剩余有效段拟合，过短片段已排除。')
    return bands, editor, notes
