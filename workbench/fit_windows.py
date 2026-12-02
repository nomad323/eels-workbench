"""Shared finite-support fit windows and integrated-spectrum selection.

Window discovery changes only fitting support, never measured spectra. The owner
selected +/-30 channels around calibrated zero as a starting default, not a
Toolbox/experimental acceptance criterion. Legacy JSON windows remain readable.
"""
import json
import re

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks, savgol_filter

from .block_spec import ParamSpec


def parse_windows(value, name="拟合窗"):
    if value is None or isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("["):
            try:
                value = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{name} 区间格式无效") from exc
        else:
            number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
            pairs = []
            for part in re.split(r"[,，;；\n]+", raw):
                match = re.fullmatch(rf"\s*({number})\s*(?:\.\.|:|~|～|至|–|—|-)\s*({number})\s*", part)
                if not match:
                    raise ValueError(f"{name} 请填写起点、终点，或使用 -30..-10, 10..30")
                pairs.append([float(match[1]), float(match[2])])
            value = pairs
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} 至少需要一个区间")
    for pair in value:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in pair)
                or pair[0] >= pair[1]):
            raise ValueError(f"{name} 每段须满足有限起点 < 终点")
    return [[float(a), float(b)] for a, b in value]


def display_params(*, fitting=True):
    params = [ParamSpec("spectrum_scale", "局部谱显示缩放", kind="select", tier="light", default="linear",
                        description="仅主图区的局部查看器；节点导出图件保留原有图件设置。",
                        options=[{"value": v, "label": v} for v in ("linear", "asinh", "log")])]
    if fitting:
        params.append(ParamSpec("display_from_fit_start", "从主拟合窗起点开始显示", kind="checkbox", tier="light", default=False,
                                description="仅裁切显示范围，不改变拟合窗口、科学数组或有效域。默认显示完整测量能区。"))
    return params


def window_params():
    return display_params() + [
        ParamSpec("window_mode", "选窗方式", kind="select", default="split", options=[
            {"value": "split", "label": "默认：近端 / 远端双区间"},
            {"value": "default", "label": "默认：零点左右各30通道"},
            {"value": "manual", "label": "手动：主图拖窗 / 区间输入"},
            {"value": "auto", "label": "自动：积分谱差分避峰"}]),
        ParamSpec("primary_windows", "主拟合窗 (meV)", kind="windows", default="",
                  description="可增删多段起点/终点；也兼容旧配方的 JSON 区间。修改即转为手动。"),
        ParamSpec("alternate_windows", "替代拟合窗 (meV)", kind="windows", default="",
                  description="可选；未指定时不声称有独立窗口敏感性检查。"),
        ParamSpec("default_half_channels", "零点单侧默认通道数", kind="number", default=30, min_val=1, step=1, advanced=True),
        ParamSpec("auto_smooth_channels", "自动差分平滑通道 (奇数)", kind="number", default=9, min_val=5, step=2, advanced=True),
        ParamSpec("auto_peak_sigma", "自动避峰噪声倍数", kind="number", default=4., min_val=.1, advanced=True),
        ParamSpec("auto_peak_padding", "峰周围排除通道", kind="number", default=3, min_val=1, step=1, advanced=True),
        ParamSpec("auto_elastic_half_channels", "保留零峰芯单侧通道", kind="number", default=5, min_val=0, step=1, advanced=True),
    ]


def energy_mev(pkt):
    coord = pkt.coords.get("E")
    if "E" not in pkt.axes or coord is None or coord.unit not in ("eV", "meV"):
        raise ValueError("需要明确的 eV/meV 能量标尺；不能把通道当成能量或猜测零点")
    factor = 1000. if coord.unit == "eV" else 1.
    e = pkt.axis_values("E") * factor
    if len(e) < 2 or not np.isfinite(e).all() or not (np.all(np.diff(e) > 0) or np.all(np.diff(e) < 0)):
        raise ValueError("能轴须有限且严格单调")
    return e, factor


def pooled_spectrum(pkt):
    moved = np.moveaxis(pkt.data, pkt.axes.index("E"), -1)
    data = moved.reshape(-1, moved.shape[-1])
    finite = np.isfinite(data)
    count = finite.sum(axis=0)
    return np.divide(np.sum(data, axis=0, dtype=np.float64, where=finite), count,
                     out=np.full(data.shape[-1], np.nan), where=count > 0)


def _integer(params, key, default, minimum):
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{key} 必须为不小于 {minimum} 的整数")
    return int(value)


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def resolve_windows(pkt, params, *, positive_only=False):
    """Return meV windows, editor diagnostics and nonfatal selection warnings."""
    e, factor = energy_mev(pkt)
    y = pooled_spectrum(pkt)
    primary = parse_windows(params.get("primary_windows"), "主拟合窗")
    alternate = parse_windows(params.get("alternate_windows"), "替代拟合窗")
    mode = params.get("window_mode", "manual")  # absent key = explicit legacy semantics
    if mode not in ("split", "default", "manual", "auto", "legacy"):
        raise ValueError("未知选窗方式")
    notes = []
    editor = dict(x=e, y=y, mode=mode, primary=primary or [], alternate=alternate or [],
                  y_label="有效通道积分均值 (counts)", energy_unit="meV", physical_acceptance=False)
    # Explicit old windows remain authoritative even when new defaults are merged.
    if primary is not None:
        mode = "manual"
    if mode in ("split", "default", "auto"):
        width = _integer(params, "default_half_channels", 30, 1)
        step = float(np.median(abs(np.diff(e))))
        if not e.min() <= 0 <= e.max():
            editor["reason"] = "测量能区不含标尺零点；请在积分谱上手动选窗，不自动移动零点"
            return None, None, editor, [editor["reason"]]
        bounds = [step if positive_only else -width * step, width * step]
        primary = [bounds]
        if mode == "split":
            if width < 6:
                primary = [bounds]  # tiny explicitly requested supports cannot form two valid windows
            elif positive_only:
                primary = [[step, width * step / 2], [width * step / 2, width * step]]
            else:
                primary = [[-width * step, 0.], [0., width * step]]
        if positive_only:
            notes.append("ZLP Power 默认窗仅使用正能量侧；不使用 E≤0")
        if mode == "auto":
            smooth = _integer(params, "auto_smooth_channels", 9, 5)
            padding = _integer(params, "auto_peak_padding", 3, 1)
            core = _integer(params, "auto_elastic_half_channels", 5, 0)
            threshold = float(params.get("auto_peak_sigma", 4.))
            if smooth % 2 != 1 or not np.isfinite(threshold) or threshold <= 0:
                raise ValueError("自动平滑通道须为奇数，噪声倍数须为正")
            excluded = np.zeros(len(e), bool)
            derivatives = [np.full_like(y, np.nan) for _ in range(3)]
            for start, stop in _runs(np.isfinite(y)):
                n = min(smooth, (stop - start - 1) // 2 * 2 + 1)
                if n < 5:
                    excluded[start:stop] = True
                    continue
                values = y[start:stop]
                sign = 1 if e[-1] > e[0] else -1
                small = savgol_filter(values, n, 2)
                wide = min(3 * n, (stop - start - 1) // 2 * 2 + 1)
                broad = savgol_filter(values, wide, 2)
                d1 = savgol_filter(values, n, 2, deriv=1, delta=step * sign)
                d2 = savgol_filter(values, n, 2, deriv=2, delta=step)
                derivatives[0][start:stop], derivatives[1][start:stop], derivatives[2][start:stop] = small, d1, d2
                noise = 1.4826 * np.median(abs((values - small) - np.median(values - small)))
                noise = max(float(noise), np.sqrt(max(float(np.nanmedian(abs(values))), 1.)))
                peaks, _ = find_peaks(small - broad, prominence=threshold * noise)
                curvature = -d2 * step * step
                envelope = maximum_filter1d(abs(d1) * step, size=2 * padding + 1)
                for k in peaks:
                    if abs(e[start + k]) <= core * step:
                        continue
                    # Both curvature and the first-derivative envelope must corroborate the bump.
                    if curvature[k] <= 0 or envelope[k] <= noise:
                        continue
                    excluded[max(start, start + k - padding):min(stop, start + k + padding + 1)] = True
            eligible = np.isfinite(y) & (e >= bounds[0]) & (e <= bounds[1]) & ~excluded
            if positive_only:
                eligible &= (e > 0) & (y > 0)
            minimum = _integer(params, "min_window_channels", 2, 1)
            primary = []
            for a, b in _runs(eligible):
                if b - a >= minimum + 2:  # strict fit edges consume the endpoint bins
                    primary.append(sorted([float(e[a]), float(e[b - 1])]))
            editor.update(smoothed=derivatives[0], first_derivative=derivatives[1], second_derivative=derivatives[2],
                          excluded=excluded, algorithm="finite-run Savitzky-Golay 0/1/2 derivatives + noise/prominence + first-derivative envelope")
            notes.append("自动选窗仅为积分谱避峰候选，不保证无峰或每条局部谱有支持；请在积分谱复核")
            if not primary:
                editor["reason"] = "自动候选无足够连续支持；请手动选择区间"
                return None, None, editor, notes + [editor["reason"]]
    if mode == "legacy":
        span = float(e[-1] - e[0])
        primary = [[float(e[0] + params.get(a, da) / 100 * span), float(e[0] + params.get(b, db) / 100 * span)]
                   for a, b, da, db in [("left_win_lo_pct", "left_win_hi_pct", 6, 22), ("right_win_lo_pct", "right_win_hi_pct", 70, 92)]]
        primary = [sorted(pair) for pair in primary]
    if primary is None:
        editor["reason"] = "请在积分谱选取或填写至少一段主拟合区间"
        return None, None, editor, [editor["reason"]]
    editor.update(mode=mode, primary=primary, alternate=alternate or [], independent_alternate=alternate is not None)
    return primary, alternate, editor, notes
