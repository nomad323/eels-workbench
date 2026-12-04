"""Shared named-energy views and bounded previews for quantitative spectrum blocks."""
import numpy as np

from .fit_windows import energy_mev, parse_windows, pooled_spectrum
from .kernels.fitting_kk import WindowIntegral
from .plotting import make_spectra_figure


def ev_axis(pkt):
    return energy_mev(pkt)[0] / 1000.


def last_e(pkt, array):
    return np.moveaxis(array, pkt.axes.index('E'), -1)


def window_ev(value):
    windows = parse_windows(value, '能窗 (eV)')
    if windows and len(windows) != 1:
        raise ValueError('请指定单个能窗，格式为 起点..终点（eV）')
    return tuple(windows[0]) if windows else None


def band_edges(e):
    step = (e[-1] - e[0]) / (len(e) - 1)
    return e[0] - step / 2, e[-1] + step / 2


def integral_plan(e, bounds):
    left, right = band_edges(e)
    lo, hi = bounds
    tol = np.finfo(float).eps * max(abs(left), abs(right)) * 8
    if lo < left - tol or hi > right + tol:
        raise ValueError('能窗超出实测通道边界；不截窗或外推')
    return WindowIntegral.prepare(e, bounds)


def output_meta(pkt):
    # Do not feed old fits, region spectra or source-grid arrays into a new operation.
    return {k: pkt.meta[k] for k in ('source_role', 'source_spatial_coordinates', 'haadf_coordinates',
                                      'zlp_axis_rezeroed', 'area_index', 'intensity_unit') if k in pkt.meta}


def number(value, name):
    try:
        n = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{name} 须为有限数') from None
    if isinstance(value, bool) or not np.isfinite(n):
        raise ValueError(f'{name} 须为有限数')
    return n


def mean_figure(pkt, slot, label, y_label):
    return make_spectra_figure(pkt.axis_values('E'), {label: pooled_spectrum(pkt)}, slot_id=slot,
                               title=label + (' · 有效谱均值' if pkt.data.ndim > 1 else ''),
                               e_label=pkt.axis_label('E'), y_label_override=y_label)
