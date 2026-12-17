"""Display-only model evaluation. Never changes scientific prediction support.

Windows still define scientific fits/support. Curves outside that support are
explicit diagnostic extrapolation, not new observations or downstream data.
"""
import numpy as np

from .background_scope import RANGES, selected_q
from .kernels.nan_lines import pretrim_indices
from .spectrum_preview import local_curve


def full_background_curve(pkt, indices):
    if pkt.background is None:
        return None
    existing = local_curve(pkt, pkt.background, indices)
    if 'correction' in pkt.meta.get('zlp_fit', {}):
        return existing  # never substitute the uncorrected analytic function in previews
    report = pkt.meta.get('toolbox_zlp', {})
    indices = pretrim_indices(pkt, indices)
    if ranges := pkt.meta.get(RANGES):
        q = selected_q(ranges, indices['q'])
        if q is None:
            return existing
        indices['q'] = q  # per-spectrum model diagnostics are on the compact fit grid
    e = pkt.axis_values('E')
    try:
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            if report.get('configured') and report.get('method') in ('toolbox-pearson', 'exppoly2', 'exppoly3', 'exppoly4', 'power', 'exp2'):
                fit = report['main']['primary']
                index = tuple(indices[a] for a in report['fit_axes'])
                if not bool(fit['success'][index]):
                    return existing
                p = fit['parameters'][index]
                emev = e * report['energy_to_mev']
                x = emev / report['settings']['energy_scale_mev']
                method = report['method']
                if method.startswith('exppoly'):
                    bg = np.exp(np.polynomial.polynomial.polyval(x, p))
                elif method == 'toolbox-pearson':
                    a, width, m, center = p
                    bg = a * np.exp(-m * np.log1p(np.expm1(np.log(2) / m) * (2 * (emev - center) / width) ** 2))
                elif method == 'power':
                    bg = np.where(emev > 0, p[0] * np.exp(p[1] * np.log(x)), np.nan)
                else:
                    bg = p[0] * np.exp(p[1] * x) + p[2] * np.exp(p[3] * x)
            elif 'pl_info' in pkt.meta and 'parameters' in pkt.meta['pl_info']:
                index = tuple(indices[a] for a in pkt.axes if a != 'E')
                loga, exponent = pkt.meta['pl_info']['parameters'][index]
                effective = e + pkt.meta['pl_info'].get('energy_shift', 0.)
                bg = np.where(effective > 0, np.exp(loga - exponent * np.log(effective)), np.nan)
            else:
                return existing  # Pearson is already full-range; vacuum cannot invent template tails.
    except (KeyError, IndexError, TypeError, ValueError):
        return existing
    return np.where(np.isfinite(bg), bg, np.nan)


def display_range(pkt, params):
    if not params.get('display_from_fit_start', False):
        return None
    windows = pkt.meta.get('window_editor', {}).get('primary', [])
    if not windows:
        return None
    factor = 1000. if pkt.coords.get('E') and pkt.coords['E'].unit == 'eV' else 1.
    return min(a for a, _ in windows) / factor, float(np.max(pkt.axis_values('E')))
