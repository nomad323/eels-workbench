"""Synthetic hot-path timings; one case per process to isolate peak RSS.

Run from the project root: .venv/bin/python -m tests.benchmark_workbench CASE
Linux RSS includes imports/input/output. No raw data, service, or recipe writes.
"""
import argparse
import json
import resource
from time import perf_counter
import tempfile

import numpy as np

from tests.test_state_efficiency import fixture
from tests.test_toolbox_zlp import synthetic
from tests.test_workflow_blocks import WorkflowBlockTests
from workbench.blocks.spectral_blocks import _scale_pearson_background
from workbench.kernels.fitting_kk import FiniteCellKK, WindowIntegral, fit_powerlaw_background, fourier_log_deconv, strict_axis_sum
from workbench.kernels.row_resampling import warp_cube
from workbench.kernels.spatial import register_2d
from workbench.kernels.toolbox_background import default_settings
from workbench.kernels.vacuum_background import VacuumFFT, fit_vacuum, strict_interp
from workbench.vacuum_zlp import DEFAULTS
from workbench.workflow_export import build_workflow_exports
from workbench.zlp_toolbox import _fit_spectra


def setup(case):
    rng = np.random.default_rng(179)
    if case.startswith('fit-'):
        method = case.removeprefix('fit-')
        e, y, _, windows, _ = synthetic(method)
        if method in ('toolbox-pearson', 'exp2', 'power'):
            # Many more measured channels than fit channels.
            e = np.r_[e, e[-1] + np.arange(1, 2049 - len(e))]
            y = np.pad(y, (0, len(e) - len(y)), mode='edge')
        n = 6144 if method.startswith('exppoly') else 384
        data = y * rng.uniform(.7, 1.3, (n, 1)) * rng.uniform(.995, 1.005, (n, len(e)))
        data[::83, 30] = np.nan
        settings = default_settings(method)
        return lambda: _fit_spectra(data, e, windows, windows, method, settings)
    if case.startswith('vacuum-'):
        mode = case.removeprefix('vacuum-')
        e = np.arange(-1024., 1024.)
        shape = np.exp(-.5 * (e / 3.) ** 2)
        fft = VacuumFFT(e, shape, DEFAULTS['padding_factor']) if mode == 'voigt' else None
        if fft:
            y = fft.evaluate(e, .3, 2.5 ** 2, .8)
        else:
            y = strict_interp(e, shape, e - .4)
        data = y * rng.uniform(500., 1000., (256, 1))
        kwargs = dict(template_e=e, template_y=shape, mode=mode, settings=DEFAULTS, fft=fft)
        windows = [[-28., 28.]]
        # Compare the adapter as well as the solve, with the previous callback
        # API on the baseline and the prepared callback API on newer versions.
        from inspect import signature
        if 'prepare_fn' in signature(_fit_spectra).parameters:
            from workbench.kernels.vacuum_background import prepare_vacuum
            callback = lambda w: prepare_vacuum(e, w, **kwargs)
        else:
            callback = lambda x, y, w: fit_vacuum(x, y, w, **kwargs)
        return lambda: _fit_spectra(data, e, windows, windows, 'vacuum', DEFAULTS, callback, 4 if fft else 2)
    if case == 'preview':
        def preview():
            with tempfile.TemporaryDirectory() as directory:
                engine = fixture(directory, shape=(1, 1, 64), count=1)
                h = rng.random((384, 512))
                pkt = engine.cached_packets['n0']
                engine.cached_packets['n0'] = pkt.copy_with(haadf=h, data=np.broadcast_to(pkt.data, h.shape + (64,)))
                for i in range(40):
                    engine.spectrum_preview('n0', {'y': i, 'x': 128})
        return preview
    if case == 'export':
        fixture_case = WorkflowBlockTests()
        fixture_case.setUp()
        engine, item, root = fixture_case.engine, fixture_case.item, fixture_case.root
        for _ in range(4):
            engine.add_child_block(root.node_id, 'eels_spatial_integrate')
        engine.add_child_block(root.node_id, 'export_sink', {'formats': ['png'], 'figure_keys': [f'{root.node_id}::mean']})
        def export():
            try:
                return build_workflow_exports(engine, [item])
            finally:
                fixture_case.doCleanups()
        return export
    if case == 'kk-prepare':
        e = np.arange(1., 2049.)
        return lambda: FiniteCellKK.prepare(e - .49, e + .49)
    if case == 'registration':
        a = rng.normal(size=(192, 256))
        b = np.roll(a, (2, -3), axis=(0, 1))
        a[::31] = np.nan
        return lambda: register_2d(a, b)
    a = rng.uniform(1., 1000., (64, 96, 1024))
    a[::17, ::13, :3] = np.nan
    e = np.arange(a.shape[-1], dtype=float) + 10.
    if case == 'core-power':
        return lambda: fit_powerlaw_background(e, a, (150., 430.), bg_windows=[(150., 220.), (280., 430.)])
    if case == 'pearson-scale':
        return lambda: _scale_pearson_background(a, 1000. / (1. + (e - 512.) ** 2), (e > 455.) & (e < 565.))
    if case == 'sum':
        return lambda: strict_axis_sum(a, (0, 1))
    if case == 'window':
        integral = WindowIntegral.prepare(e, (300.4, 550.7))
        return lambda: integral.apply(a)
    if case == 'warp':
        return lambda: warp_cube(a, np.linspace(-3.1, 4.5, len(a)))
    if case == 'fourier':
        return lambda: fourier_log_deconv(a, e - 512., (-52., 52.))
    raise ValueError(f'Unknown case: {case}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case')
    case = parser.parse_args().case
    run = setup(case)
    started = perf_counter()
    result = run()
    print(json.dumps(dict(case=case, seconds=perf_counter() - started,
                          peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)))
    return result


if __name__ == '__main__':
    main()
