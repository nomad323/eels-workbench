"""Numerical and execution invariants for the accelerated workbench paths."""
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_toolbox_zlp import synthetic
from workbench.blocks.integrate_blocks import _compute_window_map, _render_window_map
from workbench.blocks.spectral_blocks import _scale_pearson_background
from workbench.kernels.fitting_kk import FiniteCellKK, WindowIntegral, fit_powerlaw_background, fourier_log_deconv, strict_axis_sum
from workbench.kernels.npy_io import AxisCoord
from workbench.kernels.row_resampling import warp_cube, warp_rows
from workbench.kernels.toolbox_background import default_settings, fit_profile
from workbench.packet import DataPacket
from workbench.spectrum_preview import haadf_view, raster_view, spectrum_preview
from workbench.zlp_toolbox import _fit_spectra


class PerformanceKernelTests(unittest.TestCase):
    def test_polynomial_batch_preserves_scalar_diagnostics_on_mixed_support_and_tiles(self):
        for method in ('exppoly2', 'exppoly3', 'exppoly4'):
            with self.subTest(method=method):
                e, y, _, primary, alternate = synthetic(method)
                rows = y * np.linspace(.1, 3.3, 288)[:, None]
                rows[::19, 40] = np.nan
                rows[::41, 60] = -1
                rows[::43, 3] = np.inf
                rows[2] = np.nan
                rows[3] = 0.
                data = rows.reshape(9, 32, -1).transpose(1, 0, 2)[::-1, :, ::-1]
                energy = e[::-1]
                settings = default_settings(method)
                actual_net, actual = _fit_spectra(data, energy, primary, alternate, method, settings)
                for label, windows in (('primary', primary), ('alternate', alternate)):
                    fit = actual[label]
                    for index in np.ndindex(data.shape[:-1]):
                        y = data[index]
                        if not np.isfinite(y).any():
                            self.assertFalse(actual['attempted'][index])
                            self.assertEqual(fit['failure_reason'][index], 'no measured support')
                            continue
                        expected = fit_profile(energy, y, windows, method, settings)
                        for key in ('success', 'fit_channels', 'boundary', 'window_channels', 'fit_mask'):
                            np.testing.assert_array_equal(fit[key][index], expected[key])
                        self.assertEqual(fit['failure_reason'][index], expected['reason'])
                        if expected['success']:
                            for key in ('background', 'parameters', 'mse', 'r2'):
                                np.testing.assert_allclose(fit[key][index], expected[key], rtol=2e-10, atol=1e-10, equal_nan=True)
                        else:
                            self.assertTrue(np.isnan(fit['background'][index]).all())
                np.testing.assert_allclose(actual_net, np.where(np.isfinite(data), data - actual['primary']['background'], np.nan))

    def test_rank_warning_follows_scalar_polynomial_path(self):
        e = np.linspace(1e6, 1e6 + 1e-5, 40)
        y = np.linspace(1., 2., len(e))
        windows = [[e[0] - 1, e[-1] + 1]]
        with np.errstate(all='ignore'):
            expected = fit_profile(e, y, windows, 'exppoly4')
            _, actual = _fit_spectra(np.stack((y, y)), e, windows, windows, 'exppoly4', {})
        self.assertTrue(expected['warnings'])
        self.assertEqual(actual['primary']['numerical_warnings'], sorted(set(expected['warnings'])))
        np.testing.assert_array_equal(actual['primary']['fit_mask'][0], expected['fit_mask'])
        np.testing.assert_allclose(actual['primary']['background'][0], expected['background'])

    def test_core_powerlaw_masked_and_legacy_across_tiles(self):
        e = np.arange(10., 1034.)
        profile = 1.8e6 * e ** -2.3
        rows = np.linspace(.8, 1.5, 80)[:, None] * profile
        rows[::7, 150] = np.nan
        rows[1, 75:220] = np.nan
        windows = [(70., 100.), (150., 240.)]
        for settings in ({}, {'bg_windows': windows}):
            bg, net, info = fit_powerlaw_background(e, rows, (70., 240.), **settings)
            for i in (0, 1, 7, 63, 79):
                b, n, d = fit_powerlaw_background(e, rows[i], (70., 240.), **settings)
                np.testing.assert_allclose(bg[i], b, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(net[i], n, rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(info['parameters'][i], d['parameters'], rtol=1e-11)
        self.assertTrue(np.isnan(bg[0, 150]))
        self.assertTrue(np.isnan(bg[1, 75:220]).all())

    def test_pooled_pearson_scale_matches_full_formula_and_selected_trace(self):
        rng = np.random.default_rng(125)
        y = rng.normal(size=(5, 83, 257))[:, ::-1]
        y[2, :, 127:200] = np.nan
        fit = np.arange(y.shape[-1]) > 80
        fit[202:] = False
        bg = np.exp(rng.normal(size=y.shape[-1]))
        valid = np.isfinite(y) & np.isfinite(bg) & fit
        total = np.where(valid, y * bg, 0.).sum(axis=-1)
        norm = np.where(valid, bg ** 2, 0.).sum(axis=-1)
        scale = np.divide(total, norm, out=np.full_like(total, np.nan), where=norm > 0)
        expected = np.where(np.isfinite(y), scale[..., None] * bg, np.nan)
        actual = _scale_pearson_background(y, bg, fit)
        np.testing.assert_allclose(actual, expected, atol=1e-13)
        np.testing.assert_array_equal(actual[2, 20], _scale_pearson_background(y[2, 20], bg, fit))

    def test_fourier_and_finite_cell_kk_keep_formulas_and_nan_rows(self):
        e = np.arange(-160., 160.)
        low = np.exp(-(.12 * e) ** 2)
        spectra = (1 + np.arange(160).reshape(10, 16, 1) / 100.) * low
        spectra[..., 250] += 0.1
        spectra[0, 0, 4] = np.nan
        spectra[1, 7] = -low
        data = spectra.transpose(1, 0, 2)[::-1]
        result, info = fourier_log_deconv(data, e, (-40., 40.))
        self.assertEqual(info['valid_spectra'], 158)
        for index in np.ndindex(data.shape[:-1]):
            expected, _ = fourier_log_deconv(data[index], e, (-40., 40.))
            np.testing.assert_array_equal(result[index], expected)
        e = np.arange(1., 400.)
        left, right = e - .49, e + .49
        centers = (left + right)[:, None] / 2.
        operator = FiniteCellKK.prepare(left, right)
        expected = np.log(np.maximum(np.abs((right ** 2 - centers ** 2) / (left ** 2 - centers ** 2)), 1e-300)) / np.pi
        np.testing.assert_array_equal(operator.kernel, expected)
        y = np.arange(180.)[:, None] * np.exp(-e / 80.)
        pv, moment = operator.apply(y)
        np.testing.assert_allclose(pv, y @ expected.T)
        np.testing.assert_array_equal(moment, (y * operator.weights).sum(axis=-1))
        self.assertFalse(operator.kernel.flags.writeable)

    def test_warp_and_integrals_keep_per_channel_support_on_strided_axes(self):
        rng = np.random.default_rng(45)
        a = rng.uniform(size=(6, 9, 4, 160))[:, ::-1]
        a[2, 0, 1, 2] = np.inf
        a[0, 2, 2, :] = np.nan
        before = a.copy()
        shifts = np.array([0., .5, -.25, 1., -1e-11, 8.5])
        actual = warp_cube(a, shifts)
        for idx in np.ndindex(a.shape[2:]):
            ref, _ = warp_rows(a[(slice(None), slice(None)) + idx], shifts)
            np.testing.assert_array_equal(actual[(slice(None), slice(None)) + idx], ref)
        e = np.arange(160.)
        a = np.tile(a, (1, 4, 1, 1))
        integral = WindowIntegral.prepare(e, (0.2, 109.25))
        expected = np.sum(a[..., integral.indices] * integral.weights, axis=-1)
        np.testing.assert_allclose(integral.apply(a), expected, atol=1e-12)
        for axes in ((0, 2), (-1,), (0, 1, 2, 3)):
            valid = np.isfinite(a)
            count = valid.sum(axis=axes)
            total = np.where(valid, a, 0.).sum(axis=axes)
            expected = np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)
            np.testing.assert_allclose(strict_axis_sum(a, axes), expected, atol=1e-12)
        np.testing.assert_array_equal(a[:, :9], before)

    def test_energy_window_guide_is_reused_with_nonlast_energy_axis(self):
        a = np.arange(2 * 32 * 3.).reshape(2, 32, 3)
        pkt = DataPacket(sample_id='synthetic', data=a, axes=['y', 'E', 'x'], coords={'E': AxisCoord(1., 1., 'eV')})
        result = _compute_window_map(pkt, {}, {})
        expected = a.mean(axis=(0, 2))
        np.testing.assert_array_equal(result.meta['window_map_guide'], expected)
        with patch('workbench.blocks.integrate_blocks.make_image_figure'), patch('workbench.blocks.integrate_blocks.make_spectra_figure') as curve:
            for center in (20., 60.):
                _render_window_map(result, {'center_pct': center}, {})
                self.assertIs(curve.call_args.args[1]['全域平均谱'], result.meta['window_map_guide'])

    def test_preview_reuses_only_same_frame_array_and_color_policy(self):
        pkt = DataPacket(sample_id='synthetic', data=np.ones((2, 3, 4, 20)), axes=['t', 'y', 'x', 'E'],
                         haadf=np.arange(24.).reshape(2, 3, 4))
        cache = []
        with patch('workbench.spectrum_preview.raster_view', wraps=raster_view) as render:
            first = spectrum_preview(pkt, pkt, {'t': 0, 'y': 1, 'x': 1}, haadf_cache=cache)
            expected = haadf_view(pkt, {'t': 0}, percentile=99.5)
            self.assertEqual(first['haadf'], expected)
            first['haadf']['color_stops'][0][0] = 'untrusted response mutation'
            second = spectrum_preview(pkt, pkt, {'t': 0, 'y': 1, 'x': 2}, haadf_cache=cache)
            self.assertEqual(render.call_count, 2)  # one cached frame plus the independent reference
            self.assertEqual(second['haadf'], expected)
            for p, t, params in ((pkt, 1, {}), (pkt, 1, {'haadf_cmap': 'viridis'}),
                                 (pkt.copy_with(haadf=pkt.haadf.copy()), 1, {'haadf_cmap': 'viridis'})):
                spectrum_preview(p, p, {'t': t}, haadf_cache=cache, params=params)
            self.assertEqual(render.call_count, 5)
            self.assertEqual(len(cache), 1)


if __name__ == '__main__':
    unittest.main()
