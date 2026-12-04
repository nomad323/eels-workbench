"""Result-only Power-law preview regression; diagnostics remain available for explicit inspection."""
import io
import os
import unittest
from unittest.mock import patch
import numpy as np

from workbench.blocks.spectral_blocks import _render_powerlaw
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket


class ResultPreviewTests(unittest.TestCase):
    def test_one_shot_layout_matches_previous_png_svg_and_traces(self):
        from matplotlib import rc_context
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from workbench import plotting

        def previous(fig, slot_id, title, subtitle='', dpi=150, interactive_trace=None):
            FigureCanvasAgg(fig)
            fig.tight_layout(pad=1.1)
            png, svg = io.BytesIO(), io.BytesIO()
            fig.savefig(png, format='png', dpi=dpi)
            fig.savefig(svg, format='svg')
            return plotting.RenderedFigure(slot_id, title, subtitle, png.getvalue(), svg.getvalue(), interactive_trace or {})

        e = np.arange(-24., 24.)
        a = np.sin(e + np.arange(8)[:, None])
        a[0, 0] = np.nan
        plots = [lambda: plotting.make_image_figure(a, slot_id='image', title='校准后 E–q', x_vals=e, y_vals=np.arange(8), norm_mode='asinh'),
                 lambda: plotting.make_spectra_figure(e, {'残差': a[0]}, slot_id='spec', title='残差', shaded_windows=[(1., 4., 'red')]),
                 lambda: plotting.make_comparison_image_figure(a, a, np.arange(8), slot_id='compare', title='对比')]
        with patch.dict(os.environ, SOURCE_DATE_EPOCH='946684800'), rc_context({'svg.hashsalt': 'test'}):
            for draw in plots:
                with patch.object(plotting, '_export_figure', previous):
                    expected = draw()
                result = draw()
                with self.subTest(slot=result.slot_id):
                    self.assertTrue(result.png_bytes == expected.png_bytes, 'PNG changed')
                    self.assertTrue(result.svg_bytes == expected.svg_bytes, 'SVG changed')
                    self.assertEqual(result.interactive_trace, expected.interactive_trace)

    def test_exported_spectrum_legend_is_inside_the_upper_right(self):
        from workbench import plotting

        with patch.object(plotting, '_export_figure', wraps=plotting._export_figure) as export:
            plotting.make_spectra_figure(np.arange(4.), {'rising': [0., 1., 2., 3.]},
                                         slot_id='spec', title='Spectrum')
        ax = export.call_args.args[0].axes[0]
        key = ax.get_legend().get_window_extent()
        frame = ax.get_window_extent()
        self.assertGreater(key.x0, frame.x0)
        self.assertGreater(key.y0, frame.y0)
        self.assertLess((frame.x1 - key.x1) / frame.width, 0.05)
        self.assertLess((frame.y1 - key.y1) / frame.height, 0.05)
        self.assertLess(key.x1, frame.x1)
        self.assertLess(key.y1, frame.y1)

    def test_export_only_encodes_the_selected_formats_without_affecting_normal_draw(self):
        from matplotlib import rc_context
        from workbench import plotting

        e = np.arange(40.)
        line = lambda: plotting.make_spectra_figure(e, {'curve': e ** 2}, slot_id='spec', title='Spectrum')
        image = lambda: plotting.make_image_figure(e.reshape(5, 8), slot_id='map', title='Map')
        with patch.dict(os.environ, SOURCE_DATE_EPOCH='946684800'), rc_context({'svg.hashsalt': 'test'}):
            full_line, full_map = line(), image()
            with plotting.export_figure_slots({'spec': {'svg'}, 'map': {'html'}}):
                alternate_line, alternate_map = line(), image()
                self.assertEqual(alternate_line.svg_bytes, full_line.svg_bytes)
                self.assertEqual(alternate_line.png_bytes, b'')
                self.assertEqual(alternate_map.png_bytes, full_map.png_bytes)
                self.assertEqual(alternate_map.svg_bytes, b'')
            with plotting.export_figure_slots({'spec': {'html'}}):
                interactive = line()
                self.assertEqual(interactive.interactive_trace, full_line.interactive_trace)
                self.assertFalse(interactive.png_bytes or interactive.svg_bytes)
                omitted = image()
                self.assertEqual(omitted.slot_id, 'map')
                self.assertFalse(omitted.png_bytes or omitted.svg_bytes)
            self.assertEqual(line().png_bytes, full_line.png_bytes)

    def test_powerlaw_1d_has_a_separate_net_spectrum_without_removing_diagnostics(self):
        signal = np.linspace(-1.0, 4.0, 64)
        packet = DataPacket(sample_id="synthetic_net", axes=["E"], data=signal,
                            coords={"E": AxisCoord(1.0, 400.0, "eV")})
        with patch("workbench.blocks.spectral_blocks.make_spectra_figure") as spectra:
            _render_powerlaw(packet, {}, {})
        self.assertEqual([call.kwargs["slot_id"] for call in spectra.call_args_list],
                         ["powerlaw_fit_diagnostic", "powerlaw_net_spectrum"])
        curves = spectra.call_args_list[-1].args[1]
        self.assertEqual(list(curves), ["净 EELS"])
        np.testing.assert_array_equal(curves["净 EELS"], signal)  # Preserve negative scientific residuals.

    def test_region_spectra_do_not_get_a_redundant_mean_preview(self):
        signal = np.linspace(-1.0, 4.0, 64)
        packet = DataPacket(sample_id="synthetic_regions", axes=["E"], data=signal,
                            coords={"E": AxisCoord(1.0, 400.0, "eV")}, series={"区域 1": signal})
        with patch("workbench.blocks.spectral_blocks.make_spectra_figure") as spectra:
            _render_powerlaw(packet, {}, {})
        self.assertEqual([call.kwargs["slot_id"] for call in spectra.call_args_list],
                         ["powerlaw_fit_diagnostic", "powerlaw_net_series"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
