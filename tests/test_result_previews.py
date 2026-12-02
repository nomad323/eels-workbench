"""Result-only Power-law preview regression; diagnostics remain available for explicit inspection."""
import unittest
from unittest.mock import patch
import numpy as np

from workbench.blocks.spectral_blocks import _render_powerlaw
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket


class ResultPreviewTests(unittest.TestCase):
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
