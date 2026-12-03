"""Blocks downstream of ZLP Align must accept spectra whose only missing channels are at the two ends."""
import unittest

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY
from workbench.blocks import load_builtin_blocks
from workbench.kernels.fitting_kk import fourier_log_deconv
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket


def plural_scattering(energy, t_over_lambda=0.8):
    """Exact Poisson plural scattering of a Gaussian plasmon behind a Gaussian zero-loss peak."""
    zero = int(np.argmin(np.abs(energy)))
    order = (np.arange(len(energy)) - zero) % (4 * len(energy))
    def padded(values):
        out = np.zeros(4 * len(energy))
        out[order] = values
        return out
    zlp = np.exp(-0.5 * (energy / 0.15) ** 2)
    zlp /= zlp.sum()
    single = np.where(energy > 0, np.exp(-0.5 * ((energy - 15.) / 1.5) ** 2), 0.)
    single *= t_over_lambda / single.sum()
    spectrum = np.fft.irfft(np.fft.rfft(padded(zlp)) * np.exp(np.fft.rfft(padded(single))), 4 * len(energy))
    return 1e6 * np.exp(-t_over_lambda) * spectrum[order]


class NanEdgeTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()
        self.energy = -10. + np.arange(2048) * 0.05  # to 92 eV: plural scattering has decayed at the end
        self.spectrum = plural_scattering(self.energy)

    def compute(self, block_id, packet, **params):
        block = BLOCK_REGISTRY[block_id]
        output = block.compute_fn(packet, {**block.default_params(), **params}, {})
        return output, block.render_fn(output, {**block.default_params(), **params}, {})

    def aligned_cube(self):
        """What ZLP Align returns: every spectrum shifted, NaN where the shift left no measured channel."""
        rng = np.random.default_rng(4)
        cube = np.empty((6, 8, len(self.energy)))
        haadf = rng.normal(100., 20., (6, 8))
        for index in np.ndindex(6, 8):
            shift = int(rng.integers(-6, 7)) or 3
            row = np.roll(self.spectrum * (1 + haadf[index] / 200.), shift)
            row[:shift] = np.nan if shift > 0 else row[:shift]
            if shift < 0:
                row[shift:] = np.nan
            cube[index] = row
        self.assertTrue(np.isnan(cube).any(axis=-1).all())
        return DataPacket(sample_id="aligned", axes=["y", "x", "E"], data=cube, haadf=haadf,
                          coords={"E": AxisCoord(0.05, -10., "eV")})

    def test_fourier_log_accepts_missing_edges_and_rejects_interior_gaps(self):
        reference, expected = fourier_log_deconv(self.spectrum, self.energy, (-1., 1.), 0.001)
        edges = self.spectrum.copy()
        edges[:7] = np.nan
        edges[-5:] = np.nan
        gap = self.spectrum.copy()
        gap[600] = np.nan  # between the zero-loss peak and the plasmon
        zero_loss = self.spectrum.copy()
        zero_loss[int(np.argmin(np.abs(self.energy)))] = np.nan
        result, info = fourier_log_deconv(np.stack([edges, gap, zero_loss]), self.energy, (-1., 1.), 0.001)
        self.assertEqual(info["valid_spectra"], 1)
        self.assertAlmostEqual(info["median_t_over_lambda"], expected["median_t_over_lambda"], places=3)
        self.assertTrue(np.isnan(result[1:]).all())
        self.assertTrue(np.isnan(result[0, :7]).all() and np.isnan(result[0, -5:]).all())
        loss = (self.energy > 3) & (self.energy < 35)
        np.testing.assert_allclose(result[0, loss], reference[loss], atol=0.01 * reference[loss].max())

    def test_fourier_log_block_after_energy_alignment(self):
        packet = self.aligned_cube()
        output, (figures, metrics, status, _) = self.compute("fourier_kk_transform", packet)
        self.assertEqual(metrics["valid_spectra"], 48)
        self.assertEqual(status, "ok")
        self.assertTrue(figures)
        np.testing.assert_array_equal(np.isnan(output.data), np.isnan(packet.data))

    def test_fourier_log_block_reports_when_no_spectrum_is_usable(self):
        cube = np.tile(self.spectrum, (2, 3, 1))
        cube[..., 600] = np.nan
        packet = DataPacket(sample_id="gaps", axes=["y", "x", "E"], data=cube, coords={"E": AxisCoord(0.05, -10., "eV")})
        output, (figures, _, status, reason) = self.compute("fourier_kk_transform", packet)
        self.assertTrue(output.meta["unavailable"])
        self.assertEqual((figures, status), ([], "needs_review"))
        self.assertIn("Fourier-Log", reason)

    def test_partition_after_energy_alignment(self):
        packet = self.aligned_cube()
        for method in ("haadf_quantile", "spectral_kmeans"):
            with self.subTest(method=method):
                output, (figures, _, _, _) = self.compute("auto_partition", packet, method=method, n_regions=3)
                labels = output.meta["partition_label_map"]
                self.assertTrue((labels >= 0).all())
                self.assertEqual(set(output.series), {"area 1", "area 2", "area 3"})
                self.assertTrue(figures)
                for name, mean in output.series.items():
                    mask = output.masks[name]
                    np.testing.assert_allclose(mean, np.nanmean(packet.data[mask], axis=0), rtol=1e-12)
                np.testing.assert_allclose(output.data, np.nanmean(packet.data.reshape(-1, len(self.energy)), axis=0), rtol=1e-12)

    def test_partition_of_complete_spectra_is_unchanged(self):
        packet = self.aligned_cube()
        complete = packet.copy_with(data=np.where(np.isnan(packet.data), 1., packet.data))
        output, _ = self.compute("auto_partition", complete, method="spectral_kmeans")
        for name, mean in output.series.items():
            np.testing.assert_allclose(mean, complete.data[output.masks[name]].mean(axis=0), rtol=1e-12)

    def test_partition_ignores_pixels_without_any_measured_channel(self):
        packet = self.aligned_cube()
        data = packet.data.copy()
        data[0, 0] = np.nan
        output, _ = self.compute("auto_partition", packet.copy_with(data=data), method="haadf_quantile")
        self.assertEqual(output.meta["partition_label_map"][0, 0], -1)
        self.assertEqual(int((output.meta["partition_label_map"] >= 0).sum()), 47)


if __name__ == "__main__":
    unittest.main()
