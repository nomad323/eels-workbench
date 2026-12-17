"""Synthetic reference alignment, vacuum-array models and support selection tests.

No experimental arrays/project scripts are executed. Metadata shape conventions
and pure numerical model equations are checked, not physical PSF acceptance.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY
from workbench.blocks import load_builtin_blocks
from workbench.blocks.geometry_blocks import _compute_haadf_align, _compute_zlp_align
from workbench.engine import WorkbenchEngine
from workbench.fit_windows import parse_windows, resolve_windows
from workbench.kernels.fitting_kk import fit_pearson_background_1d
from workbench.kernels.npy_io import AxisCoord, parse_sidecar_calibrations, scan_synchronized_directory
from workbench.kernels.spatial import sample_spatial
from workbench.kernels.vacuum_background import VacuumFFT, fit_vacuum, prepare_vacuum, strict_interp
from workbench.packet import DataPacket
from workbench.reference_align import bind_reference
from workbench.vacuum_zlp import DEFAULTS, compute_vacuum, prepare_template
from workbench.zlp_toolbox import compute_background, params_for, render_background


def packet(e, y, axes=None, **kwargs):
    axes = axes or ["E"]
    return DataPacket(sample_id="synthetic", axes=axes, data=np.asarray(y, float),
                      coords={"E": AxisCoord(float(e[1] - e[0]), float(e[0]), "meV"), **{
                          ax: AxisCoord(1., 0., "nm" if ax != "t" else "frame") for ax in axes if ax != "E"}},
                      **kwargs)


def reference(center=60.4):
    e = np.arange(121.) * 20 - 1200
    y = 5000 * np.exp(-.5 * ((np.arange(121.) - center) / 3) ** 2)
    return packet(e, y, meta={"source_role": "alignment_reference"})


class ReferenceAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def test_nion_spatial_calibrations_preserve_sequence_and_real_metadata_units_once(self):
        meta = {"is_sequence": True, "spatial_calibrations": [
            {"offset": 0., "scale": 1., "units": ""},
            {"offset": -10.060465116279067, "scale": .25, "units": "nm"},
            {"offset": -14.220930232558139, "scale": .25, "units": "nm"},
            {"offset": -11.259432968766, "scale": .11259432968766, "units": "eV"}]}
        axes, coords, info = parse_sidecar_calibrations(meta, 4, "EELS")
        self.assertEqual(axes, ["t", "y", "x", "E"])
        self.assertEqual(coords["E"].unit, "eV")
        self.assertEqual(coords["E"].offset, meta["spatial_calibrations"][-1]["offset"])
        self.assertEqual(coords["x"].unit, "nm")
        self.assertTrue(info["calibrated"])
        self.assertEqual(info["calibration_source"], "spatial_calibrations")
        axes, _, _ = parse_sidecar_calibrations({**meta, "spatial_calibrations": meta["spatial_calibrations"][:-1]}, 3, "HAADF")
        self.assertEqual(axes, ["t", "y", "x"])
        invalid = {"spatial_calibrations": [{"offset": 0., "scale": 0., "units": "meV"}]}
        self.assertEqual(parse_sidecar_calibrations(invalid, 1, "EELS")[1]["E"].scale, 0.)

    def test_nion_collection_and_datum_counts_name_axes_independent_of_file_name(self):
        # Nion export: 360 frames x 512 momentum x 1028 energy channels, no scan dimension.
        cals = [{"offset": 0., "scale": 1., "units": ""}, {"offset": -.256, "scale": .001, "units": "1/A"},
                {"offset": -1.5, "scale": .005, "units": "eV"}]
        meta = {"is_sequence": True, "collection_dimension_count": 0, "datum_dimension_count": 2,
                "dimensional_calibrations": cals}
        for modality in ("EELS", "EELS Image"):
            with self.subTest(modality=modality):
                axes, coords, _ = parse_sidecar_calibrations(meta, 3, modality)
                self.assertEqual(axes, ["t", "q", "E"])
                self.assertEqual((coords["t"].unit, coords["q"].unit, coords["E"].unit), ("frame", "1/A", "eV"))
                self.assertEqual(coords["q"].scale, .001)
        for seq, c, d, modality, expected in [
                (True, 2, 1, "EELS", ["t", "y", "x", "E"]), (False, 2, 2, "EELS", ["y", "x", "q", "E"]),
                (False, 2, 2, "EELS Image", ["y", "x", "q", "E"]), (True, 1, 2, "EELS Image", ["t", "z", "q", "E"]),
                (False, 1, 1, "EELS Image", ["x", "E"]), (True, 0, 2, "HAADF", ["t", "y", "x"])]:
            counts = {"is_sequence": seq, "collection_dimension_count": c, "datum_dimension_count": d}
            with self.subTest(counts=counts, modality=modality):
                self.assertEqual(parse_sidecar_calibrations(counts, len(expected), modality)[0], expected)

    def test_nion_counts_match_file_name_rules_for_canonical_files_and_fall_back_when_unusable(self):
        canonical = [("EELS", False, 0, 1), ("EELS", True, 0, 1), ("EELS", False, 1, 1), ("EELS", True, 1, 1),
                     ("EELS", False, 2, 1), ("EELS", True, 2, 1), ("EELS Image", False, 0, 2),
                     ("EELS Image", False, 1, 2), ("EELS Image", False, 2, 2), ("EELS Image", True, 2, 2),
                     ("HAADF", False, 0, 1), ("HAADF", False, 0, 2), ("HAADF", True, 0, 2)]
        for modality, seq, c, d in canonical:
            ndim = seq + c + d
            with self.subTest(modality=modality, seq=seq, c=c, d=d):
                self.assertEqual(parse_sidecar_calibrations({"is_sequence": seq, "collection_dimension_count": c,
                                                             "datum_dimension_count": d}, ndim, modality)[0],
                                 parse_sidecar_calibrations({"is_sequence": seq}, ndim, modality)[0])
        for counts in [{}, {"collection_dimension_count": 0}, {"datum_dimension_count": 2},
                       {"collection_dimension_count": "0", "datum_dimension_count": 2},
                       {"collection_dimension_count": 0, "datum_dimension_count": 2.},
                       {"collection_dimension_count": False, "datum_dimension_count": 2},
                       {"collection_dimension_count": -1, "datum_dimension_count": 3},
                       {"collection_dimension_count": 1, "datum_dimension_count": 2},
                       {"collection_dimension_count": 2, "datum_dimension_count": 0}]:
            for modality, expected in (("EELS", ["t", "x", "E"]), ("EELS Image", ["z", "q", "E"])):
                with self.subTest(counts=counts, modality=modality):
                    self.assertEqual(parse_sidecar_calibrations({"is_sequence": True, **counts}, 3, modality)[0], expected)
        unsupported = {"collection_dimension_count": 0, "datum_dimension_count": 3}
        self.assertEqual(parse_sidecar_calibrations(unsupported, 3, "EELS")[0], ["y", "x", "E"])
        scanned = {"collection_dimension_count": 1, "datum_dimension_count": 2}
        self.assertEqual(parse_sidecar_calibrations(scanned, 3, "HAADF")[0], ["t", "y", "x"])

    def test_global_integrated_reference_changes_only_energy_origin_independent_of_intensity(self):
        ref = reference()
        target = packet(np.arange(70.) * 20 + 12000, np.arange(70.) + 10)
        before = target.data.copy()
        out = bind_reference(target, {"ref_node_id": "ref"}, {"node_packets": {"ref": ref}})
        np.testing.assert_allclose(out.data, before)
        self.assertAlmostEqual(out.coords["E"].offset, target.coords["E"].offset - 8., places=10)
        boosted = ref.copy_with(data=ref.data * 123)
        other = bind_reference(target, {"ref_node_id": "ref"}, {"node_packets": {"ref": boosted}})
        np.testing.assert_allclose(out.data, other.data)
        self.assertAlmostEqual(out.coords["E"].offset, other.coords["E"].offset, places=10)
        np.testing.assert_array_equal(target.data, before)
        self.assertIsNone(out.background)
        self.assertFalse(out.meta["zlp_binding"]["intensity_used_for_background"])
        # Reference origin need not be inside its measured band: use its actual peak.
        off_zero = ref.copy_with(coords={"E": AxisCoord(20., 5000., "meV")})
        rebased = bind_reference(target, {"ref_node_id": "r", "rezero_axis": False}, {"node_packets": {"r": off_zero}})
        np.testing.assert_array_equal(rebased.data, before)
        self.assertAlmostEqual(rebased.coords["E"].offset, 5792., places=10)

    def test_explicit_binding_mode_waits_for_reference_without_fitting_target(self):
        target = packet(np.arange(70.) * 5 + 12000, np.arange(70.) + 10)
        params = {**BLOCK_REGISTRY["zlp_energy_align"].default_params(), "alignment_mode": "binding"}
        paused = _compute_zlp_align(target, params, {})
        self.assertTrue(paused.meta["unavailable"])
        configured = _compute_zlp_align(target, {**params, "ref_node_id": "r"}, {"node_packets": {"r": reference()}})
        self.assertNotIn("unavailable", configured.meta)
        self.assertAlmostEqual(configured.coords["E"].offset, 11992., places=8)
        ev = target.copy_with(coords={"E": AxisCoord(.005, 12., "eV")})
        converted = bind_reference(ev, {"ref_node_id": "r"}, {"node_packets": {"r": reference()}})
        self.assertAlmostEqual(converted.coords["E"].offset, 11.992, places=10)

    def test_local_reference_follows_haadf_not_equal_array_indices_and_keeps_target_spatial_companions(self):
        rng = np.random.default_rng(30)
        guide = rng.normal(100, 20, (10, 14))
        yy, xx = np.indices(guide.shape)
        center = 60 + .3 * xx + .15 * yy
        ref = packet(np.arange(121.) * 20 - 1200,
                     5000 * np.exp(-.5 * ((np.arange(121.) - center[..., None]) / 3) ** 2),
                     ["y", "x", "E"], haadf=guide, meta={"source_role": "alignment_reference"})
        target_h, _ = sample_spatial(guide, 1, -1)
        expected, _ = sample_spatial((center - 60) * 20, 1, -1)
        mid = np.nanmedian(expected)
        channels = np.arange(90.)
        science = 1000 * np.exp(-.5 * ((channels - 35 - (expected - mid)[..., None] / 20) / 4) ** 2)
        masks = {"roi": np.ones(guide.shape, bool)}
        target = packet(channels * 20 + 12000, science, ["y", "x", "E"], haadf=target_h, masks=masks,
                        background=science * .1)
        params = {"ref_node_id": "ref", "binding_max_shift": 3}
        out = bind_reference(target, params, {"node_packets": {"ref": ref}})
        mapping = out.meta["zlp_binding"]
        registration = mapping["registration"][0]
        self.assertAlmostEqual(registration["total_sample_dy"], 1., delta=.11)
        self.assertAlmostEqual(registration["total_sample_dx"], -1., delta=.11)
        valid = out.masks["zlp_binding_valid"]
        np.testing.assert_allclose(mapping["reference_zero_eV"][valid] * 1000, expected[valid], atol=2.)
        self.assertIs(out.haadf, target.haadf)
        self.assertIs(out.masks["roi"], target.masks["roi"])
        np.testing.assert_allclose(out.background, out.data * .1, equal_nan=True, atol=1e-9)
        self.assertTrue(np.isnan(out.data[~valid]).all())
        np.testing.assert_array_equal(target.data, science)

        compact = target.copy_with(data=target.data.astype('f4'), background=target.background.astype('f4'))
        ctx = {"node_packets": {"ref": ref}}
        fitted = _compute_zlp_align(compact, params, ctx)
        double = _compute_zlp_align(compact.copy_with(data=compact.data.astype('f8'),
                                    background=compact.background.astype('f8')), params, ctx)
        self.assertEqual(fitted.data.dtype, np.float32)
        self.assertEqual(fitted.background.dtype, np.float32)
        np.testing.assert_array_equal(fitted.data, double.data.astype('f4'))
        np.testing.assert_array_equal(fitted.background, double.background.astype('f4'))
        np.testing.assert_array_equal(fitted.masks["zlp_binding_valid"], valid)

    def test_local_binding_rejects_unmapped_grids_and_rezeroed_reference(self):
        ref = reference().copy_with(axes=["x", "E"], data=np.tile(reference().data, (4, 1)), coords={
            "x": AxisCoord(1, 0, "nm"), "E": reference().coords["E"]})
        target = packet(np.arange(50.), np.ones((4, 50)), ["x", "E"])
        with self.assertRaisesRegex(ValueError, "HAADF"):
            bind_reference(target, {"ref_node_id": "r"}, {"node_packets": {"r": ref}})
        with self.assertRaisesRegex(ValueError, "校能前"):
            bind_reference(target, {"ref_node_id": "r"}, {"node_packets": {"r": ref.copy_with(meta={**ref.meta, "zlp_axis_rezeroed": True})}})

    def test_sequence_binding_matches_each_frame_and_broadcasts_an_explicitly_integrated_frame(self):
        rng = np.random.default_rng(98)
        guide = rng.normal(100, 20, (7, 10))
        frames = np.stack([guide, guide * 1.2])
        centers = np.full((2, 7, 10), 60.4)
        data = 5000 * np.exp(-.5 * ((np.arange(121.) - centers[..., None]) / 3) ** 2)
        ref = packet(np.arange(121.) * 20 - 1200, data, ["t", "y", "x", "E"], haadf=frames,
                     meta={"source_role": "alignment_reference"})
        target = packet(np.arange(60.) * 20 + 12000, np.ones((2, 7, 10, 60)), ["t", "y", "x", "E"], haadf=frames.copy())
        out = bind_reference(target, {"ref_node_id": "r", "binding_max_shift": 1}, {"node_packets": {"r": ref}})
        self.assertEqual(len(out.meta["zlp_binding"]["registration"]), 2)
        self.assertAlmostEqual(out.coords["E"].offset, 11992., places=8)
        integrated = ref.copy_with(axes=["y", "x", "E"], data=data.mean(axis=0), haadf=frames.mean(axis=0),
                                  coords={k: v for k, v in ref.coords.items() if k != "t"})
        broadcast = bind_reference(target, {"ref_node_id": "r", "binding_max_shift": 1}, {"node_packets": {"r": integrated}})
        np.testing.assert_allclose(out.data, broadcast.data, equal_nan=True, atol=1e-10)

    def test_sequence_haadf_alignment_uses_y_x_not_t_and_warps_all_companions(self):
        yy, xx = np.indices((9, 15))
        guide = 20 + 500 * np.exp(-.5 * ((xx - 6 - np.sin(yy)) / 2) ** 2)
        data = np.broadcast_to(guide[None, ..., None], (2, 9, 15, 30)).copy()
        ref = packet(np.arange(30.), data, ["t", "y", "x", "E"],
                     haadf=np.broadcast_to(guide, (2, 9, 15)).copy(), background=data * .2,
                     masks={"all": np.ones((2, 9, 15), bool)})
        before = ref.data.copy()
        out = _compute_haadf_align(ref, {"align_dim": "x", "max_shift": 3}, {})
        self.assertEqual(out.meta["aligned_axis_index"], 2)
        self.assertEqual(out.meta["aligned_plane_axes"], ["y", "x"])
        self.assertEqual(out.haadf.shape, (2, 9, 15))
        np.testing.assert_allclose(out.data[..., 0], out.haadf, equal_nan=True)
        np.testing.assert_allclose(out.background, out.data * .2, equal_nan=True)
        np.testing.assert_array_equal(ref.data, before)

    def test_binding_root_and_target_dependencies_roundtrip_and_do_not_allow_reference_fitting(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); data = root / "data"; data.mkdir()
            for acq, values, offset, scale in [(1, np.arange(70.) + 10, 12., .02), (2, reference().data, -1.2, .02)]:
                stem = data / f"Sequence Synchronized EELS {acq}"
                np.save(str(stem) + ".npy", values)
                Path(str(stem) + ".json").write_text(json.dumps({"spatial_calibrations": [{"offset": offset, "scale": scale, "units": "eV"}]}))
            items = scan_synchronized_directory(data)
            engine = WorkbenchEngine(root); engine.register_datasets(items)
            main = engine.add_root_block(item=items[0])
            ref = engine.add_root_block("ingest_zlp_reference", items[1])
            align = engine.add_child_block(main.node_id, "zlp_energy_align", {"ref_node_id": ref.node_id})
            self.assertIn(ref.node_id, engine._dependencies(align))
            state = next(n for n in engine.serialize_state()["nodes"] if n["node_id"] == align.node_id)
            refs = next(p for p in state["params_schema"] if p["name"] == "ref_node_id")["options"]
            self.assertIn(ref.node_id, [p["value"] for p in refs])
            with self.assertRaises(ValueError):
                engine.add_child_block(ref.node_id, "zlp_exppoly2")
            inserted = engine.insert_on_edge(ref.node_id, align.node_id, "eels_spatial_integrate", edge_kind="reference")
            self.assertEqual(engine.nodes[align.node_id].params["ref_node_id"], inserted.node_id)
            recipe = engine.export_recipe_dict()
            engine.load_recipe_dict(recipe)
            self.assertEqual(engine.export_recipe_dict(), recipe)
            engine.delete_subtree(ref.node_id)
            self.assertNotIn(align.node_id, engine.nodes)
            self.assertIn(main.node_id, engine.nodes)
            self.assertFalse(list(engine.recipes_dir.iterdir()))


class WindowSelectionTests(unittest.TestCase):
    def test_channel_default_respects_ev_mev_units_reverse_axes_and_missing_zero(self):
        e = np.arange(-100., 101.) * 2
        pkt = packet(e, np.full_like(e, 100.))
        for candidate in (pkt, pkt.copy_with(data=pkt.data[::-1], coords={"E": AxisCoord(-2, 200, "meV")}),
                          pkt.copy_with(coords={"E": AxisCoord(.002, -.2, "eV")})):
            primary, editor, notes = resolve_windows(candidate, {"window_mode": "default"})
            self.assertEqual(primary, [[-60., 60.]])
            self.assertEqual(editor["primary"], primary)
        positive = resolve_windows(pkt, {"window_mode": "default"}, positive_only=True)[0]
        self.assertEqual(positive, [[2., 60.]])
        missing = pkt.copy_with(coords={"E": AxisCoord(1., 500., "meV")})
        self.assertIsNone(resolve_windows(missing, {"window_mode": "default"})[0])
        np.testing.assert_array_equal(pkt.data, 100.)

    def test_manual_legacy_json_and_friendly_ranges_do_not_require_brackets(self):
        expected = [[-30., -10.], [10., 30.]]
        for value in (expected, "[[-30,-10],[10,30]]", "-30..-10, 10..30", "-30--10,10-30", "-30至-10;10:30"):
            self.assertEqual(parse_windows(value), expected)
        for bad in ("[[NaN,2]]", "3..2", "one", [[True, 2]], []):
            with self.assertRaises(ValueError):
                parse_windows(bad)

    def test_automatic_uses_integrated_finite_support_and_derivative_peak_exclusion_without_changing_data(self):
        rng = np.random.default_rng(48)
        e = np.arange(-100., 101.)
        y = 100 + 3000 * np.exp(-.5 * (e / 2) ** 2) + 1000 * np.exp(-.5 * ((e - 20) / 1.8) ** 2)
        a = np.tile(y, (4, 1)) + rng.normal(0, 3, (4, len(e)))
        a[0, 110:115] = np.nan
        pkt = packet(e, a, ["x", "E"]); before = a.copy()
        primary, editor, notes = resolve_windows(pkt, {"window_mode": "auto", "auto_smooth_channels": 7, "auto_peak_sigma": 3.})
        self.assertTrue(primary)
        self.assertTrue(any(editor["excluded"][(e >= 18) & (e <= 22)]))
        self.assertFalse(editor["excluded"][e == 0].any())
        self.assertFalse(any(lo < 20 < hi for lo, hi in primary))
        self.assertTrue(np.isfinite(editor["y"][110:115]).all())
        self.assertEqual(editor["first_derivative"].shape, e.shape)
        self.assertEqual(editor["second_derivative"].shape, e.shape)
        self.assertIn("候选", " ".join(notes))
        np.testing.assert_array_equal(pkt.data, before)

    def test_new_blocks_use_default_windows_but_explicit_old_ranges_and_manual_drafts_survive(self):
        e = np.arange(-100., 101.)
        pkt = packet(e, np.exp(4 - .1 * (e / 100) ** 2))
        params = {p.name: p.default for p in params_for("exppoly2")}
        output = compute_background(pkt, params, {}, method="exppoly2")
        self.assertEqual(output.meta["toolbox_zlp"]["primary_windows_mev"], [[-30., 0.], [0., 30.]])
        self.assertNotIn("alternate", output.meta["toolbox_zlp"]["main"])
        self.assertTrue(np.isnan(output.data[abs(e) > 30]).all())
        legacy = compute_background(pkt, {**params, "primary_windows": "-80..-40,40..80"}, {}, method="exppoly2")
        self.assertEqual(legacy.meta["toolbox_zlp"]["primary_windows_mev"], [[-80., -40.], [40., 80.]])
        draft = compute_background(pkt, {**params, "window_mode": "manual"}, {}, method="exppoly2")
        self.assertTrue(draft.meta["unavailable"])
        self.assertEqual(render_background(draft, params, {})[0], [])

    def test_all_zero_peak_blocks_expose_only_primary_window_controls(self):
        for block_id in ("pearson_background", "zlp_toolbox_pearson", "zlp_exppoly2", "zlp_exppoly3",
                         "zlp_exppoly4", "zlp_power", "zlp_exp2", "zlp_vacuum"):
            with self.subTest(block_id=block_id):
                names = {p.name for p in BLOCK_REGISTRY[block_id].params}
                self.assertIn("primary_windows", names)
                self.assertNotIn("alternate_windows", names)
                self.assertNotIn("show_sensitivity", names)

    def test_pooled_pearson_supports_named_nonlast_energy_and_independent_series(self):
        from workbench.blocks.spectral_blocks import _compute_pearson_bg, _render_pearson_bg
        e = np.arange(-100., 101.)
        shape = 50 + 5000 * (1 + (e / 5) ** 2) ** -2
        pkt = packet(e, np.stack([shape, shape * 2], axis=1), ["E", "x"], series={"region": shape * 3})
        params = BLOCK_REGISTRY["pearson_background"].default_params()
        params.update(primary_windows="-30..-10,10..30")
        with patch("workbench.blocks.spectral_blocks.fit_pearson_background_1d", wraps=fit_pearson_background_1d) as fit:
            out = _compute_pearson_bg(pkt, {**params, "alternate_windows": "invalid", "show_sensitivity": True}, {})
        self.assertEqual(fit.call_count, 1)
        self.assertEqual(out.data.shape, pkt.data.shape)
        self.assertEqual(out.series["region"].shape, e.shape)
        self.assertFalse(np.array_equal(out.series["region"], pkt.series["region"]))
        self.assertNotIn("pearson_window_delta_1d", out.meta)
        self.assertNotIn("alternate", out.meta["window_editor"])
        self.assertEqual(_render_pearson_bg(out, params, {})[0][-1].slot_id, "pearson_residual_2d_map")


class VacuumBackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def test_fourier_transfer_matches_source_equation_and_zero_width_identity(self):
        e = np.arange(-100., 101.)
        values = np.exp(-.5 * (e / 2) ** 2)
        fft = VacuumFFT(e, values, .5)
        np.testing.assert_allclose(fft.evaluate(e, 0, 0, 0), values, atol=5e-16)
        shift, sigma, gamma, amplitude = .3, 2.5, .8, 930.
        f = np.fft.rfftfreq(fft.n, d=1.)
        reference = amplitude * np.fft.irfft(np.fft.rfft(np.pad(values, fft.pad, mode="edge")) *
                    np.exp(-2 * np.pi ** 2 * sigma ** 2 * f ** 2 - 2 * np.pi * gamma * abs(f) - 2j * np.pi * shift * f), n=fft.n)
        np.testing.assert_allclose(amplitude * fft.evaluate(e, shift, sigma ** 2, gamma),
                                  reference[fft.pad:fft.pad + len(e)], atol=1e-12)
        self.assertAlmostEqual(reference.sum(), amplitude * fft.vac.sum(), places=9)
        self.assertFalse(fft.info["physical_acceptance"])
        self.assertIn("periodic", fft.info["boundary_policy"])

    def test_direct_template_wls_recovers_shift_and_scale_with_fixed_floor_not_free_constant(self):
        e = np.arange(-100., 101.)
        template = np.exp(-.5 * (e / 3) ** 2)
        y = 8000 * strict_interp(e, template, e - .4) + 2
        y[(e > 70) & (e < 75)] -= 3
        result = fit_vacuum(e, y, [[-30, 30]], template_e=e, template_y=template, mode="direct", settings={**DEFAULTS, "fixed_baseline": 2.})
        self.assertTrue(result["success"], result["reason"])
        np.testing.assert_allclose(result["parameters"], [8000, .4], rtol=1e-7, atol=1e-7)
        self.assertLess(np.nanmin(y - result["background"]), 0)
        self.assertTrue(np.isnan(result["background"][e - .4 < e.min()]).all())

    def test_voigt_fit_recovers_synthetic_model_and_preserves_signed_nan_support(self):
        e = np.arange(-100., 101.)
        shape = np.exp(-.5 * (e / 2) ** 2)
        fft = VacuumFFT(e, shape)
        y = 8000 * fft.evaluate(e, .3, 2.5 ** 2, .8)
        y[-3] = np.nan
        result = fit_vacuum(e, y, [[-30, 30]], template_e=e, template_y=shape, mode="voigt", settings=DEFAULTS, fft=fft)
        self.assertTrue(result["success"], result["reason"])
        np.testing.assert_allclose(result["parameters"], [8000, .3, 2.5, .8], rtol=1e-6, atol=1e-6)
        self.assertTrue(np.isnan(result["background"][-3]))

    def test_missing_gaps_negative_psf_and_failed_solver_are_not_silently_zeroed(self):
        e = np.arange(-100., 101.)
        shape = np.exp(-.5 * (e / 3) ** 2)
        gap = shape.copy(); gap[180] = np.nan
        with self.assertRaisesRegex(ValueError, "连续"):
            VacuumFFT(e, gap)
        negative = shape.copy(); negative[-1] = -1
        with self.assertRaisesRegex(ValueError, "非负"):
            VacuumFFT(e, negative)
        self.assertTrue(np.isnan(strict_interp(e, gap, np.array([80.25])))[0])
        failed = fit_vacuum(e, 5000 * VacuumFFT(e, shape).evaluate(e, 2, 40., 3.),
                            [[-30, 30]], template_e=e, template_y=shape, mode="voigt",
                            settings={**DEFAULTS, "max_nfev": 1})
        self.assertFalse(failed["success"])
        self.assertIsNone(failed["background"])

    def test_packet_adapter_fits_series_and_all_named_positions_without_mutating_inputs(self):
        e = np.arange(-100., 101.)
        shape = np.exp(-.5 * (e / 3) ** 2)
        reference = packet(e, shape * 10000)
        pkt = packet(e, np.stack([shape * 8000, shape * 4000], axis=1), ["E", "x"],
                     series={"region": shape * 16000})
        params = BLOCK_REGISTRY["zlp_vacuum"].default_params()
        params["show_fit"] = True
        params.update(alternate_windows="invalid", show_sensitivity=True)
        with patch("workbench.vacuum_zlp.prepare_vacuum", wraps=prepare_vacuum) as prepare:
            out = compute_vacuum(pkt, params, {"vacuum_packet": reference})
        self.assertEqual(prepare.call_count, 2)  # main batch and independent companion spectrum only
        self.assertEqual(out.data.shape, pkt.data.shape)
        np.testing.assert_allclose(out.data, 0, atol=1e-6)
        np.testing.assert_allclose(out.series["region"], 0, atol=1e-6)
        np.testing.assert_array_equal(reference.data, shape * 10000)
        self.assertFalse(out.meta["toolbox_zlp"]["physical_acceptance"])
        self.assertEqual(out.meta["toolbox_zlp"]["settings"]["fixed_baseline"], 0.)
        self.assertNotIn("alternate", out.meta["toolbox_zlp"]["main"])
        figures = render_background(out, params, {})[0]
        self.assertEqual(figures, [])  # no static single-position exports, even for old show_fit
        paused = compute_vacuum(pkt, params, {})
        self.assertTrue(paused.meta["unavailable"])
        self.assertEqual(render_background(paused, params, {})[0], [])

    def test_alignment_reference_is_never_used_as_a_vacuum_template(self):
        with self.assertRaisesRegex(ValueError, "只用于"):
            prepare_template(reference(), {"template_align": True})


if __name__ == "__main__":
    unittest.main(verbosity=2)
