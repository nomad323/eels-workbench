"""Synthetic Crop/Pooling contracts; no experimental files or saved recipes."""
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition, register_block
from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket
from workbench.scratch_blocks.spatial_crop import BLOCK_SPEC as CROP
from workbench.scratch_blocks.spatial_pooling import BLOCK_SPEC as POOL


class SpatialBlockTests(unittest.TestCase):
    def setUp(self):
        load_builtin_blocks()
        self.data = np.arange(4 * 6 * 8, dtype=float).reshape(4, 6, 8)
        self.pkt = DataPacket(sample_id="synthetic", axes=["y", "x", "E"], data=self.data.copy(),
            haadf=np.arange(24.).reshape(4, 6), masks={"area": np.ones((4, 6), bool)},
            background=self.data * .1,
            coords={"y": AxisCoord(2, -1, "nm"), "x": AxisCoord(-3, 4, "nm"), "E": AxisCoord(.1, -.4, "eV")})

    def compute(self, block, packet=None, **params):
        return block.compute_fn(packet or self.pkt, {**block.default_params(), **params}, {})

    def test_crop_synchronizes_arrays_and_negative_scale_coordinates_without_mutation(self):
        out = self.compute(CROP, y_start=1, y_stop=3, x_start=2, x_stop=5)
        np.testing.assert_array_equal(out.data, self.data[1:3, 2:5])
        np.testing.assert_array_equal(out.background, self.pkt.background[1:3, 2:5])
        np.testing.assert_array_equal(out.haadf, self.pkt.haadf[1:3, 2:5])
        self.assertEqual(out.masks["area"].shape, (2, 3))
        self.assertEqual(out.coords["x"].offset, -2)
        self.assertEqual(out.coords["y"].offset, 1)
        self.assertEqual(out.coords["E"], self.pkt.coords["E"])
        self.assertEqual(self.pkt.coords["x"].offset, 4)
        np.testing.assert_array_equal(self.pkt.data, self.data)
        self.assertFalse(np.shares_memory(out.data, self.pkt.data))
        self.assertTrue(CROP.render_fn(out, CROP.default_params(), {})[0])

    def test_pool_sum_and_mean_transform_background_haadf_and_pixel_centers(self):
        for mode in ("sum", "mean"):
            with self.subTest(mode=mode):
                out = self.compute(POOL, x_factor=3, y_factor=2, pool_mode=mode)
                expected = self.data.reshape(2, 2, 2, 3, 8).sum(axis=(1, 3))
                if mode == "mean": expected /= 6
                np.testing.assert_allclose(out.data, expected)
                np.testing.assert_allclose(out.background, expected * .1)
                expected_h = self.pkt.haadf.reshape(2, 2, 2, 3).sum(axis=(1, 3))
                if mode == "mean": expected_h /= 6
                np.testing.assert_allclose(out.haadf, expected_h)
                self.assertEqual(out.coords["y"], AxisCoord(4, 0, "nm"))
                self.assertEqual(out.coords["x"], AxisCoord(-9, 1, "nm"))
                self.assertEqual(out.data.shape, (2, 2, 8))
                self.assertTrue(out.masks["area"].all())
                self.assertTrue(POOL.render_fn(out, POOL.default_params(), {})[0])
        np.testing.assert_array_equal(self.pkt.data, self.data)

    def test_pool_nan_support_masks_and_partial_edges_are_explicit(self):
        self.pkt.data[0, 0, 0] = np.nan
        self.pkt.masks["area"][0, 0] = False
        out = self.compute(POOL, x_factor=4, y_factor=2, pool_mode="mean")
        self.assertEqual(out.data.shape, (2, 1, 8))
        self.assertTrue(np.isnan(out.data[0, 0, 0]))
        self.assertTrue(np.isfinite(out.data[0, 0, 1:]).all())
        self.assertFalse(out.masks["area"][0, 0])
        self.assertTrue(any("末端 2" in warning for warning in out.warnings))
        self.assertTrue(any("NaN" in warning for warning in out.warnings))
        with self.assertRaisesRegex(ValueError, "整除"):
            self.compute(POOL, x_factor=4, edge_policy="error")
        self.pkt.data[:2, :4, 0] = np.nan
        self.assertTrue(np.isnan(self.compute(POOL, x_factor=4, y_factor=2).data[0, 0, 0]))

    def test_arbitrary_axis_order_and_frame_q_axes_are_never_pooled(self):
        data = np.arange(2 * 8 * 4 * 6 * 3.).reshape(2, 8, 4, 6, 3)
        pkt = self.pkt.copy_with(data=data, axes=["t", "E", "y", "x", "q"], background=data * .1,
            haadf=np.ones((2, 4, 6)), masks={"area": np.ones((2, 4, 6, 3), bool)})
        out = self.compute(POOL, pkt, y_factor=2, x_factor=3)
        self.assertEqual(out.axes, pkt.axes)
        self.assertEqual(out.data.shape, (2, 8, 2, 2, 3))
        np.testing.assert_allclose(out.data, data.reshape(2, 8, 2, 2, 2, 3, 3).sum(axis=(3, 5)))
        self.assertEqual(out.haadf.shape, (2, 2, 2))
        self.assertEqual(out.masks["area"].shape, (2, 2, 2, 3))
        cropped = self.compute(CROP, pkt, y_start=1, y_stop=3)
        self.assertEqual(cropped.data.shape, (2, 8, 2, 6, 3))
        self.assertEqual(cropped.haadf.shape, (2, 2, 6))

    def test_z_scan_is_spatial_but_q_and_energy_only_packets_are_incompatible(self):
        pkt = self.pkt.copy_with(axes=["z", "q", "E"], coords={"z": AxisCoord(2, 4, "nm")})
        self.assertEqual(self.compute(CROP, pkt, z_start=1).data.shape, (3, 6, 8))
        self.assertEqual(self.compute(POOL, pkt, z_factor=2).data.shape, (2, 6, 8))
        no_space = DataPacket(sample_id="qE", axes=["q", "E"], data=np.zeros((6, 8)))
        for block in (CROP, POOL):
            self.assertFalse(block.check_compatibility(no_space)[0])
            self.assertEqual(block.to_catalog_item(self.pkt)["category_group"], "image")

    def test_bad_parameters_and_unmapped_companions_reject_without_altering_input(self):
        for block, patch in ((CROP, {"x_start": 2.5}), (CROP, {"x_stop": 7}),
                             (CROP, {"x_start": 4, "x_stop": 3}), (POOL, {"x_factor": 0}),
                             (POOL, {"x_factor": True}), (POOL, {"x_factor": 7}),
                             (POOL, {"pool_mode": "max"})):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.compute(block, **patch)
        for block in (CROP, POOL):
            for key, value in (("haadf", np.ones((7, 7))), ("background", np.ones((7, 7))),
                               ("masks", {"wrong": np.ones((7, 7), bool)})):
                with self.subTest(block=block.block_id, key=key), self.assertRaisesRegex(ValueError, "网格"):
                    self.compute(block, self.pkt.copy_with(**{key: value}))

    def test_engine_schema_recipe_replay_and_downstream_recompute(self):
        def render(pkt, params, ctx):
            return [], {}, "ok", ""
        source_id = "test_spatial_source"
        register_block(BlockDefinition(source_id, "Test", "ingest", "Synthetic", [], is_root=True,
            compute_fn=lambda pkt, params, ctx: self.pkt.copy_with(), render_fn=render))
        self.addCleanup(lambda: BLOCK_REGISTRY.pop(source_id, None))
        with tempfile.TemporaryDirectory() as folder:
            engine = WorkbenchEngine(folder)
            engine.active_dataset = SimpleNamespace(group_key="synthetic", modality="EELS", to_summary=lambda: {"group_key": "synthetic"})
            root = engine._create_node(source_id, None)
            engine.execute_dirty()
            with self.assertRaisesRegex(ValueError, "已停用"):
                engine.add_child_block(root.node_id, "spatial_crop")
            recipe = engine.export_recipe_dict()
            recipe["nodes"].append({"node_id": "old_crop", "parent_id": root.node_id,
                                    "block_id": "spatial_crop", "params": {"x_start": 1, "x_stop": 5}})
            engine.load_recipe_dict(recipe)
            crop = engine.nodes["old_crop"]
            pool = engine.add_child_block(crop.node_id, "spatial_pooling", {"x_factor": 2})
            state = {n["node_id"]: n for n in engine.serialize_state()["nodes"]}
            schema = {p["name"]: p for p in state[crop.node_id]["params_schema"]}
            self.assertEqual(schema["x_stop"]["max_val"], 6)  # input, not cropped output
            self.assertEqual(schema["z_start"]["kind"], "hidden")
            expected = engine.cached_packets[pool.node_id].data.copy()
            recipe = engine.export_recipe_dict()
            engine.load_recipe_dict(recipe)
            np.testing.assert_array_equal(engine.cached_packets[pool.node_id].data, expected)
            engine.update_node_params(crop.node_id, {"x_stop": 3})
            self.assertEqual(engine.cached_packets[pool.node_id].data.shape, (4, 1, 8))
            self.assertFalse(list(engine.recipes_dir.iterdir()))


if __name__ == "__main__":
    unittest.main()
