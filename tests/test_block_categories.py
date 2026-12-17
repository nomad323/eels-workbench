"""Category-only changes must not rewrite scientific operators or legacy recipes."""
from inspect import unwrap
import tempfile
import unittest

from workbench.block_spec import BLOCK_CATEGORIES, BLOCK_REGISTRY
from workbench.blocks import load_builtin_blocks
from workbench.blocks.spectral_blocks import _compute_pearson_bg, _compute_kk_deconv
from workbench.blocks.integrate_blocks import _compute_spatial_integrate
from workbench.engine import WorkbenchEngine


class BlockCategoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def test_existing_operators_move_categories_without_renaming_or_replacing_compute(self):
        self.assertEqual(BLOCK_CATEGORIES["zlp"]["label"], "背底扣除")
        self.assertEqual(BLOCK_CATEGORIES["physics"]["label"], "物理量计算")
        for bid, category in [("pearson_background", "zlp"), ("fourier_kk_transform", "physics"),
                              ("powerlaw_background", "spectral"), ("zlp_energy_align", "geometry")]:
            with self.subTest(block=bid):
                self.assertEqual(BLOCK_REGISTRY[bid].to_catalog_item()["category"], category)
        # The q scope is an adapter around the original Pearson operator.
        self.assertIs(unwrap(BLOCK_REGISTRY["pearson_background"].compute_fn), _compute_pearson_bg)
        self.assertIs(BLOCK_REGISTRY["fourier_kk_transform"].compute_fn, _compute_kk_deconv)

    def test_integration_name_restored_in_presentation_only(self):
        block = BLOCK_REGISTRY["eels_spatial_integrate"]
        self.assertEqual(block.title, "积分")
        self.assertEqual(block.to_catalog_item()["title"], "积分")
        self.assertIs(block.compute_fn, _compute_spatial_integrate)
        self.assertEqual(next(p.label for p in block.params if p.name == "axes"), "积分轴")
        self.assertEqual(block.category, "integrate")
        self.assertEqual(block.default_params()["agg_mode"], "mean_valid")

    def test_display_groups_merge_without_changing_internal_operator_categories(self):
        for bid in ("haadf_row_align", "zlp_energy_align", "eels_spatial_integrate", "energy_window_map", "auto_partition", "cross_branch_compare"):
            item = BLOCK_REGISTRY[bid].to_catalog_item()
            self.assertEqual(item["category_group"], "image")
            self.assertEqual(item["category_label"], "图像处理")
        for bid, section in (("pearson_background", "零峰"), ("zlp_vacuum", "零峰"), ("powerlaw_background", "远端")):
            item = BLOCK_REGISTRY[bid].to_catalog_item()
            self.assertEqual(item["category_group"], "background")
            self.assertEqual(item["category_section"], section)
            self.assertEqual(item["category_label"], "背底扣除")

    def test_all_zlp_introductions_start_with_the_implemented_function(self):
        zlp = [block for block in BLOCK_REGISTRY.values() if block.category == "zlp"]
        from workbench.zlp_models import LEGACY
        self.assertEqual({b.block_id for b in zlp}, set(LEGACY) | {'zlp_fit'})
        self.assertEqual(len(LEGACY), 8)
        for block in zlp:
            with self.subTest(block=block.block_id):
                self.assertTrue(block.summary.startswith("B(E)="))
                self.assertEqual(block.summary, block.to_catalog_item()["summary"])
        self.assertIn("wL=wR", BLOCK_REGISTRY["pearson_background"].summary)
        self.assertIn("100 meV", BLOCK_REGISTRY["zlp_power"].summary)
        self.assertEqual(BLOCK_CATEGORIES["spectral"]["label"], "背底扣除")
        self.assertNotIn("降噪与谱学", [cat["label"] for cat in BLOCK_CATEGORIES.values()])

    def test_legacy_recipe_ids_params_and_figure_selections_survive_category_change(self):
        with tempfile.TemporaryDirectory() as root:
            engine = WorkbenchEngine(root)
            # No dataset: validate graph/config roundtrip without claiming numerical validation.
            engine.load_recipe_dict({"nodes": [
                {"node_id": "root", "parent_id": None, "block_id": "ingest_synchronized"},
                {"node_id": "pearson", "parent_id": "root", "block_id": "pearson_background",
                 "params": {"asymmetric": False, "left_win_lo_pct": 8},
                 "checked_figures": {"pearson_signed_residual_1d": 3}},
                {"node_id": "kk", "parent_id": "pearson", "block_id": "fourier_kk_transform",
                 "params": {"transform_mode": "finite_cell_kk", "damping_ratio": .02},
                 "checked_figures": {"kk_or_ssd_spectrum": 4}},
            ]})
            recipe = engine.export_recipe_dict()
            engine.load_recipe_dict(recipe)
            self.assertEqual(engine.export_recipe_dict(), recipe)
            self.assertEqual(engine.nodes["pearson"].checked_figures, {"pearson_signed_residual_1d": 3})
            self.assertEqual(engine.nodes["kk"].params["transform_mode"], "finite_cell_kk")
            state = {n["node_id"]: n for n in engine.serialize_state()["nodes"]}
            self.assertEqual(state["pearson"]["category_label"], "背底扣除")
            self.assertEqual(state["kk"]["category_label"], "物理量计算")
            self.assertFalse(list(engine.recipes_dir.iterdir()))


if __name__ == "__main__":
    unittest.main()
