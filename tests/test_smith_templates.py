"""Offline block templates and promotion must survive arbitrary prompt and title text.

Synthetic packet and temporary workspace only; the local `pi` CLI is never called.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY, validate_and_load_custom_block
from workbench.blocks import load_builtin_blocks
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket
from workbench.pi_bridge import generate_scratch_block_template, promote_block_to_official

PROMPTS = ['提取 "Fe L3" 白线', "第一行\n第二行", "结尾是反斜杠\\", 'x"""三引号', "{花括号} 与 'q'", "\\N{BULLET} 100%"]


class SmithTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_builtin_blocks()

    def setUp(self):
        energy = np.arange(64.)
        data = np.random.default_rng(0).random((3, 4, 64)) + 5 + np.exp(-.5 * ((energy - 35) / 3) ** 2)
        self.packet = DataPacket(sample_id="synthetic", axes=["y", "x", "E"], data=data, coords={
            "y": AxisCoord(1., 0., "nm"), "x": AxisCoord(1., 0., "nm"), "E": AxisCoord(1., 700., "eV")})
        no_cli = patch("workbench.pi_bridge.shutil.which", return_value=None)
        no_cli.start()
        self.addCleanup(no_cli.stop)

    def test_templates_load_for_prompts_with_quotes_newlines_and_backslashes(self):
        for keyword in ("", "比值 "):
            for prompt in PROMPTS:
                with self.subTest(template=keyword or "default", prompt=prompt):
                    code = generate_scratch_block_template(keyword + prompt, {})
                    definition, result, _ = validate_and_load_custom_block(code, self.packet)
                    self.assertEqual(definition.summary, keyword + prompt)
                    self.assertTrue(result.figures)

    def test_promotion_renames_the_block_not_a_figure_and_accepts_any_title(self):
        with tempfile.TemporaryDirectory() as workspace:
            for index, (prompt, title) in enumerate([("比值 白线", 'Fe "L3/L2" 比值\\映射'), ("平滑", "平滑 \\1 块")]):
                with self.subTest(prompt=prompt):
                    code = generate_scratch_block_template(prompt, {})
                    temporary, preview, _ = validate_and_load_custom_block(code, self.packet)
                    info = promote_block_to_official(Path(workspace), code, self.packet, title, "physics")
                    block_id = info["promoted_block_id"]
                    self.addCleanup(BLOCK_REGISTRY.pop, block_id, None)
                    promoted = BLOCK_REGISTRY[block_id]
                    self.assertEqual(block_id, temporary.block_id.replace("tmp_", "custom_", 1))
                    self.assertEqual((promoted.title, promoted.category, promoted.is_temporary), (title, "physics", False))
                    self.assertEqual(Path(info["saved_path"]).name, f"{block_id}.py")
                    # Figures keep their own titles, and the saved file reloads to the same block.
                    packet = promoted.compute_fn(self.packet, promoted.default_params(), {})
                    figures = promoted.render_fn(packet, promoted.default_params(), {})[0]
                    self.assertEqual([f.title for f in figures], [f.title for f in preview.figures])
                    reloaded, _, _ = validate_and_load_custom_block(Path(info["saved_path"]).read_text(encoding="utf-8"),
                                                                    self.packet, is_temporary=False)
                    self.assertEqual((reloaded.block_id, reloaded.title, reloaded.category), (block_id, title, "physics"))


if __name__ == "__main__":
    unittest.main()
