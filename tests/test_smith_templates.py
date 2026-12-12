"""Offline block templates and promotion must survive arbitrary prompt and title text.

Synthetic packet and temporary workspace only; the local `pi` CLI is never called.
"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scipy.ndimage import gaussian_filter1d

import numpy as np

from workbench.block_spec import BLOCK_REGISTRY, validate_and_load_custom_block
from workbench.blocks import load_builtin_blocks
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket
from workbench.pi_bridge import (authorized_source, generate_scratch_block_template, install_temporary,
                                 load_persisted_custom_blocks, promote_block_to_official)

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

    def test_templates_load_for_prompts_with_quotes_newlines_and_backslashes(self):
        for keyword in ("", "比值 "):
            for prompt in PROMPTS:
                with self.subTest(template=keyword or "default", prompt=prompt):
                    code = generate_scratch_block_template(keyword + prompt, {})
                    definition, result, _ = validate_and_load_custom_block(code, self.packet)
                    self.assertEqual(definition.summary, keyword + prompt)
                    self.assertTrue(result.figures)

    def test_templates_use_named_energy_signed_denominator_and_strict_missing_support(self):
        # E first, with negative signal, an exactly zero denominator, and one missing channel.
        values = np.ones((41, 3, 2))
        values[:21] *= 2
        values[21:] *= -4
        values[29:32, 1, 0] = 0
        values[10, 2, 0] = np.nan
        pkt = self.packet.copy_with(axes=['E', 'y', 'x'], data=values, coords={},
                                    background=values.copy(), series={'s': values[:, 2, 0].copy()})
        original = values.copy()
        ratio, _, _ = validate_and_load_custom_block(generate_scratch_block_template("比值"), pkt)
        out = ratio.compute_fn(pkt, {**ratio.default_params(), 'half_width': 1, 'win1_pct': 25, 'win2_pct': 75}, {})
        np.testing.assert_equal(out.meta['ratio_val'], [[-.5, -.5], [np.nan, -.5], [np.nan, -.5]])
        smooth, result, _ = validate_and_load_custom_block(generate_scratch_block_template("平滑"), pkt)
        expected = gaussian_filter1d(original, smooth.default_params()['sigma_ch'], axis=0)
        np.testing.assert_equal(result.packet.data, expected)
        np.testing.assert_equal(result.packet.background, expected)
        np.testing.assert_equal(next(iter(result.packet.series.values())), expected[:, 2, 0])
        np.testing.assert_equal(pkt.data, original)

    def test_only_canonical_or_locally_reviewed_source_is_authorized(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = generate_scratch_block_template("平滑")
            edited = code + "# reviewed locally\n"
            self.assertEqual(authorized_source(root, code, "平滑"), code)
            with self.assertRaisesRegex(ValueError, "本机人工复核"):
                authorized_source(root, edited, "平滑")
            folder = root / ".pi/reviewed_blocks"
            folder.mkdir(parents=True)
            (folder / "tmp_example.py").write_text(edited, encoding="utf8")
            self.assertEqual(authorized_source(root, edited), edited)

    def test_dry_run_matches_regular_float64_input_and_shared_compute_render_context(self):
        code = generate_scratch_block_template("平滑") + """
original_compute = BLOCK_SPEC.compute_fn
original_render = BLOCK_SPEC.render_fn
def checked_compute(pkt, params, ctx):
    assert pkt.data.dtype == pkt.haadf.dtype == np.float64
    ctx['computed'] = True
    return original_compute(pkt, params, ctx)
def checked_render(pkt, params, ctx):
    assert ctx['computed']
    return original_render(pkt, params, ctx)
BLOCK_SPEC.compute_fn = checked_compute
BLOCK_SPEC.render_fn = checked_render
"""
        pkt = self.packet.copy_with(data=self.packet.data.astype('f4'), haadf=np.ones((3, 4), dtype='u2'))
        _, result, _ = validate_and_load_custom_block(code, pkt)
        self.assertEqual(result.packet.data.dtype, np.float64)
        self.assertEqual((pkt.data.dtype, pkt.haadf.dtype), (np.float32, np.uint16))

    def test_temporary_collision_does_not_replace_a_running_operator(self):
        code = generate_scratch_block_template("测试标识")
        first = validate_and_load_custom_block(code, self.packet)[0]
        with patch.dict(BLOCK_REGISTRY):
            install_temporary(first, code)
            copy = validate_and_load_custom_block(code, self.packet)[0]
            self.assertIs(install_temporary(copy, code), first)
            with self.assertRaisesRegex(ValueError, "同 ID"):
                install_temporary(copy, code + "# changed")
            self.assertIs(BLOCK_REGISTRY[first.block_id], first)

    def test_promotion_is_create_only_and_does_not_write_free_text_as_skill_instructions(self):
        code = generate_scratch_block_template("平滑")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(BLOCK_REGISTRY):
            root = Path(tmp)
            skill = root / ".pi/skills/eels-block-smith/SKILL.md"
            skill.parent.mkdir(parents=True)
            skill.write_text("# Library\n", encoding="utf8")
            promoted = promote_block_to_official(root, code, self.packet, "title\n# not a heading", "physics")
            target = Path(promoted["saved_path"])
            original = target.read_bytes()
            self.assertNotIn("not a heading", skill.read_text(encoding="utf8"))
            self.assertIn(promoted["promoted_block_id"], skill.read_text(encoding="utf8"))
            del BLOCK_REGISTRY[promoted["promoted_block_id"]]
            with self.assertRaisesRegex(ValueError, "不会覆盖"):
                promote_block_to_official(root, code, self.packet, "other", "physics")
            self.assertEqual(target.read_bytes(), original)
            load_persisted_custom_blocks(root)
            self.assertEqual(BLOCK_REGISTRY[promoted["promoted_block_id"]].title, "title\n# not a heading")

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
