"""Bounded Pi Agent Bridge: Temporary Block Smithing, Promotion to Official Library, and Graph Composition."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .block_spec import (
    BLOCK_CATEGORIES,
    BLOCK_REGISTRY,
    BlockDefinition,
    register_block,
    validate_and_load_custom_block,
)
from .packet import DataPacket


def detect_pi_environment() -> dict[str, Any]:
    pi_bin = shutil.which("pi")
    return {
        "pi_cli_found": pi_bin is not None,
        "pi_path": pi_bin,
        "mode": "local_pi_cli" if pi_bin else "sandbox_template_smith",
    }


def generate_scratch_block_template(prompt: str, packet_summary: dict[str, Any]) -> str:
    """Synthesize a clean, contract-compliant temporary block tailored to `prompt` and `packet_summary`.

    If local `pi` CLI is installed on the host machine, calls `pi -p` with strict Claim-Check context;
    otherwise generates a ready-to-run parameterized block from built-in domain templates.
    """
    pi_bin = shutil.which("pi")
    slug = f"tmp_{abs(hash(prompt)) % 10000:04d}"

    if pi_bin:
        sys_instruction = (
            "你是 STEM-EELS 工作台的受限造块工匠。严禁访问外部文件或运行探索命令。"
            "请仅输出一段纯 Python 代码（不要 Markdown 围栏解释），定义 `BLOCK_SPEC = BlockDefinition(...)`。\n"
            "为自定义图传简短稳定的 export_name；ZIP 名已带块名，图名不重复块名、样品号或位置，普通 EELS 图用 EELS。\n"
            f"当前节点 DataPacket Claim-Check 摘要: {json.dumps(packet_summary, ensure_ascii=False)}\n"
            f"用户需求: {prompt}\n"
        )
        try:
            proc = subprocess.run(
                [pi_bin, "-p", sys_instruction],
                capture_output=True,
                text=True,
                timeout=45,
            )
            if proc.returncode == 0 and "BLOCK_SPEC" in proc.stdout:
                code = proc.stdout.strip()
                m = re.search(r"```(?:python)?\s*(.*?)```", code, re.DOTALL)
                return m.group(1).strip() if m else code
        except Exception:
            pass

    # Built-in smart domain template synthesizer (works offline immediately & teaches exact Block Spec!)
    # The prompt is free text: emit it as Python literals so quotes, newlines or backslashes stay data.
    doc, summary, fig_title = repr("临时块：" + prompt), repr(prompt), repr(prompt[:28])
    p_low = prompt.lower()
    if any(k in p_low for k in ("比值", "白线", "l3", "l2", "ratio", "价态")):
        return f'''{doc}
import numpy as np
from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.plotting import make_image_figure, make_spectra_figure

def compute(pkt, params, ctx):
    e_vals = pkt.axis_values("E")
    span = float(e_vals[-1] - e_vals[0])
    w1_c = float(e_vals[0] + float(params["win1_pct"]) / 100.0 * span)
    w2_c = float(e_vals[0] + float(params["win2_pct"]) / 100.0 * span)
    hw = max(float(np.median(np.diff(e_vals))) * 2.0, float(params["half_width"]))
    m1 = (e_vals >= w1_c - hw) & (e_vals <= w1_c + hw)
    m2 = (e_vals >= w2_c - hw) & (e_vals <= w2_c + hw)
    i1 = np.nansum(pkt.data[..., m1], axis=-1)
    i2 = np.nansum(pkt.data[..., m2], axis=-1)
    ratio = np.divide(i1, np.maximum(np.abs(i2), 1e-6))
    meta = dict(pkt.meta, ratio_windows=[(w1_c - hw, w1_c + hw), (w2_c - hw, w2_c + hw)], ratio_val=ratio)
    return pkt.copy_with(meta=meta, provenance=pkt.provenance + ["{slug}_ratio"])

def render(pkt, params, ctx):
    e_vals = pkt.axis_values("E")
    wins = pkt.meta.get("ratio_windows", [])
    ratio = pkt.meta.get("ratio_val")
    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    mean_s = np.nanmean(pkt.data, axis=sp) if sp else pkt.data
    figs = [
        make_spectra_figure(
            e_vals, {{"代表谱": mean_s}},
            slot_id="{slug}_windows",
            title="双能量窗比值提取位置指示",
            export_name="EELS_选窗",
            e_label=pkt.axis_label("E"),
            shaded_windows=[(wins[0][0], wins[0][1], "#2563EB"), (wins[1][0], wins[1][1], "#DC2626")] if len(wins)==2 else None,
        )
    ]
    if isinstance(ratio, np.ndarray) and ratio.ndim >= 2:
        figs.append(make_image_figure(ratio if ratio.ndim==2 else ratio[0], slot_id="{slug}_map", title="双峰积分强度比值分布 (I₁/I₂)", export_name="比值图", cmap=str(params["cmap"])))
    med_r = float(np.nanmedian(ratio)) if ratio is not None else 0.0
    return figs, {{"中位强度比 I₁/I₂": round(med_r, 4)}}, "ok", ""

BLOCK_SPEC = BlockDefinition(
    block_id="{slug}",
    title="双峰比值 / 价态映射 (临时块)",
    category="spectral",
    summary={summary},
    requires_all_axes=["E"],
    produces_desc="计算两特征能量窗积分比值并保留原数据包",
    params=[
        ParamSpec("win1_pct", "窗口 1 中心 (%)", kind="slider", tier="heavy", default=55.0, min_val=5.0, max_val=95.0, step=1.0),
        ParamSpec("win2_pct", "窗口 2 中心 (%)", kind="slider", tier="heavy", default=68.0, min_val=5.0, max_val=95.0, step=1.0),
        ParamSpec("half_width", "积分半宽", kind="slider", tier="heavy", default=3.0, min_val=0.5, max_val=25.0, step=0.5),
        ParamSpec("cmap", "比值图色卡 (实时)", kind="select", tier="light", default="viridis", options=[{{"value":"viridis","label":"Viridis"}},{{"value":"RdBu_r","label":"RdBu_r"}}]),
    ],
    compute_fn=compute,
    render_fn=render,
)
'''

    # Default versatile custom block: Gaussian spectral smoothing / derivative / waterfall slice
    return f'''{doc}
import numpy as np
from scipy.ndimage import gaussian_filter1d
from workbench.block_spec import BlockDefinition, ParamSpec
from workbench.plotting import make_spectra_figure

def compute(pkt, params, ctx):
    sigma = float(params["sigma_ch"])
    deriv_order = int(params["deriv_order"])
    arr = np.where(np.isfinite(pkt.data), pkt.data, 0.0)
    smoothed = gaussian_filter1d(arr, sigma=max(sigma, 0.2), order=deriv_order, axis=-1)
    smoothed = np.where(np.isfinite(pkt.data), smoothed, np.nan)
    new_series = {{
        f"{{k}} (σ={{sigma:g}})": gaussian_filter1d(np.where(np.isfinite(v), v, 0.0), sigma=max(sigma, 0.2), order=deriv_order)
        for k, v in pkt.series.items()
    }}
    return pkt.copy_with(data=smoothed, series=new_series, provenance=pkt.provenance + ["{slug}_filter"])

def render(pkt, params, ctx):
    e_vals = pkt.axis_values("E")
    sp = tuple(i for i, a in enumerate(pkt.axes) if a != "E")
    curves = pkt.series if pkt.series else {{"滤波/导数处理谱": np.nanmean(pkt.data, axis=sp) if sp else pkt.data}}
    fig = make_spectra_figure(
        e_vals, curves,
        slot_id="{slug}_spec",
        title={fig_title},
        export_name="EELS",
        e_label=pkt.axis_label("E"),
        normalize=bool(params["normalize"]),
    )
    return [fig], {{"高斯核 σ (ch)": float(params["sigma_ch"]), "导数阶数": int(params["deriv_order"])}}, "ok", ""

BLOCK_SPEC = BlockDefinition(
    block_id="{slug}",
    title="定制谱滤波与导数精细结构 (临时块)",
    category="spectral",
    summary={summary},
    requires_all_axes=["E"],
    produces_desc="沿能量轴执行可控高斯平滑或一阶/二阶导数增强 ELNES 精细结构",
    params=[
        ParamSpec("sigma_ch", "高斯平滑宽度 σ (通道)", kind="slider", tier="heavy", default=2.0, min_val=0.5, max_val=15.0, step=0.5),
        ParamSpec("deriv_order", "微分阶数 (0=平滑, 1=一阶, 2=二阶)", kind="slider", tier="heavy", default=0, min_val=0, max_val=2, step=1),
        ParamSpec("normalize", "归一化显示 (实时)", kind="checkbox", tier="light", default=False),
    ],
    compute_fn=compute,
    render_fn=render,
)
'''


def promote_block_to_official(
    workspace_dir: Path,
    code_str: str,
    sample_packet: DataPacket,
    new_title: str,
    category: str,
) -> dict[str, Any]:
    """Verify, strip '(临时块)' tag, persist into `scratch_blocks/`, register officially, and update Pi SKILL.md!"""
    if category not in BLOCK_CATEGORIES:
        category = "spectral"

    defn, _, hardcoded = validate_and_load_custom_block(code_str, sample_packet, is_temporary=False)
    clean_id = re.sub(r"^tmp_", "custom_", defn.block_id)
    # Assign the promoted identity after the definition. Rewriting the source text renamed the
    # first `title="..."` it found (often a figure) and broke on quotes or backslashes in the title.
    overrides = [f"BLOCK_SPEC.block_id = {clean_id!r}", f"BLOCK_SPEC.category = {category!r}"]
    if new_title.strip():
        overrides.append(f"BLOCK_SPEC.title = {new_title.strip()!r}")
    promoted_code = code_str.rstrip() + "\n\n# Set when the block was promoted to the official library.\n" + "\n".join(overrides) + "\n"

    scratch_dir = workspace_dir / "workbench" / "scratch_blocks"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    target_py = scratch_dir / f"{clean_id}.py"
    target_py.write_text(promoted_code, encoding="utf-8")

    final_defn, _, _ = validate_and_load_custom_block(
        promoted_code, sample_packet, is_temporary=False, source_path=target_py
    )
    register_block(final_defn)

    # Synchronize into .pi/skills/eels-block-smith/SKILL.md so Pi Agent knows this block now exists!
    skill_md = workspace_dir / ".pi" / "skills" / "eels-block-smith" / "SKILL.md"
    if skill_md.is_file():
        existing = skill_md.read_text(encoding="utf-8")
        entry_line = f"- `{final_defn.block_id}` ({final_defn.title}, 分类 `{category}`): {final_defn.summary}\n"
        if final_defn.block_id not in existing:
            skill_md.write_text(existing + entry_line, encoding="utf-8")

    return {
        "promoted_block_id": final_defn.block_id,
        "title": final_defn.title,
        "saved_path": str(target_py),
        "hardcoded_warnings": hardcoded,
    }


def load_persisted_custom_blocks(workspace_dir: Path) -> None:
    """Reload previously promoted blocks from `workbench/scratch_blocks/*.py` at server startup."""
    scratch_dir = workspace_dir / "workbench" / "scratch_blocks"
    if not scratch_dir.is_dir():
        return
    for py_file in sorted(scratch_dir.glob("custom_*.py")):
        try:
            spec_ns: dict[str, Any] = {}
            exec(compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec"), spec_ns)
            if isinstance(spec_ns.get("BLOCK_SPEC"), BlockDefinition):
                defn = spec_ns["BLOCK_SPEC"]
                defn.is_temporary = False
                defn.source_file = str(py_file)
                register_block(defn)
        except Exception:
            continue


def compose_workflow_for_goal(goal: str, active_modality: str = "EELS") -> dict[str, Any]:
    """Agent as Workflow Composer: generate a valid branching WorkflowGraph JSON using ONLY registered blocks!"""
    g = goal.lower()
    nodes = [
        {
            "node_id": "n_root",
            "block_id": "ingest_synchronized",
            "parent_id": None,
            "params": {"rows": "all", "override_dispersion": 0.0, "haadf_cmap": "magma", "percentile": 99.5},
            "checked_figures": {"raw_haadf": 1},
        }
    ]

    # Explicit toolbox requests create a safe draft: no borrowed fit windows or implicit calibration.
    compact = "".join(g.split())
    toolbox_aliases = [
        (("toolbox-pearson", "toolboxpearson"), "zlp_toolbox_pearson"),
        (("exppoly2",), "zlp_exppoly2"), (("exppoly3",), "zlp_exppoly3"),
        (("exppoly4",), "zlp_exppoly4"), (("zlppower", "零峰幂律"), "zlp_power"),
        (("exp2", "双指数"), "zlp_exp2"),
    ]
    for aliases, block_id in toolbox_aliases:
        if any(alias in compact for alias in aliases):
            nodes.append({"node_id": "n_toolbox_zlp", "parent_id": "n_root", "block_id": block_id,
                          "params": {}, "checked_figures": {"linked_residual": 2}})
            return {"schema": "eels-scratch-workflow-v1", "name": f"Agent 编排: {goal[:18]}",
                    "description": goal + "；需核对校能与默认零点左右30通道窗，必要时手动或自动调整", "nodes": nodes}

    last_spatial = "n_root"
    if active_modality != "EELS Image" or "对齐" in g or "align" in g:
        nodes.append(
            {
                "node_id": "n_align",
                "block_id": "haadf_row_align",
                "parent_id": "n_root",
                "params": {"align_dim": "dim1_fast", "max_shift": 10, "ref_mode": "median_profile", "damping": 0.85, "inspect_row": 12, "cmap": "magma"},
                "checked_figures": {"aligned_haadf_clean": 1, "haadf_shift_trace": 1},
            }
        )
        last_spatial = "n_align"

    if "声子" in g or "pearson" in g or active_modality == "EELS Image":
        nodes.extend(
            [
                {
                    "node_id": "n_zlp",
                    "block_id": "zlp_energy_align",
                    "parent_id": last_spatial,
                    "params": {"search_lo_pct": 2.0, "search_hi_pct": 35.0, "rezero_axis": True, "zoom_halfwidth": 15.0},
                    "checked_figures": {"zlp_aligned_spectra": 1},
                },
                {
                    "node_id": "n_pearson",
                    "block_id": "pearson_background",
                    "parent_id": "n_zlp",
                    "params": {"asymmetric": True, "neg_penalty": 4.0, "left_win_lo_pct": 6.0, "left_win_hi_pct": 20.0, "right_win_lo_pct": 72.0, "right_win_hi_pct": 94.0, "weight_mode": "e2", "norm_mode": "asinh"},
                    "checked_figures": {"linked_fit": 2, "linked_residual": 2, "pearson_residual_2d_map": 2},
                },
            ]
        )
        return {"schema": "eels-scratch-workflow-v1", "name": f"Agent 编排: {goal[:18]}", "description": goal, "nodes": nodes}

    # Standard core-loss / interface workflow with AI intuition advisor + branching!
    nodes.extend(
        [
            {
                "node_id": "n_adv",
                "block_id": "ai_window_advisor",
                "parent_id": last_spatial,
                "params": {"engine_mode": "hybrid_fast", "expected_edge_eV": 0.0, "manual_nudge_eV": 0.0, "confidence_gate": 0.82},
                "checked_figures": {"advisor_window_proposal": 1},
            },
            {
                "node_id": "n_pl",
                "block_id": "powerlaw_background",
                "parent_id": "n_adv",
                "params": {"use_advisor_hint": True, "win_lo_pct": 32.0, "win_hi_pct": 46.0, "signal_win_pct": 18.0, "map_cmap": "inferno"},
                "checked_figures": {"linked_fit": 2, "linked_residual": 1},
            },
            {
                "node_id": "n_part",
                "block_id": "auto_partition",
                "parent_id": last_spatial,
                "params": {"method": "haadf_quantile", "n_regions": 3, "normalize": False, "stack_offset": 0.0},
                "checked_figures": {"partition_haadf_overlay": 1, "partition_region_spectra": 2},
            },
            {
                "node_id": "n_global",
                "block_id": "eels_spatial_integrate",
                "parent_id": "n_pl",
                "params": {"axes_mode": "all_spatial", "agg_mode": "mean_valid", "subrange_lo_pct": 0.0, "subrange_hi_pct": 100.0, "view_e_lo_pct": 0.0, "view_e_hi_pct": 100.0, "weight_mode": "none", "log_y": False},
                "checked_figures": {"integrated_eels_1d": 2},
            },
        ]
    )
    return {"schema": "eels-scratch-workflow-v1", "name": f"Agent 编排: {goal[:18]}", "description": goal, "nodes": nodes}
