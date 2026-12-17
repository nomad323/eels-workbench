"""Compose declarative recipe drafts; never evaluate scientific data here."""
from typing import Any

from .zlp_models import UNIFIED


def _positive_wing(goal, with_q):
    """Draft only: neither external zero calibration nor anchors can be inferred from text."""
    nodes = [{"node_id": "src", "block_id": "ingest_synchronized", "parent_id": None,
              "params": {"rows": "all"}}]
    if with_q:
        nodes.append({"node_id": "band", "parent_id": "src", "block_id": "q_core_band",
                      "params": {"verified_zero": False, "keep_q": True}})
    nodes.append({"node_id": "wing", "parent_id": nodes[-1]["node_id"], "block_id": UNIFIED,
                  "params": {"fit_model": "power", "power_mode": "mixture", "refine": False,
                             "window_mode": "manual", "primary_windows": "", "wing_review": with_q},
                  "checked_figures": {"linked_residual": 1, **({"wing_orders": 2} if with_q else {})}})
    return {"schema": "eels-scratch-workflow-v1", "name": "振动 EELS · 正能翼（推荐）",
            "description": goal + "；仅适合已校零未扣背底的实测计数，需核对覆盖并指定两段正能锚窗。",
            "nodes": nodes}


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

    # Keep explicit model/geometry requests ahead of the general recommendation.
    compact = "".join(g.split())
    wing = any(k in compact for k in ("正能翼", "正能损", "正能侧", "振动eels", "声子", "phonon", "positivewing", "vibrationaleels"))
    mixture = any(k in compact for k in ("非负幂律组合", "逆幂组合", "power-mixture", "powermixture"))
    other = any(k in compact for k in ("单幂", "单一幂", "singlepower", "pearson", "真空", "vacuum",
                                         "exp2", "exppoly", "双指数", "增益", "gain", "温度", "详细平衡",
                                         "core-loss", "coreloss", "远端幂律", "对齐", "align"))
    if (wing or mixture) and not other and active_modality != "HAADF":
        with_q = active_modality == "EELS Image" or "q–e" in compact or "q-e" in compact
        return _positive_wing(goal, with_q)
    model_aliases = [
        (("toolbox-pearson", "toolboxpearson"), "toolbox-pearson"),
        (("exppoly2",), "exppoly2"), (("exppoly3",), "exppoly3"),
        (("exppoly4",), "exppoly4"), (("zlppower", "零峰幂律", "单幂", "单一幂", "singlepower"), "power"),
        (("exp2", "双指数"), "exp2"), (("真空零峰", "vacuumzlp"), "vacuum"),
    ]
    for aliases, model in model_aliases:
        if any(alias in compact for alias in aliases):
            nodes.append({"node_id": "n_toolbox_zlp", "parent_id": "n_root", "block_id": UNIFIED,
                          "params": {"fit_model": model}, "checked_figures": {"linked_residual": 2}})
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
                    "params": {"search_lo_pct": 2.0, "search_hi_pct": 35.0, "zoom_halfwidth": 15.0},
                    "checked_figures": {"zlp_aligned_spectra": 1},
                },
                {
                    "node_id": "n_pearson",
                    "block_id": UNIFIED,
                    "parent_id": "n_zlp",
                    "params": {"fit_model": "pearson", "asymmetric": True, "neg_penalty": 4.0, "weight_mode": "e2", "norm_mode": "asinh"},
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
