"""Approved toolbox exppoly2 adapter. Source/boundaries: docs/zlp_methods.md."""
from workbench.block_spec import BlockDefinition
from workbench.zlp_toolbox import compute_background, params_for, render_background


def compute(pkt, params, ctx):
    return compute_background(pkt, params, ctx, method="exppoly2")


BLOCK_SPEC = BlockDefinition(
    block_id="zlp_exppoly2",
    title="C·e^(ax+bx²)",
    category="zlp",
    summary="B(E)=exp(a₀+a₁x+a₂x²)，x=E/s，s 为能量数值尺度（默认 100 meV）。二阶指数多项式；仅正侧带值参与对数拟合，不制造小正数。 先校能并明确主/替代拟合窗(meV)，逐位置独立扣除；残差不等于声子确认。",
    requires_all_axes=["E"],
    produces_desc="原维度有符号残差、NaN/支持域、替代窗敏感性与逐谱失败/触边诊断",
    params=params_for("exppoly2"),
    compute_fn=compute,
    render_fn=render_background,
)
