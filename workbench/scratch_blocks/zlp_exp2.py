"""Approved toolbox exp2 adapter. Source/boundaries: docs/zlp_methods.md."""
from workbench.block_spec import BlockDefinition
from workbench.zlp_toolbox import compute_background, params_for, render_background


def compute(pkt, params, ctx):
    return compute_background(pkt, params, ctx, method="exp2")


BLOCK_SPEC = BlockDefinition(
    block_id="zlp_exp2",
    title="双指数 Exp2",
    category="zlp",
    summary="B(E)=A₁·exp(k₁E/s)+A₂·exp(k₂E/s)，A₁,A₂≥0，s 为能量数值尺度（默认 100 meV）。两个非负振幅指数分量的有界拟合；不声称 MATLAB 求解器等价。 先校能并明确主/替代拟合窗(meV)，逐位置独立扣除；残差不等于声子确认。",
    requires_all_axes=["E"],
    produces_desc="原维度有符号残差、NaN/支持域、替代窗敏感性与逐谱失败/触边诊断",
    params=params_for("exp2"),
    compute_fn=compute,
    render_fn=render_background,
)
