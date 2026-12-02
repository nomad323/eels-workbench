"""Approved toolbox toolbox-pearson adapter. Source/boundaries: docs/zlp_methods.md."""
from workbench.block_spec import BlockDefinition
from workbench.zlp_toolbox import compute_background, params_for, render_background


def compute(pkt, params, ctx):
    return compute_background(pkt, params, ctx, method="toolbox-pearson")


BLOCK_SPEC = BlockDefinition(
    block_id="zlp_toolbox_pearson",
    title="Toolbox Pearson",
    category="zlp",
    summary="B(E)=A·[1+(2^(1/m)−1)·(2(E−μ)/w)^2]^(−m)，w 为 FWHM。FWHM 参数式、√|E| 权重和过拟合惩罚；区别于现有 pooled Pearson。 先校能并明确主/替代拟合窗(meV)，逐位置独立扣除；残差不等于声子确认。",
    requires_all_axes=["E"],
    produces_desc="原维度有符号残差、NaN/支持域、替代窗敏感性与逐谱失败/触边诊断",
    params=params_for("toolbox-pearson"),
    compute_fn=compute,
    render_fn=render_background,
)
