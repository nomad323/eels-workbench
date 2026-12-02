"""Measured vacuum source and optional true-Voigt broadening; no operator I/O."""
from workbench.block_spec import BlockDefinition
from workbench.vacuum_zlp import compute_vacuum, params_for_vacuum, render_background

BLOCK_SPEC = BlockDefinition(
    block_id="zlp_vacuum", title="真空零峰", category="zlp",
    summary="B(E)=A·R(E−δ)+b₀，或 A·[R*Voigt(σ,γ)](E−δ)+b₀；R 为实测真空模板，b₀ 为固定额外常数底（默认0，不拟合自由常数）。有界 Poisson-WLS；Voigt FFT padding/未知尾部警告保留，不宣称 PSF 或声子已验证。",
    requires_all_axes=["E"], params=params_for_vacuum(),
    produces_desc="有符号残差、实测支持掩码、模型参数、失败/触边及可选替代窗诊断",
    compute_fn=compute_vacuum, render_fn=render_background,
)
