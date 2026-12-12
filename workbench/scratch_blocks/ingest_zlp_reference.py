"""Alignment-only low-loss source. File discovery/loading stays at the engine boundary."""
from copy import deepcopy

from workbench.block_spec import BlockDefinition
from workbench.blocks.ingest_blocks import INGEST_SYNCHRONIZED, _render_ingest


def compute(_pkt, _params, ctx):
    packet = ctx["source_packet"]
    if "E" not in packet.axes:
        raise ValueError("零峰绑定需要 EELS 能量谱；HAADF 请使用普通导入起点")
    warnings = list(packet.warnings)
    if packet.coords.get("E") is None or packet.coords["E"].unit not in ("eV", "meV"):
        warnings.append("绑定参考尚无 eV/meV 能量标尺，只可预处理，不能据此声称能量绑定有效")
    return packet.copy_with(meta={**packet.meta, "source_role": "alignment_reference"}, warnings=warnings,
                            provenance=packet.provenance + ["alignment_only_reference"])


BLOCK_SPEC = BlockDefinition(show_local_eels=False,
    block_id="ingest_zlp_reference", title="零峰绑定", category="ingest", is_root=True,
    summary="只提供能量对齐参考，不参与零峰背景拟合或强度归一化。可先积分、空间对齐，再在测量谱的 ZLP Align 中选择本分支；未积分时通过配对 HAADF 匹配位置。",
    produces_desc="独立参考谱与配对 HAADF；JSON offset/scale；不自动扣背景",
    params=deepcopy(INGEST_SYNCHRONIZED.params),
    compute_fn=compute, render_fn=_render_ingest,
)
