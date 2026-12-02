"""Alignment-only low-loss source. File discovery/loading stays at the engine boundary."""
from copy import deepcopy

from workbench.block_spec import BLOCK_REGISTRY, BlockDefinition
from workbench.blocks.ingest_blocks import _render_ingest


def compute(_pkt, _params, ctx):
    packet = ctx["source_packet"]
    return packet.copy_with(meta={**packet.meta, "source_role": "alignment_reference"},
                            provenance=packet.provenance + ["alignment_only_reference"])


BLOCK_SPEC = BlockDefinition(
    block_id="ingest_zlp_reference", title="零峰绑定", category="ingest", is_root=True,
    summary="只提供能量对齐参考，不参与零峰背景拟合或强度归一化。可先积分、空间对齐，再在测量谱的 ZLP Align 中选择本分支；未积分时通过配对 HAADF 匹配位置。",
    produces_desc="独立参考谱与配对 HAADF；JSON offset/scale；不自动扣背景",
    params=deepcopy(BLOCK_REGISTRY["ingest_synchronized"].params),
    compute_fn=compute, render_fn=_render_ingest,
)
