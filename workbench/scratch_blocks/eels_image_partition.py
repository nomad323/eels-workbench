"""Manual straight segments with independently consumable area ports."""
from ..block_spec import BlockDefinition, ParamSpec
from ..image_lines import PARTITION, axis_param, render, segment_edges, selected_axis


def compute(pkt, params, ctx):
    axis = selected_axis(pkt.axes, params)
    bounds = segment_edges(params, pkt.data.shape[pkt.axes.index(axis)])
    return pkt.copy_with(meta={**pkt.meta, 'partition_count': len(bounds)-1,
                               'partition_segments': (axis, bounds)},
                         provenance=[*pkt.provenance, f'{PARTITION}_{axis}_{bounds}'])


BLOCK_SPEC = BlockDefinition(block_id=PARTITION, title='EELS-image 分区 · 手动分段', category='partition',
    summary='选择命名维度，拖动直线设定互不重叠的连续区间。每个 area 保留本段的原始数据及标尺；没有自动分区算法。',
    requires_all_axes=['E'], params=[axis_param(), ParamSpec('n_regions', '分段数', kind='number',
        default=2, min_val=2, max_val=5, step=1), ParamSpec('cuts','通道边界',kind='hidden',default=[])],
    compute_fn=compute, render_fn=render, native_input=True)
