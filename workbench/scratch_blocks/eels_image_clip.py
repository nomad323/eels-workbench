"""Manual multi-axis EELS image crop."""
from ..block_spec import BlockDefinition, ParamSpec
from ..image_lines import CLIP, axis_param, render, selected_axis, slice_packet


def compute(pkt, params, ctx):
    selected_axis(pkt.axes, params)
    return slice_packet(pkt, params['ranges'], CLIP)


BLOCK_SPEC = BlockDefinition(block_id=CLIP, title='EELS-image-clip · 手动裁剪', category='geometry',
    summary='在输入视图选择命名维度，拖动两条直线保留 [起点, 终点)。可逐轴设置；不积分、不自动寻边。',
    requires_all_axes=['E'], params=[axis_param(), ParamSpec('ranges', '各轴保留区间', kind='hidden', default={})],
    compute_fn=compute, render_fn=render, native_input=True)
