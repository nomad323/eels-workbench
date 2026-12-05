"""Manual channel-edge selections on the named input grid (no feature detection)."""
import numpy as np

from .block_spec import ParamSpec
from .kernels.large_arrays import copy_output
from .kernels.npy_io import AxisCoord, to_jsonable
from .scratch_blocks.spatial_crop import integer, transform_companions, transformed_meta
from .spectrum_preview import haadf_coordinate, haadf_display_axes, raster_view

CLIP = 'eels_image_clip'
PARTITION = 'eels_image_partition'
LINE_BLOCKS = {CLIP, PARTITION}
PARTITION_BLOCKS = {'auto_partition', PARTITION}


def axis_param():
    return ParamSpec('line_axis', '拖线维度', kind='select', default='', options=[])


def selected_axis(axes, params):
    axis = params.get('line_axis') or ('q' if 'q' in axes else 'E')
    if axis not in axes:
        raise ValueError(f'输入不含拖线维度 {axis}')
    return axis


def edges(values, size):
    if not isinstance(values, (list, tuple)):
        raise ValueError('边界须为通道索引列表')
    result = [integer(v, '通道边界') for v in values]
    if any(i > size for i in result) or any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError(f'边界须在 0…{size} 内严格递增，不能产生空段')
    return result


def segment_edges(params, size):
    count = integer(params['n_regions'], '分段数')
    if not 2 <= count <= min(5, size):
        raise ValueError('分段数须为 2–5，且不能超过所选轴的通道数')
    cuts = params.get('cuts')
    if cuts == []:
        cuts = [i * size // count for i in range(1, count)]  # initial ruler positions only
    if not isinstance(cuts, list) or len(cuts) != count - 1:
        raise ValueError('分段数和直线数不一致')
    return edges([0, *cuts, size], size)


def slice_packet(pkt, ranges, operation):
    if not isinstance(ranges, dict) or set(ranges) - set(pkt.axes):
        raise ValueError('裁剪区间须对应输入命名轴')
    slices = {}
    coords = dict(pkt.coords)
    for a, pair in ranges.items():
        n = pkt.data.shape[pkt.axes.index(a)]
        pair = edges(pair, n)
        if len(pair) != 2:
            raise ValueError('裁剪须有起点和终点')
        slices[a] = slice(*pair)
        coords[a] = coords.get(a, AxisCoord(unit='ch' if a in ('q','E') else 'px')).selected(n, slices[a])

    def cut(array, axes, mask=False):
        view = array[tuple(slices.get(a, slice(None)) for a in axes)]
        # A small retained slice must not pin an entire released upstream cube.
        return array if view.shape == array.shape else copy_output(view, bool if mask else np.float64)

    haadf, masks, bg = transform_companions(pkt, cut)
    meta = transformed_meta(pkt)
    for key in ('toolbox_zlp', 'nan_line_indices', 'normalization_factor', 'pearson_raw_1d'):
        meta.pop(key, None)
    return pkt.copy_with(data=cut(pkt.data, pkt.axes), coords=coords, haadf=haadf, masks=masks,
                         background=bg, series={}, meta=meta,
                         provenance=[*pkt.provenance, f'{operation}_{ranges}'])


def render(pkt, params, ctx):
    return [], {'输出轴': ', '.join(pkt.axes), '输出形状': list(pkt.data.shape)}, \
        'needs_review' if pkt.warnings else 'ok', '; '.join(pkt.warnings)


def source_guides(pkt, axis=None):
    """Capture only 1D/2D source views for editing even after the input is released."""
    axes = pkt.axes
    spatial = [a for a in axes if a in ('x','y','z')][-2:]
    layout = haadf_display_axes(pkt)
    if layout and set(spatial) == set(layout[1]):
        spatial = layout[1]  # same orientation as the position viewer
    planes = [[a for a in ('q', 'E') if a in axes], spatial]
    planes += [[a] for a in axes if not any(a in plane for plane in planes)]
    guides = {}
    for plane in filter(bool, planes):
        if axis is not None and axis not in plane:
            continue
        is_haadf = layout and set(plane) == set(layout[1])
        src, names = (pkt.haadf, layout[0]) if is_haadf else (pkt.data, axes)
        fixed = {a:n//2 for a,n in zip(names, src.shape) if a not in plane}
        sample = src[tuple(fixed.get(a, slice(None)) for a in names)]
        remaining = [a for a in names if a in plane]
        sample = sample.transpose([remaining.index(a) for a in plane])
        grid = []
        for a,n in zip(plane,sample.shape):
            c = haadf_coordinate(pkt,a) if is_haadf else pkt.coords.get(a, AxisCoord(unit='ch' if a in ('q','E') else 'px')).to_dict()
            grid.append(dict(axis=a, size=n, **c))
        guide = dict(grid=grid, fixed=fixed, title='HAADF' if is_haadf else 'EELS')
        if sample.ndim == 2:
            guide['image'] = raster_view(sample, cmap='magma' if is_haadf else 'viridis')['data_url']
        else:
            guide['profile'] = to_jsonable(sample)
        guides.update(dict.fromkeys(plane, guide))
    return guides
