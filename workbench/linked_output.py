"""Lazy export targets of linked plots. Reading state never renders or copies a cube."""
import numpy as np

from .plotting import RenderedFigure, export_figure_slots, make_image_figure, make_spectra_figure
from .spectrum_preview import OUTPUT_VIEWERS, haadf_display_axes, haadf_plane, select_indices

HAADF = 'linked_haadf'
EELS = 'linked_eels'


def slots(block, pkt):
    if block not in OUTPUT_VIEWERS | {'ingest_synchronized'} or 'E' not in pkt.axes or pkt.meta.get('unavailable'):
        return {}
    result = {HAADF: 'HAADF'} if haadf_display_axes(pkt) else {}
    result[EELS] = '实时 EELS（数据：全部位置）'
    return result


def make_export(block, pkt, params, slot, formats, indices=None):
    titles = slots(block, pkt)
    if slot not in titles:
        raise KeyError(slot)
    chosen = select_indices(pkt, indices if indices is not None else {})
    images = set(formats) & {'png', 'svg', 'html', 'pptx'}
    numeric = set(formats) & {'npy', 'txt', 'mat'}
    fig = RenderedFigure(slot, titles[slot])
    if slot == HAADF:
        plane, _, geom = haadf_plane(pkt, chosen)
        def coords(name, length):
            c = geom[name+'_coord']
            return np.asarray(c['values']) if 'values' in c else c['offset'] + np.arange(length)*c['scale']
        x, y = coords('x',plane.shape[1]), coords('y',plane.shape[0])
        with export_figure_slots({slot: formats}):
            return make_image_figure(plane, slot_id=slot, title='HAADF', x_vals=x, y_vals=y,
                x_label=geom['x_label'], y_label=geom['y_label'], cmap=params.get('haadf_cmap',params.get('cmap','magma')),
                percentile=params.get('percentile',99.5), local_origin=True)
    if images:
        position = {a:i for a,i in chosen.items() if a != 'q'}
        sample = pkt.data[tuple(position.get(a,slice(None)) for a in pkt.axes)]
        title = f'局部 EELS · {position}' if position else 'EELS'
        with export_figure_slots({slot: images}):
            if 'q' in pkt.axes:
                if pkt.axes.index('E') < pkt.axes.index('q'):
                    sample = sample.T
                fig = make_image_figure(sample,slot_id=slot,title=title,x_vals=pkt.axis_values('E'),y_vals=pkt.axis_values('q'),
                    x_label=pkt.axis_label('E'),y_label=pkt.axis_label('q'),cmap='viridis',norm_mode=params.get('spectrum_scale','linear'))
            else:
                fig = make_spectra_figure(pkt.axis_values('E'), {'EELS':sample},slot_id=slot,title=title,e_label=pkt.axis_label('E'))
    if numeric:
        # Keep the immutable result by reference; exporters stream from it. No spatial sum or flattening.
        fig.data_arrays = {'data':pkt.data, **{f'axis_{a}':pkt.axis_values(a) for a in pkt.axes}}
        fig.data_description = {'kind':'eels_field','axes':list(pkt.axes),'axis_labels':{a:pkt.axis_label(a) for a in pkt.axes},
            'array_meanings':{'data':'该节点全部位置的 EELS；保持命名轴顺序、标尺、符号和 NaN。'}}
    return fig
