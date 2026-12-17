"""Lazy export targets of linked plots. Reading state never renders or copies a cube."""
import numpy as np

from .background_scope import OUTSIDE, RANGES
from .fit_display import display_range
from .kernels.nan_lines import grid_selector, pretrim_indices
from .kernels.npy_io import AxisCoord
from .plotting import RenderedFigure, apply_energy_display_weight, export_figure_slots, make_image_figure, make_spectra_figure
from .blocks import FIT_BLOCKS
from .spectrum_preview import preview_mode, haadf_coordinate, haadf_display_axes, haadf_plane, local_display_curves, select_indices

HAADF = 'linked_haadf'
EELS = 'linked_eels'
FIT = 'linked_fit'
RESIDUAL = 'linked_residual'


def slots(block, pkt):
    if not preview_mode(block, pkt) or pkt.meta.get('unavailable'):
        return {}
    result = {HAADF: 'HAADF'} if haadf_display_axes(pkt) else {}
    if block in FIT_BLOCKS:
        if pkt.background is not None:
            result.update({FIT: 'EELS 原谱 + 拟合背景（数据：全部位置）', RESIDUAL: '有符号残差（数据：全部位置）'})
        return result
    result[EELS] = '实时 EELS（数据：全部位置）'
    return result


def slot_info(block, result):
    """Only scalars/labels survive release. No rendering, sampling or packet references."""
    pkt = result.packet
    info = [dict(slot_id=f.slot_id, title=f.title, png_bytes=len(f.png_bytes), svg_bytes=len(f.svg_bytes),
                 data_bytes=sum(a.nbytes for a in f.data_arrays.values()), values=sum(a.size for a in f.data_arrays.values()))
            for f in result.figures]
    for slot,title in slots(block, pkt).items():
        if slot == HAADF:
            _, axes = haadf_display_axes(pkt)
            dims = [pkt.data.shape[pkt.axes.index(a)] for a in axes]
            pixels = int(np.prod(dims))
            coords = sum(dims)
            size = pixels * pkt.haadf.dtype.itemsize + coords * 8
            count = pixels + coords
        else:
            coords = sum(pkt.data.shape)
            size = pkt.data.nbytes + coords * 8
            count = pkt.data.size + coords
            if slot == FIT:
                size = pkt.data.size * result.raw_input.data.dtype.itemsize + pkt.background.nbytes + coords * 8
                count += pkt.background.size
        info.append(dict(slot_id=slot,title=title,data_bytes=size,values=count))
    return info


def _fit_image(pkt, raw, params, slot, indices, title):
    curves, extrapolated = local_display_curves(pkt, raw, indices, pretrim_indices(pkt, indices), background=True)
    e = pkt.axis_values('E')
    windows = None
    ylabel = None
    skipped = '残差' not in curves
    if skipped:
        title += f'（{OUTSIDE}）'
        if slot == RESIDUAL:
            curves = {'有符号残差': np.full_like(e, np.nan)}
    elif slot == FIT:
        del curves['残差']
        factor = 1000. if pkt.coords.get('E') and pkt.coords['E'].unit == 'eV' else 1.
        editor = pkt.meta.get('window_editor', {})
        windows = [(lo / factor, hi / factor, color)
                   for bands, color in ((editor.get('effective', editor.get('primary', [])), '#3B82F6'),
                                        (editor.get('protected', []), '#EA850B'), (editor.get('quiet', []), '#059669'),
                                        (editor.get('upper', []), '#9333EA'))
                   for lo, hi in bands]
    else:
        residual, ylabel = apply_energy_display_weight(e, curves['残差'], params.get('weight_mode', 'none'))
        curves = {'有符号残差': residual}
    scale = params.get('spectrum_scale', 'linear')
    if scale == 'asinh':
        curves = {name: np.arcsinh(values) for name, values in curves.items()}
        ylabel = f'asinh · {ylabel or "Intensity (counts)"}'
    if extrapolated.any():
        title += '（含显示外推）'
    return make_spectra_figure(e, curves, slot_id=slot, title=title, e_label=pkt.axis_label('E'),
        e_range=None if skipped else display_range(pkt, params), shaded_windows=windows, y_label_override=ylabel,
        log_y=slot == FIT and scale == 'log')


def make_export(block, pkt, params, slot, formats, indices=None, *, raw=None):
    titles = slots(block, pkt)
    if slot not in titles:
        raise KeyError(slot)
    images = set(formats) & {'png', 'svg', 'html', 'pptx'}
    numeric = set(formats) & {'npy', 'txt', 'mat'}
    fig = RenderedFigure(slot, titles[slot])
    if images or slot == HAADF:
        chosen = select_indices(pkt, indices if indices is not None else {})
    if slot == HAADF:
        plane, _, geom = haadf_plane(pkt, chosen)
        def coords(name, length):
            c = geom[name+'_coord']
            return np.asarray(c['values']) if 'values' in c else c['offset'] + np.arange(length)*c['scale']
        x, y = coords('x',plane.shape[1]), coords('y',plane.shape[0])
        with export_figure_slots({slot: formats}):
            if geom['y_axis'] is None:
                fig = make_spectra_figure(x, {'HAADF': plane[0]}, slot_id=slot, title='HAADF',
                                          e_label=geom['x_label'], y_label_override='HAADF intensity (a.u.)')
                if numeric:
                    fig.data_arrays = {'data': plane[0], 'x': x}
                    fig.data_description = {'kind': 'haadf_profile', 'x_label': geom['x_label']}
            else:
                fig = make_image_figure(plane, slot_id=slot, title='HAADF', x_vals=x, y_vals=y,
                    x_label=geom['x_label'], y_label=geom['y_label'], cmap=params.get('haadf_cmap',params.get('cmap','magma')),
                    percentile=params.get('percentile',99.5), local_origin=True)
            fig.export_name = 'HAADF'
            if numeric:
                axes = [a for a in (geom['y_axis'], geom['x_axis']) if a is not None]
                fig.data_description['signal'] = {
                    'axes': axes, 'calibrations': [haadf_coordinate(pkt, a, calibration=True) for a in axes]}
            return fig
    if images and slot in (FIT, RESIDUAL):
        label = 'EELS 原谱 + 拟合背景' if slot == FIT else '有符号残差'
        with export_figure_slots({slot: images}):
            fig = _fit_image(pkt, raw, params, slot, chosen, f'{label} · {chosen}' if chosen else label)
    elif images:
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
    fig.export_name = {EELS: 'EELS', FIT: '原谱与拟合', RESIDUAL: '残差'}[slot]
    if numeric:
        # Keep the immutable result by reference; exporters stream from it. No spatial sum or flattening.
        fig.data_arrays = {'data':pkt.data, **{f'axis_{a}':pkt.axis_values(a) for a in pkt.axes}}
        fig.data_description = {'kind':'eels_field','axes':list(pkt.axes),'axis_labels':{a:pkt.axis_label(a) for a in pkt.axes},
            'signal': {'axes': list(pkt.axes), 'calibrations': [
                pkt.coords.get(a, AxisCoord(unit='ch' if a == 'E' else 'px')).calibration() for a in pkt.axes]},
            'array_meanings':{'data':'该节点全部位置的 EELS；保持命名轴顺序、标尺、符号和 NaN。'}}
        if slot == FIT:
            # Never reconstruct raw values by adding residual and background: outside
            # the fit support those may both be NaN even when the measurement is finite.
            fig.data_arrays['data'] = grid_selector(pkt.meta.get('nan_line_indices', {}))(raw.data, pkt.axes)
            fig.data_arrays['background'] = pkt.background
            fig.data_description['array_meanings'] = {'data': '全部位置原谱（当前节点网格）', 'background': '正式拟合背景，不含显示外推'}
        elif slot == RESIDUAL:
            fig.data_description['array_meanings']['data'] = '全部位置的正式有符号残差，不含显示权重或外推。'
        if slot in (FIT, RESIDUAL) and (ranges := pkt.meta.get(RANGES)):
            fig.data_description['background_q_ranges'] = ranges
            key, note = ('background', 'q 选区外没有拟合，背景为 NaN。') if slot == FIT else (
                'data', '仅 q 选区内是扣背底结果，区外为未扣背底的输入值。')
            fig.data_description['array_meanings'][key] += note
    return fig
