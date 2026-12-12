"""Display-only spatial projection; reuse a fused preview when available."""
import numpy as np

from .kernels.large_arrays import reduce_array
from .kernels.packet_grid import SPATIAL
from .plotting import make_image_figure, make_spectra_figure


def render_spatial(pkt, ctx, title):
    figures = []
    axes = [a for a in pkt.axes if a in SPATIAL]
    # Preview-only mean projection: never removes E/q/t from the scientific packet.
    if axes:
        display_axes = axes[-2:]
        reduction = tuple(i for i, a in enumerate(pkt.axes) if a not in display_axes)
        preview = ctx.get('spatial_preview')
        if preview is not None and preview[0] is pkt.data:
            image = preview[1]
        else:
            image = (reduce_array(pkt.data, reduction) if reduction else
                     np.where(np.isfinite(pkt.data), pkt.data, np.nan))
        if image.ndim == 1:
            figures.append(make_spectra_figure(pkt.axis_values(display_axes[0]), {title: image},
                            slot_id="spatial_profile", title=title, e_label=pkt.axis_label(display_axes[0])))
        else:
            y, x = display_axes
            figures.append(make_image_figure(image, slot_id="spatial_image", title=title + " · 均值投影（仅预览）",
                            x_vals=pkt.axis_values(x), y_vals=pkt.axis_values(y),
                            x_label=pkt.axis_label(x), y_label=pkt.axis_label(y), cmap="viridis", norm_mode="asinh",
                            local_origin=pkt.modality == 'HAADF'))
    return figures, {"输出形状": " × ".join(map(str, pkt.data.shape)), "命名轴": ", ".join(pkt.axes)}, \
        "needs_review" if pkt.warnings else "ok", "; ".join(pkt.warnings)
