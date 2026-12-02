"""Thread-safe scientific figure builder producing both fast PNG previews and lossless SVG/PDF vectors."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import io
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import SymLogNorm
from matplotlib.figure import Figure
import numpy as np

# Configure crisp scientific typography across Linux, Windows, and macOS (with CJK support!)
matplotlib.rcParams["svg.fonttype"] = "none"  # Keep editable text in Illustrator!
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["font.sans-serif"] = [
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "PingFang SC",
    "SimHei",
    "DejaVu Sans",
    "Arial",
]


# Colorblind-friendly scientific curve palette
CURVE_COLORS = [
    "#1D4ED8",  # Cobalt Blue
    "#C2410C",  # Burnt Sienna
    "#0F766E",  # Deep Teal
    "#B45309",  # Warm Ochre
    "#4338CA",  # Indigo
    "#BE123C",  # Crimson
    "#15803D",  # Forest
]


@dataclass
class RenderedFigure:
    """Holds one generated figure slot on a block node, ready for UI preview & SVG/PDF/PPT export."""
    slot_id: str
    title: str
    subtitle: str = ""
    png_bytes: bytes = b""
    svg_bytes: bytes = b""
    interactive_trace: dict[str, Any] = field(default_factory=dict)

    _preview_source: bytes | None = field(default=None, init=False, repr=False, compare=False)
    _preview_url: str = field(default="", init=False, repr=False, compare=False)

    @property
    def png_data_url(self) -> str:
        # Bytes are immutable; changing the image invalidates this one-entry cache.
        if self._preview_source is not self.png_bytes:
            self._preview_url = "data:image/png;base64," + base64.b64encode(self.png_bytes).decode("ascii") if self.png_bytes else ""
            self._preview_source = self.png_bytes
        return self._preview_url


_export_slots = ContextVar("eels_export_slots", default=None)


@contextmanager
def export_figure_slots(slots):
    """Per-render export selection; normal interactive renders still build both formats."""
    token = _export_slots.set(slots)
    try:
        yield
    finally:
        _export_slots.reset(token)


def _export_figure(
    fig: Figure,
    slot_id: str,
    title: str,
    subtitle: str = "",
    dpi: int = 150,
    interactive_trace: dict[str, Any] | None = None,
) -> RenderedFigure:
    selection = _export_slots.get()
    formats = selection.get(slot_id, ()) if selection is not None else ("png", "svg")
    png = "png" in formats or "pptx" in formats or (
        "html" in formats and (interactive_trace or {}).get("kind") != "spectrum_1d")
    svg = "svg" in formats
    if not (png or svg):
        return RenderedFigure(slot_id, title, subtitle, interactive_trace=interactive_trace or {})
    FigureCanvasAgg(fig)
    fig.tight_layout(pad=1.1)
    # One-shot tight_layout has already positioned labels and colorbars. Its
    # placeholder otherwise triggers a redundant pre-draw for each savefig.
    # Do not override a user's automatic layout policy or tight bbox crop.
    if not (matplotlib.rcParams['figure.autolayout'] or matplotlib.rcParams['figure.constrained_layout.use']):
        fig.set_layout_engine(None)
    png_buf = io.BytesIO()
    if png:
        fig.savefig(png_buf, format="png", dpi=dpi)
    svg_buf = io.BytesIO()
    if svg:
        fig.savefig(svg_buf, format="svg")
    return RenderedFigure(
        slot_id=slot_id,
        title=title,
        subtitle=subtitle,
        png_bytes=png_buf.getvalue(),
        svg_bytes=svg_buf.getvalue(),
        interactive_trace=interactive_trace or {},
    )


def render_pdf_bytes_from_svg_or_fig(build_fn) -> bytes:
    """Helper when a direct PDF vector file is requested."""
    fig = build_fn()
    FigureCanvasAgg(fig)
    fig.tight_layout(pad=1.1)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    return buf.getvalue()


def apply_display_norm(arr: np.ndarray, norm_mode: str = "linear", percentile: float = 99.5) -> tuple[np.ndarray, float, float]:
    """Display-only intensity scaling (linear / asinh / symlog-like) without mutating scientific arrays."""
    a = np.asarray(arr, dtype=np.float64)
    fin = np.isfinite(a)
    if not np.any(fin):
        return a.copy(), 0.0, 1.0  # missing support stays masked, never a fabricated zero image
    vals = a[fin]
    has_neg = bool(np.min(vals) < -1e-9 * np.max(np.abs(vals)))
    pct = float(np.clip(percentile, 50.0, 100.0))

    if norm_mode == "asinh":
        scale = max(float(np.percentile(np.abs(vals), min(pct, 95.0))) * 0.25, 1e-9)
        mapped = np.arcsinh(a / scale)
        mvals = mapped[fin]
        vmax = float(np.percentile(np.abs(mvals), pct)) or 1.0
        vmin = -vmax if has_neg else float(np.percentile(mvals, 100.0 - pct))
        return mapped, vmin, vmax

    if has_neg:
        vmax = float(np.percentile(np.abs(vals), pct)) or 1.0
        return a, -vmax, vmax
    vmin = float(np.percentile(vals, max(0.0, 100.0 - pct)))
    vmax = float(np.percentile(vals, pct))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return a, vmin, vmax


def make_image_figure(
    image: np.ndarray,
    *,
    slot_id: str,
    title: str,
    subtitle: str = "",
    x_vals: np.ndarray | None = None,
    y_vals: np.ndarray | None = None,
    x_label: str = "X (px)",
    y_label: str = "Y (px)",
    cmap: str = "viridis",
    norm_mode: str = "linear",
    percentile: float = 99.5,
    overlay_mask: np.ndarray | None = None,
    highlight_row: int | None = None,
) -> RenderedFigure:
    fig = Figure(figsize=(5.6, 4.2), dpi=145, facecolor="#FFFFFF")
    ax = fig.add_subplot(111)
    if x_vals is not None:
        unit = "meV" if "(meV)" in x_label else "eV" if "(eV)" in x_label else ""
        factor, displayed = energy_display_scale(x_vals, unit)
        x_vals = np.asarray(x_vals) * factor
        if unit:
            x_label = x_label.replace(f"({unit})", f"({displayed})")
    if y_vals is not None:
        unit = "meV" if "(meV)" in y_label else "eV" if "(eV)" in y_label else ""
        factor, displayed = energy_display_scale(y_vals, unit)
        y_vals = np.asarray(y_vals) * factor
        if unit:
            y_label = y_label.replace(f"({unit})", f"({displayed})")
    mapped, vmin, vmax = apply_display_norm(image, norm_mode=norm_mode, percentile=percentile)

    ny, nx = image.shape[:2]
    extent = None
    if x_vals is not None and y_vals is not None and len(x_vals) >= 1 and len(y_vals) >= 1:
        dx = float(x_vals[1] - x_vals[0]) if len(x_vals) >= 2 else 1.
        dy = float(y_vals[1] - y_vals[0]) if len(y_vals) >= 2 else 1.
        extent = [
            float(x_vals[0] - dx / 2.0),
            float(x_vals[-1] + dx / 2.0),
            float(y_vals[-1] + dy / 2.0),
            float(y_vals[0] - dy / 2.0),
        ]

    norm_obj = None
    plot_data = mapped
    if norm_mode == "symlog":
        plot_data = image
        fin = image[np.isfinite(image)]
        linthresh = max(float(np.percentile(np.abs(fin), 50.0)) * 0.1, 1e-3) if fin.size else 1.0
        lim = max(float(np.percentile(np.abs(fin), percentile)), linthresh * 2) if fin.size else 1.0
        norm_obj = SymLogNorm(linthresh=linthresh, vmin=-lim if np.any(fin < 0) else 0.0, vmax=lim)
        im = ax.imshow(plot_data, cmap=cmap, norm=norm_obj, aspect="auto", extent=extent, interpolation="nearest")
    else:
        im = ax.imshow(plot_data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", extent=extent, interpolation="nearest")

    if overlay_mask is not None and overlay_mask.shape == image.shape:
        ax.contour(
            overlay_mask,
            levels=np.unique(overlay_mask[np.isfinite(overlay_mask)]),
            colors=["#F59E0B", "#10B981", "#EF4444", "#3B82F6"],
            linewidths=1.1,
            extent=extent,
            origin="upper",
        )

    if highlight_row is not None and 0 <= highlight_row < ny:
        y_pos = float(y_vals[highlight_row]) if y_vals is not None and len(y_vals) > highlight_row else float(highlight_row)
        ax.axhline(y_pos, color="#F59E0B", linestyle="--", linewidth=1.2, alpha=0.9)

    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#18181B", pad=8)
    ax.set_xlabel(x_label, fontsize=9, color="#3F3F46")
    ax.set_ylabel(y_label, fontsize=9, color="#3F3F46")
    ax.tick_params(labelsize=8, colors="#52525B")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    if norm_mode == "asinh":
        cbar.set_label("asinh scaled", fontsize=8)
    return _export_figure(fig, slot_id=slot_id, title=title, subtitle=subtitle)


def make_comparison_image_figure(
    before_img: np.ndarray,
    after_img: np.ndarray,
    shifts: np.ndarray | None,
    *,
    slot_id: str,
    title: str,
    x_label: str = "X",
    y_label: str = "Y",
    cmap: str = "magma",
) -> RenderedFigure:
    cols = 3 if shifts is not None else 2
    fig = Figure(figsize=(7.6 if cols == 3 else 6.2, 3.5), dpi=145, facecolor="#FFFFFF")
    ax1 = fig.add_subplot(1, cols, 1)
    ax2 = fig.add_subplot(1, cols, 2)

    m1, vmin1, vmax1 = apply_display_norm(before_img)
    m2, _, _ = apply_display_norm(after_img)
    ax1.imshow(m1, cmap=cmap, vmin=vmin1, vmax=vmax1, aspect="auto", interpolation="nearest")
    ax1.set_title("Before Align", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel(x_label, fontsize=8)
    ax1.set_ylabel(y_label, fontsize=8)
    ax1.tick_params(labelsize=7.5)

    im2 = ax2.imshow(m2, cmap=cmap, vmin=vmin1, vmax=vmax1, aspect="auto", interpolation="nearest")
    ax2.set_title("After Align", fontsize=9.5, fontweight="bold")
    ax2.set_xlabel(x_label, fontsize=8)
    ax2.tick_params(labelsize=7.5)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)

    if shifts is not None and cols == 3:
        ax3 = fig.add_subplot(1, 3, 3)
        rows = np.arange(len(shifts))
        ax3.plot(shifts, rows, color="#0F766E", linewidth=1.6)
        ax3.axvline(0.0, color="#A1A1AA", linestyle="--", linewidth=0.9)
        ax3.invert_yaxis()
        ax3.set_title("Shift Trace (px)", fontsize=9.5, fontweight="bold")
        ax3.set_xlabel("Δ shift", fontsize=8)
        ax3.tick_params(labelsize=7.5)
        ax3.grid(True, alpha=0.22)

    fig.suptitle(title, fontsize=10.5, fontweight="bold", color="#18181B", y=0.99)
    return _export_figure(fig, slot_id=slot_id, title=title)


def apply_energy_display_weight(
    e: np.ndarray,
    y: np.ndarray,
    weight_mode: str = "none",
    ref_energy: float = 60.0,
    temperature_k: float = 293.0,
) -> tuple[np.ndarray, str]:
    """Display-only spectral weighting (none / E^2 / Bose factor) matching eels toolbox options."""
    if weight_mode == "e2":
        ref = max(abs(float(ref_energy)), 1e-6)
        return y * ((e / ref) ** 2), f"Intensity × (E/{ref:g})²"
    if weight_mode == "bose":
        kb_ev = 8.617333262e-5
        # Auto-detect meV vs eV from axis magnitude
        kb = kb_ev * 1000.0 if np.nanmax(np.abs(e)) > 25.0 and np.median(np.diff(e)) > 0.05 else kb_ev
        kt = max(kb * float(temperature_k), 1e-6)
        pos_e = np.maximum(e, 0.0)
        factor = pos_e * (1.0 - np.exp(-np.clip(pos_e / kt, 0.0, 50.0)))
        return np.where(e >= 0, y * factor, np.nan), f"Bose-weighted ({temperature_k:g} K)"
    return y, "Counts / Intensity (a.u.)"


def energy_display_scale(values, unit):
    """Convert only known eV/meV display coordinates; never infer scientific units."""
    finite = np.asarray(values)[np.isfinite(values)]
    if unit not in ("eV", "meV") or not finite.size:
        return 1., unit
    ev = finite * (.001 if unit == "meV" else 1.)
    display_unit = "eV" if np.max(np.abs(ev)) >= 1. else "meV"
    return (1000. if unit == "eV" and display_unit == "meV" else
            .001 if unit == "meV" and display_unit == "eV" else 1.), display_unit


def make_spectra_figure(
    e: np.ndarray,
    curves: dict[str, np.ndarray],
    *,
    slot_id: str,
    title: str,
    subtitle: str = "",
    e_label: str = "Energy Loss (eV)",
    e_range: tuple[float, float] | None = None,
    shaded_windows: list[tuple[float, float, str]] | None = None,
    normalize: bool = False,
    stack_offset: float = 0.0,
    weight_mode: str = "none",
    log_y: bool = False,
    y_label_override: str | None = None,
) -> RenderedFigure:
    fig = Figure(figsize=(5.8, 4.0), dpi=145, facecolor="#FFFFFF")
    ax = fig.add_subplot(111)

    mask = np.ones(len(e), dtype=bool)
    if e_range is not None and e_range[1] > e_range[0]:
        mask = (e >= e_range[0]) & (e <= e_range[1])
        if np.count_nonzero(mask) < 2:
            mask = np.ones(len(e), dtype=bool)

    ex = e[mask]
    native_unit = "meV" if "(meV)" in e_label else "eV" if "(eV)" in e_label else "ch"
    display_factor, display_unit = energy_display_scale(ex, native_unit)
    display_label = e_label.replace(f"({native_unit})", f"({display_unit})")
    y_label = "Intensity (counts)"
    trace_curves: dict[str, list[float | None]] = {}

    for idx, (label, raw_y) in enumerate(curves.items()):
        yw, y_label = apply_energy_display_weight(ex, np.asarray(raw_y, dtype=np.float64)[mask], weight_mode=weight_mode)
        if normalize:
            fin = yw[np.isfinite(yw)]
            denom = float(np.max(np.abs(fin))) if fin.size else 1.0
            yw = yw / max(denom, 1e-12)
            y_label = "Normalized Intensity"
        yw_shifted = yw + idx * float(stack_offset)
        color = CURVE_COLORS[idx % len(CURVE_COLORS)]
        ls = "--" if ("背景" in label or "Background" in label or "Fit" in label) else "-"
        lw = 1.35 if ls == "--" else 1.65
        ax.plot(ex * display_factor, yw_shifted, label=label, color=color, linestyle=ls, linewidth=lw)
        trace_curves[label] = [round(float(v), 5) if np.isfinite(v) else None for v in yw_shifted]

    if shaded_windows:
        for w_lo, w_hi, w_color in shaded_windows:
            ax.axvspan(w_lo * display_factor, w_hi * display_factor, color=w_color, alpha=0.16)

    if log_y:
        ax.set_yscale("log")
    else:
        ax.axhline(0.0, color="#D4D4D8", linewidth=0.8, zorder=0)

    ax.set_title(title, fontsize=10.5, fontweight="bold", color="#18181B", pad=8)
    ax.set_xlabel(display_label, fontsize=9, color="#3F3F46")
    finite_x = ex[np.isfinite(ex)]
    if finite_x.size > 1:
        # NaN prediction tails must not silently shorten the displayed measurement axis.
        bounds = e_range if e_range is not None else (float(np.min(finite_x)), float(np.max(finite_x)))
        ax.set_xlim(bounds[0] * display_factor, bounds[1] * display_factor)
    y_label = y_label_override or y_label
    ax.set_ylabel(y_label, fontsize=9, color="#3F3F46")
    ax.tick_params(labelsize=8, colors="#52525B")
    ax.grid(True, alpha=0.22, linestyle="-")
    if len(curves) > 1 or any(k for k in curves):
        ax.legend(fontsize=8, frameon=True, facecolor="#FAFAFA", edgecolor="#E4E4E7")

    interactive = {
        "kind": "spectrum_1d",
        "x": [round(float(v * display_factor), 6) for v in ex],
        "x_label": display_label,
        "y_label": y_label,
        "curves": trace_curves,
    }
    return _export_figure(fig, slot_id=slot_id, title=title, subtitle=subtitle, interactive_trace=interactive)
