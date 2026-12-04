"""DataPacket v1: Named-Axis semantic bundle with synchronized companions and Claim-Check summary."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any
import numpy as np

from .kernels.npy_io import AxisCoord, to_jsonable


@dataclass
class ValueStats:
    """Exact Claim-Check reductions; chunks must be disjoint finalized values."""
    finite: int = 0
    lo: float = float('inf')
    hi: float = -float('inf')

    def add(self, chunk, count):
        self.finite += count
        if count == chunk.size:
            self.lo = min(self.lo, float(chunk.min()))
            self.hi = max(self.hi, float(chunk.max()))
        elif count or not np.isnan(chunk).all():
            self.lo = min(self.lo, float(np.nanmin(chunk)))
            self.hi = max(self.hi, float(np.nanmax(chunk)))


@dataclass
class DataPacket:
    """Immutable-by-convention semantic data bundle passed between Scratch blocks."""
    sample_id: str
    acq_mode: str = "Sequence"
    modality: str = "EELS"
    kind: str = "eels_cube"  # eels_cube | eels_4d | spectrum_1d | multi_spectra | image_2d
    axes: list[str] = field(default_factory=lambda: ["y", "x", "E"])
    data: np.ndarray = field(default_factory=lambda: np.zeros((1, 1, 8)))
    coords: dict[str, AxisCoord] = field(default_factory=dict)

    # Companions that travel and transform synchronously with spatial axes
    haadf: np.ndarray | None = None
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    series: dict[str, np.ndarray] = field(default_factory=dict)  # Named 1D curves e.g. {"区域 1 (高衬度)": arr}
    background: np.ndarray | None = None
    lowloss_ref: dict[str, Any] | None = None  # Reserved slot for ZLP reference pairing

    # Control-plane metadata & AI intuition hints
    advisor_hints: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    provenance: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def copy_with(self, **changes: Any) -> "DataPacket":
        new_coords = {k: replace(v) for k, v in self.coords.items()}
        pkt = DataPacket(
            sample_id=self.sample_id,
            acq_mode=self.acq_mode,
            modality=self.modality,
            kind=self.kind,
            axes=list(self.axes),
            data=self.data,
            coords=new_coords,
            haadf=self.haadf,
            masks=dict(self.masks),
            series=dict(self.series),
            background=self.background,
            lowloss_ref=dict(self.lowloss_ref) if self.lowloss_ref else None,
            advisor_hints=dict(self.advisor_hints),
            meta=dict(self.meta),
            provenance=list(self.provenance),
            warnings=list(self.warnings),
        )
        for k, v in changes.items():
            setattr(pkt, k, v)
        return pkt

    def axis_values(self, axis_name: str) -> np.ndarray:
        if axis_name not in self.axes:
            raise KeyError(f"Axis '{axis_name}' not in packet axes {self.axes}")
        idx = self.axes.index(axis_name)
        length = self.data.shape[idx]
        coord = self.coords.get(axis_name, AxisCoord(1.0, 0.0, "ch" if axis_name == "E" else "px"))
        return coord.values(length)

    def axis_label(self, axis_name: str) -> str:
        names = {
            "E": "能量损失 ΔE",
            "x": "空间 X",
            "y": "空间 Y",
            "z": "扫描位置 Z",
            "q": "动量通道 q",
            "t": "序列帧 t",
        }
        coord = self.coords.get(axis_name)
        unit = coord.unit if coord else ("ch" if axis_name == "E" else "px")
        return f"{names.get(axis_name, axis_name)} ({unit})"

    @property
    def spatial_axes(self) -> list[str]:
        return [ax for ax in self.axes if ax in ("y", "x", "z", "q", "t")]

    def claim_check_summary(self, *, stats: ValueStats | None = None) -> dict[str, Any]:
        """Compact ~300-byte JSON Claim-Check summary safe for Pi Agent context (no raw arrays!)."""
        # Stream metadata scans: importing a read-only 4D NPY must not allocate
        # a cube-sized finite mask or an eager float64 copy just for the UI.
        if stats is None:
            stats = ValueStats()
            for chunk in np.nditer(self.data, flags=['external_loop', 'buffered', 'zerosize_ok'], order='K', buffersize=262144):
                count = chunk.size if chunk.dtype.kind in 'biu' else int(np.count_nonzero(np.isfinite(chunk)))
                stats.add(chunk, count)
        finite_frac = stats.finite / self.data.size if self.data.size else 0.0
        val_min, val_max = (stats.lo, stats.hi) if stats.finite else (0., 0.)
        ranges = {}
        for idx, ax in enumerate(self.axes):
            length = self.data.shape[idx]
            coord = self.coords.get(ax, AxisCoord())
            ranges[ax] = {
                "length": int(length),
                "min": round(float(coord.offset), 4) if length else 0.0,
                "max": round(float(coord.offset + (coord.indices[-1] if coord.indices else length - 1) * coord.scale), 4) if length else 0.0,
                "scale": round(float(coord.scale), 6),
                "unit": coord.unit,
            }
            if coord.indices is not None:
                ranges[ax]["gapped"] = True
        return to_jsonable(
            {
                "sample_id": self.sample_id,
                "acq_mode": self.acq_mode,
                "modality": self.modality,
                "kind": self.kind,
                "axes": self.axes,
                "shape": list(self.data.shape),
                "axis_ranges": ranges,
                "finite_support_fraction": round(finite_frac, 4),
                "value_range": [round(val_min, 4), round(val_max, 4)],
                "has_paired_haadf": self.haadf is not None and self.modality != "HAADF",
                "haadf_shape": list(self.haadf.shape) if self.haadf is not None else None,
                "mask_names": list(self.masks.keys()),
                "series_names": list(self.series.keys()),
                "has_lowloss_ref": self.lowloss_ref is not None,
                "advisor_hints": self.advisor_hints,
                "provenance": self.provenance,
                "warnings": self.warnings,
            }
        )
