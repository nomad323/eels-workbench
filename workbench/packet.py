"""DataPacket v1: Named-Axis semantic bundle with synchronized companions and Claim-Check summary."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np

from .kernels.npy_io import AxisCoord, to_jsonable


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
        new_coords = {k: AxisCoord(v.scale, v.offset, v.unit) for k, v in self.coords.items()}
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

    def claim_check_summary(self) -> dict[str, Any]:
        """Compact ~300-byte JSON Claim-Check summary safe for Pi Agent context (no raw arrays!)."""
        # Stream metadata scans: importing a read-only 4D NPY must not allocate
        # a cube-sized finite mask or an eager float64 copy just for the UI.
        finite_count, val_min, val_max = 0, float("inf"), -float("inf")
        if self.data.size:
            for chunk in np.nditer(self.data, flags=["external_loop", "buffered"], order="K", buffersize=262144):
                finite_count += int(np.count_nonzero(np.isfinite(chunk)))
                if np.any(~np.isnan(chunk)):
                    val_min = min(val_min, float(np.nanmin(chunk)))
                    val_max = max(val_max, float(np.nanmax(chunk)))
        finite_frac = finite_count / self.data.size if self.data.size else 0.0
        if not finite_count:
            val_min = val_max = 0.0
        ranges = {}
        for idx, ax in enumerate(self.axes):
            vals = self.axis_values(ax)
            coord = self.coords.get(ax, AxisCoord())
            ranges[ax] = {
                "length": int(self.data.shape[idx]),
                "min": round(float(vals[0]), 4) if len(vals) else 0.0,
                "max": round(float(vals[-1]), 4) if len(vals) else 0.0,
                "scale": round(float(coord.scale), 6),
                "unit": coord.unit,
            }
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
