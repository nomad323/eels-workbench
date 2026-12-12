"""Safe NPY (v1/v2/v3), sidecar JSON calibration and synchronized source-file pairing."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import operator
from pathlib import Path
import re
from typing import Any

import numpy as np
from numpy.lib import format as npformat

# Official synchronized acquisition naming rule:
# (Acquire|Sequence) Synchronized (EELS Image|EELS|HAADF) <ID>.(npy|json|dm4)
SYNC_FILE_RE = re.compile(
    r"^(?:(?P<prefix>.+?)[_-])?"
    r"(?P<mode>Acquire|Sequence)\s+Synchronized\s+"
    r"(?P<kind>EELS\s+Image|EELS|HAADF)\s+"
    r"(?P<acq_id>\d+)\.(?P<ext>npy|json|dm4)$",
    re.IGNORECASE,
)


def read_npy_header(fp) -> tuple[tuple[int, ...], np.dtype]:
    """Read NPY v1/v2/v3 header safely; reject object/non-numeric and Fortran arrays."""
    version = npformat.read_magic(fp)
    readers = {
        (1, 0): npformat.read_array_header_1_0,
        (2, 0): npformat.read_array_header_2_0,
        (3, 0): getattr(npformat, "read_array_header_3_0", npformat.read_array_header_2_0),
    }
    if version not in readers:
        raise ValueError(f"Unsupported NPY version {version}")
    try:
        shape, fortran, dtype = readers[version](fp)
    except ValueError:
        raise
    except Exception as exc:  # a crafted header can raise TypeError, MemoryError, TokenError...
        raise ValueError(f"Invalid NPY header: {type(exc).__name__}") from exc
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in shape):
        raise ValueError("Invalid NPY shape")
    if fortran or dtype.hasobject or dtype.kind not in "biufc":
        raise ValueError("Only C-order numeric arrays accepted")
    return shape, dtype


def read_exact(fp, n: int) -> bytes:
    """Handle legal short reads; EOF before n bytes remains an error."""
    n = operator.index(n)
    if n < 0:
        raise ValueError("Byte count must be nonnegative")
    chunks = []
    remaining = n
    while remaining:
        chunk = fp.read(remaining)
        if not chunk:
            raise OSError(f"Truncated input: {n - remaining} < {n}")
        if len(chunk) > remaining:
            raise OSError("Stream returned more bytes than requested")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def load_npy_safe(path: str | Path, *, mmap: bool = False) -> np.ndarray:
    """Load safe numeric C-order NPY; optional read-only native-dtype mapping for UI imports."""
    p = Path(path)
    with p.open("rb") as fp:
        shape, dtype = read_npy_header(fp)
        size = math.prod(shape) * dtype.itemsize
        if p.stat().st_size < fp.tell() + size:
            raise OSError('Truncated NPY data')
        if not size:
            empty = np.empty(shape, dtype=dtype if mmap else np.float64)
            empty.setflags(write=not mmap)
            return empty
        source = np.memmap(fp, dtype=dtype, mode='r', offset=fp.tell(), shape=shape, order='C')
    if mmap:
        return source
    # Independent writable float64 output, without a second, file-sized bytes object.
    from .large_arrays import copy_output
    return copy_output(source, np.float64)


def to_jsonable(x: Any) -> Any:
    """Convert NumPy scalars/arrays and non-finite floats cleanly to strict JSON types."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, np.generic):
        return to_jsonable(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, Path):
        return str(x)
    return x


@dataclass
class AxisCoord:
    scale: float = 1.0
    offset: float = 0.0
    unit: str = "ch"
    # Retained source indices relative to offset, only set for interior gaps.
    indices: tuple[int, ...] | None = None

    def values(self, length: int) -> np.ndarray:
        index = np.arange(length, dtype=np.float64) if self.indices is None else np.asarray(self.indices, dtype=np.float64)
        return self.offset + index * self.scale

    def selected(self, length: int, selection) -> AxisCoord:
        if self.indices is None and isinstance(selection, slice) and selection.step in (None, 1):
            start, _, _ = selection.indices(length)
            return AxisCoord(self.scale, self.offset + start * self.scale, self.unit)
        index = (np.arange(length) if self.indices is None else np.asarray(self.indices))[selection]
        if not index.size:
            return AxisCoord(self.scale, self.offset, self.unit)
        first = int(index[0])
        gaps = None if np.all(np.diff(index) == 1) else tuple(map(int, index - first))
        return AxisCoord(self.scale, self.offset + first * self.scale, self.unit, gaps)

    def calibration(self, *, values=False) -> dict[str, Any]:
        result = {"scale": float(self.scale), "offset": float(self.offset), "unit": str(self.unit)}
        if self.indices is not None:
            if values:
                result["values"] = self.values(len(self.indices)).tolist()
            else:
                result["indices"] = list(self.indices)
        return result

    def to_dict(self) -> dict[str, Any]:
        return self.calibration(values=True)


def _calibration_number(value: Any, name: str) -> float:
    """A finite number from sidecar JSON; other types and NaN/Inf are errors, not defaults."""
    if isinstance(value, (list, dict)):
        raise ValueError(f"标尺 JSON 的 {name} 须为数值")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"标尺 JSON 的 {name} 须为数值") from exc
    if not math.isfinite(number):
        raise ValueError(f"标尺 JSON 的 {name} 须为有限数值")
    return number


def _nion_axes(meta: dict[str, Any], ndim: int, is_seq: bool, haadf: bool) -> list[str] | None:
    """Axis names from Nion Swift [sequence] + collection (scan) + datum (detector) counts.

    None when the counts are absent, not integers, inconsistent with ndim or unsupported.
    """
    counts = (meta.get("collection_dimension_count"), meta.get("datum_dimension_count"))
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in counts):
        return None
    c, d = counts
    seq = ["t"] if is_seq else []
    if len(seq) + c + d != ndim:
        return None
    if haadf:
        return seq + ["y", "x"][-d:] if c == 0 and d in (1, 2) else None
    if c > 2 or d not in (1, 2):
        return None
    # A line scan is z beside q and x beside a bare spectrum, as in the file-name rules.
    return seq + [[], ["z" if d == 2 else "x"], ["y", "x"]][c] + ["q", "E"][-d:]


def parse_sidecar_calibrations(
    meta: dict[str, Any] | None,
    ndim: int,
    modality: str,
) -> tuple[list[str], dict[str, AxisCoord], dict[str, Any]]:
    """Extract axis names and physical calibrations from Nion Swift or custom sidecar JSON.

    Degrades to channel/pixel coordinates when sidecar JSON is absent or lacks calibrations.
    A calibration list that does not match the array dimensions, or a non-numeric/non-finite
    value, is an error: applying it by position would put physical units on the wrong axes.
    """
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("标尺 JSON 顶层须为对象")
    is_seq = bool(meta.get("is_sequence", False)) if meta else False
    # Determine canonical axis names from dimensionality and modality
    norm_mod = modality.upper().strip()
    if norm_mod == "HAADF":
        if ndim == 1:
            axes = ["x"]
        elif ndim == 2:
            axes = ["y", "x"]
        else:
            axes = ["t", "y", "x"][-ndim:]
    elif norm_mod == "EELS IMAGE":
        if ndim == 2:
            axes = ["q", "E"]
        elif ndim == 3:
            axes = ["z", "q", "E"]
        else:
            axes = (["t", "y", "x", "q", "E"] if is_seq else ["y", "x", "q", "E"])[-ndim:]
    else:  # Standard Synchronized EELS
        if ndim == 1:
            axes = ["E"]
        elif ndim == 2:
            axes = ["t", "E"] if is_seq else ["x", "E"]
        elif ndim == 3:
            axes = ["t", "x", "E"] if is_seq else ["y", "x", "E"]
        else:
            axes = ["t", "y", "x", "E"][-ndim:]
    # Nion Swift dimension counts, when self-consistent, override the file-name guess.
    axes = _nion_axes(meta or {}, ndim, is_seq, norm_mod == "HAADF") or axes

    default_units = {"E": "ch", "q": "ch", "x": "px", "y": "px", "z": "px", "t": "frame"}
    coords = {ax: AxisCoord(1.0, 0.0, default_units.get(ax, "px")) for ax in axes}
    extra_info: dict[str, Any] = {"calibrated": False}

    if not meta:
        return axes, coords, extra_info

    # 1. Nion Swift standard dimensional_calibrations list
    dim_cals = meta.get("dimensional_calibrations") or meta.get("spatial_calibrations") or meta.get("calibrations")
    if isinstance(dim_cals, list) and len(dim_cals) > 0:
        if len(dim_cals) != ndim:
            raise ValueError(f"标尺 JSON 有 {len(dim_cals)} 条维度标定，数组为 {ndim} 维；请确认 JSON 与数据文件对应")
        for idx, ax in enumerate(axes):
            if idx < len(dim_cals) and isinstance(dim_cals[idx], dict):
                dc = dim_cals[idx]
                raw_scale = dc.get("scale", 1.0)
                # invalid zero must not silently become 1; the ingest block rejects it
                scale = _calibration_number(1.0 if raw_scale is None else raw_scale, f"第 {idx + 1} 维 scale")
                offset = _calibration_number(dc.get("offset", 0.0) or 0.0, f"第 {idx + 1} 维 offset")
                unit = str(dc.get("units", dc.get("unit", "")) or default_units.get(ax, "px")).strip()
                if not unit:
                    unit = default_units.get(ax, "px")
                coords[ax] = AxisCoord(scale=scale, offset=offset, unit=unit)
                if unit not in ("ch", "px", "frame") or scale != 1.0 or offset != 0.0:
                    extra_info["calibrated"] = True

    if dim_cals:
        extra_info["calibration_source"] = next((k for k in ("dimensional_calibrations", "spatial_calibrations", "calibrations") if meta.get(k)), "")

    # 2. Explicit flat or nested convenience keys (energy_offset, dispersion, pixel_size_nm, etc.)
    hw = meta.get("metadata", {}).get("hardware_source", {}) if isinstance(meta.get("metadata"), dict) else {}
    if not isinstance(hw, dict):
        hw = {}
    flat_sources = [meta, hw]
    for src in flat_sources:
        if not isinstance(src, dict):
            continue
        if "E" in coords:
            disp = src.get("dispersion") or src.get("energy_scale") or src.get("eV_per_channel")
            e_off = src.get("energy_offset") if "energy_offset" in src else src.get("e_offset")
            e_unit = src.get("energy_unit") or src.get("energy_units")
            if disp is not None:
                coords["E"].scale = _calibration_number(disp, "dispersion")
                if coords["E"].unit == "ch":
                    coords["E"].unit = str(e_unit or "eV")
                extra_info["calibrated"] = True
            if e_off is not None:
                coords["E"].offset = _calibration_number(e_off, "energy_offset")
                if coords["E"].unit == "ch":
                    coords["E"].unit = str(e_unit or "eV")
                extra_info["calibrated"] = True
        for sp_ax in ("x", "y", "z"):
            if sp_ax in coords:
                px = src.get("pixel_size") or src.get("pixel_size_nm") or src.get(f"{sp_ax}_scale")
                if px is not None:
                    coords[sp_ax].scale = _calibration_number(px, "pixel_size")
                    if coords[sp_ax].unit == "px":
                        coords[sp_ax].unit = str(src.get("spatial_unit", "nm"))
                    extra_info["calibrated"] = True

    for key in ("high_tension_v", "beam_energy_eV", "exposure_ms", "collection_angle_mrad", "convergence_angle_mrad", "title"):
        if key in meta:
            extra_info[key] = meta[key]
        elif key in hw:
            extra_info[key] = hw[key]

    return axes, coords, extra_info


def parse_signal_calibrations(meta, shape, modality):
    """Read a workbench NPY figure sidecar, or fall back to raw acquisition JSON."""
    if not isinstance(meta, dict) or meta.get('schema') != 'eels-figure-data-v1':
        return parse_sidecar_calibrations(meta, len(shape), modality)

    description = meta.get('description')
    if not isinstance(description, dict):
        raise ValueError('工作台导出 JSON 缺少图件说明')
    signal = description.get('signal')
    legacy = signal is None
    if legacy:
        # Older linked exports kept exact coordinates in auxiliary files only.
        slot = meta.get('slot_id')
        if description.get('kind') == 'eels_field':
            axes = description.get('axes')
        elif slot in ('raw_haadf', 'linked_haadf'):
            axes = ['x'] if description.get('kind') == 'haadf_profile' else ['y', 'x']
        elif slot == 'integrated_eels_1d':
            axes = ['E']
        else:
            raise ValueError('该工作台图件未声明可复用的 EELS/HAADF 主数组，请导出相应的 EELS 或 HAADF 数据')
    elif isinstance(signal, dict):
        axes = signal.get('axes')
    else:
        raise ValueError('工作台导出 JSON 的 signal 格式有误')

    is_haadf = modality.upper() == 'HAADF'
    units = {'x': 'px', 'y': 'px', 'z': 'px', 't': 'frame', 'q': 'ch', 'E': 'ch'}
    if (not isinstance(axes, list) or len(axes) != len(shape) or not axes
            or any(not isinstance(a, str) or a not in units for a in axes) or len(set(axes)) != len(axes)):
        raise ValueError('工作台导出 JSON 的命名轴与数组维数不符')
    if (is_haadf and set(axes) & {'E', 'q'}) or (not is_haadf and 'E' not in axes):
        raise ValueError('工作台导出数据类型与所选文件角色不符，请检查 EELS / HAADF 选择')

    primary, arrays = meta.get('npy_primary_array'), meta.get('arrays')
    info = arrays.get(primary) if isinstance(arrays, dict) and isinstance(primary, str) else None
    if not isinstance(info, dict) or info.get('shape') != list(shape):
        raise ValueError('工作台导出 JSON 与 NPY 主数组形状不符；请选择 ZIP 内的主 .npy，而不是 __变量名.npy')
    if legacy:
        return axes, {a: AxisCoord(unit=units[a]) for a in axes}, {
            'calibrated': False, 'legacy_figure_sidecar': True}

    calibrations = signal.get('calibrations')
    if not isinstance(calibrations, list) or len(calibrations) != len(shape):
        raise ValueError('工作台导出 JSON 的标尺条数与数组维数不符')
    coords = {}
    for a, n, cal in zip(axes, shape, calibrations):
        if not isinstance(cal, dict) or not isinstance(cal.get('unit'), str) or not cal['unit']:
            raise ValueError(f'工作台导出 JSON 的 {a} 轴标尺无效')
        scale = _calibration_number(cal.get('scale'), f'{a} 轴 scale')
        offset = _calibration_number(cal.get('offset'), f'{a} 轴 offset')
        indices = cal.get('indices')
        if indices is not None and (not isinstance(indices, list) or len(indices) != n
                                    or any(type(i) is not int for i in indices)):
            raise ValueError(f'工作台导出 JSON 的 {a} 轴索引与数组长度不符')
        coords[a] = AxisCoord(scale, offset, cal['unit'], None if indices is None else tuple(indices))
    return axes, coords, {'calibrated': any(c.unit not in ('ch', 'px', 'frame') or c.scale != 1 or c.offset != 0
                                             for c in coords.values()),
                           'calibration_source': 'workbench figure export'}


@dataclass
class PairedAcquisitionItem:
    """Represents one discovered synchronized dataset in a folder."""
    group_key: str
    acq_mode: str
    acq_id: str
    modality: str  # "EELS" or "EELS Image"
    eels_path: Path
    eels_json: Path | None = None
    haadf_path: Path | None = None
    haadf_json: Path | None = None
    extra_files: list[Path] = field(default_factory=list)

    def to_summary(self) -> dict[str, Any]:
        return {
            "group_key": self.group_key,
            "acq_mode": self.acq_mode,
            "acq_id": self.acq_id,
            "modality": self.modality,
            "eels_file": self.eels_path.name,
            "has_eels_json": self.eels_json is not None,
            "haadf_file": self.haadf_path.name if self.haadf_path else None,
            "has_haadf_json": self.haadf_json is not None,
            "combination": "haadf" if self.modality == "HAADF" else "paired" if self.haadf_path else "eels",
            "file_format": self.eels_path.suffix.lower().lstrip("."),
            "file_formats": ({"haadf": self.eels_path.suffix.lower().lstrip(".")} if self.modality == "HAADF" else
                             {"eels": self.eels_path.suffix.lower().lstrip("."),
                              **({"haadf": self.haadf_path.suffix.lower().lstrip(".")} if self.haadf_path else {})}),
            "files": {"eels": self.eels_path.name if self.modality != "HAADF" else "",
                      "eels_json": self.eels_json.name if self.eels_json and self.modality != "HAADF" else "",
                      "haadf": self.haadf_path.name if self.haadf_path else "",
                      "haadf_json": self.haadf_json.name if self.haadf_json else ""},
        }


def scan_synchronized_directory(directory: str | Path) -> list[PairedAcquisitionItem]:
    """Scan a folder using the official 3-class synchronized naming rule and pair EELS + HAADF + JSON."""
    folder = Path(directory)
    if not folder.is_dir():
        return []

    buckets: dict[tuple[str, str, str], dict[str, Path]] = {}
    for f in sorted(folder.iterdir()):
        if not f.is_file():
            continue
        m = SYNC_FILE_RE.match(f.name)
        if not m:
            continue
        prefix = (m.group("prefix") or "").strip().lower()
        mode = m.group("mode").capitalize()
        kind = re.sub(r"\s+", " ", m.group("kind").strip()).upper()
        if kind == "EELS IMAGE":
            kind_norm = "EELS Image"
        elif kind == "EELS":
            kind_norm = "EELS"
        else:
            kind_norm = "HAADF"
        acq_id = m.group("acq_id")
        ext = m.group("ext").lower()
        key = (prefix, mode, acq_id)
        buckets.setdefault(key, {})[f"{kind_norm}.{ext}"] = f

    items: list[PairedAcquisitionItem] = []
    for (prefix, mode, acq_id), files in sorted(buckets.items(), key=lambda x: (x[0][1], int(x[0][2]))):
        for mod in ("EELS", "EELS Image"):
            data_path = files.get(f"{mod}.npy") or files.get(f"{mod}.dm4")
            if data_path is None:
                continue
            eels_json = files.get(f"{mod}.json")
            if eels_json is None:
                candidate = data_path.with_suffix(".json")
                if candidate.is_file():
                    eels_json = candidate
            haadf_path = files.get("HAADF.npy") or files.get("HAADF.dm4")
            haadf_json = files.get("HAADF.json")
            if haadf_path is not None and haadf_json is None:
                hcand = haadf_path.with_suffix(".json")
                if hcand.is_file():
                    haadf_json = hcand
            label_prefix = f"{prefix}_" if prefix else ""
            mod_slug = "EELSImg" if mod == "EELS Image" else "EELS"
            group_key = f"{label_prefix}{mode}_{mod_slug}_{acq_id}"
            items.append(
                PairedAcquisitionItem(
                    group_key=group_key,
                    acq_mode=mode,
                    acq_id=acq_id,
                    modality=mod,
                    eels_path=data_path,
                    eels_json=eels_json,
                    haadf_path=haadf_path,
                    haadf_json=haadf_json,
                )
            )
    return items
