"""Per-figure numerical delivery; never extract values from PNGs or rounded traces."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np
from scipy.io import savemat

from .block_spec import BLOCK_REGISTRY
from . import linked_output
from .kernels.large_arrays import check_dense_work, require_disk
from .kernels.npy_io import to_jsonable


DATA_FORMATS = {"mat", "txt", "npy"}


def safe_name(value):
    # Bound UTF-8 byte length for both the download and its auxiliary ZIP members.
    cleaned = re.sub(r"[^\w-]+", "_", str(value)).strip("_-")
    return cleaned.encode("utf-8")[:80].decode("utf-8", errors="ignore").rstrip("_-") or "figure"


def figure_context(engine, node_id, result, *, dataset=None, root_datasets=None):
    """Small provenance only: packet.meta may contain entire cubes and is excluded."""
    node, packet = engine.nodes[node_id], result.packet
    item = dataset if dataset is not None else engine.active_dataset
    return {
        "node_id": node_id, "block_id": node.block_id, "block_title": engine._title(node),
        "params": node.params, "sample_id": packet.sample_id, "modality": packet.modality,
        "status": result.status, "status_reason": result.status_reason,
        "warnings": packet.warnings, "provenance": packet.provenance,
        "packet_axes": packet.axes, "packet_shape": list(packet.data.shape),
        "root_datasets": root_datasets if root_datasets is not None else {nid: engine._dataset_for(n, item).to_summary()
                          for nid, n in engine.nodes.items() if BLOCK_REGISTRY[n.block_id].is_root
                          and not n.params.get('awaiting_source') and (not n.params.get('dataset_key') or n.params['dataset_key'] in engine.datasets)},
        "workflow": engine.export_recipe_dict(),
    }


def _unit(label):
    match = re.search(r"\(([^()]*)\)\s*$", label or "")
    return match.group(1) if match else None


def write_figure_data(archive, stem, figure, formats, context):
    """Write requested data files and one same-stem strict JSON sidecar to a ZIP.

    TXT uses named, tab-separated numeric blocks (vectors as columns, matrices
    in original row/column order). JSON supplies zero-based data-line ranges.
    MAT v5 uses numeric variables with identical names, vectors as columns.
    """
    formats = DATA_FORMATS.intersection(formats)
    if not formats:
        return
    if not figure.data_arrays:
        raise ValueError(f"图件 {figure.slot_id} 未提供可导出的数值数据")
    arrays = {key: np.asarray(value) for key, value in figure.data_arrays.items()}
    for key, array in arrays.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", key):
            raise ValueError(f"无效的 MAT 变量名: {key}")
        if array.dtype.kind not in 'biuf' or array.ndim < 1:
            raise ValueError(f'导出数组 {key} 必须是实数数组')
    if isinstance(archive.filename, (str, Path)):
        raw_bytes = sum(a.nbytes for a in arrays.values())
        # Allow the worst plausible uncompressed output; MAT also needs a seekable spool.
        estimate = raw_bytes * (int('npy' in formats) + 2 * int('mat' in formats))
        if 'txt' in formats:
            estimate += 26 * sum(a.size for a in arrays.values())
        require_disk(Path(archive.filename).parent, estimate + (1 << 16), '导出数据')
    description = figure.data_description
    metadata = {
        "schema": "eels-figure-data-v1", "slot_id": figure.slot_id,
        "title": figure.title, "subtitle": figure.subtitle, "context": context,
        "description": description,
        "axis_units": {key: _unit(description.get(label)) for key, label in (
            ("x", "x_label"), ("y", "y_label"), ("display_x", "display_x_label"))},
        "arrays": {key: {"shape": list(a.shape), "dtype": str(a.dtype)} for key, a in arrays.items()},
        "files": [f"{stem.rsplit('/', 1)[-1]}.{fmt}" for fmt in sorted(formats - {"npy"})],
        "notes": [
            "导出的是此节点图件对应的数值，不是截图，也不是整个上游数据包。",
            "图件输入可能是局部切片、投影、均谱或显示外推；请结合图名、参数、来源与警告判断。",
            "原值、NaN、Inf、负残差及叠加掩膜均保留；不填零、不裁负、不作科学有效性背书。",
            "MAT 为 v5，向量存为列；TXT 为 UTF-8 的命名数组块，向量单列、矩阵按原行列排列。",
            "NPY 不使用 pickle，保留原形状与 dtype；主数组用同名 .npy，坐标/其余曲线用 __变量名.npy。",
            "TXT 注释以 # 开头；txt_data_start_line 为从 0 开始的行号，txt_rows 为数据行数。",
            "图像 data 的行对应 y、列对应 x，原点在上方；显示色标不改变导出 data。",
        ],
    }
    if description.get('kind') == 'eels_field':
        metadata['notes'] = ['数据覆盖当前节点网格的全部位置，非当前光标谱；变量含义见 description.array_meanings，axis_* 给出各维坐标。',
            'TXT 按 C 顺序排列前导索引，末轴为列（一维向量单列）；按 arrays 中的 shape 恢复。']
    if "npy" in formats:
        primary = next((key for key in ("data", "curve_1", "after") if key in arrays), next(iter(arrays)))
        for key, array in arrays.items():
            filename = f"{stem}{'' if key == primary else '__' + key}.npy"
            with archive.open(filename, "w", force_zip64=True) as dest:
                np.save(dest, array, allow_pickle=False)
            basename = filename.rsplit("/", 1)[-1]
            metadata["arrays"][key]["npy_file"] = basename
            metadata["files"].append(basename)
        metadata["npy_primary_array"] = primary
    if "mat" in formats:
        # savemat needs seeking. Spill to the session temporary disk, not a
        # second full archive-sized heap buffer; HTTP sends only complete ZIPs.
        largest = max(a.nbytes for a in arrays.values())
        if largest >= 2**31 - 1024:
            raise ValueError('单变量超过 MAT v5 兼容范围；请用 NPY 保留完整数据')
        check_dense_work(2 * largest, 'MAT v5 序列化（大数组可用 NPY）')
        with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as fp:
            savemat(fp, arrays, appendmat=False, oned_as="column", do_compression=False)
            fp.seek(0)
            with archive.open(f"{stem}.mat", "w", force_zip64=True) as dest:
                shutil.copyfileobj(fp, dest)
    if "txt" in formats:
        with archive.open(f"{stem}.txt", "w", force_zip64=True) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8", newline="\n") as fp:
                fp.write("# eels-figure-data-v1; see same-stem JSON for meanings, units and provenance\n")
                line = 1
                for key, array in arrays.items():
                    columns = array.shape[-1] if array.ndim > 1 else 1
                    rows = array.size // columns if columns else 0
                    fp.write(f"# array: {key}; shape: {list(array.shape)}; dtype: {array.dtype}\n")
                    metadata["arrays"][key].update(txt_data_start_line=line + 1,
                                                   txt_rows=rows, txt_columns=columns)
                    fmt = "%d" if array.dtype.kind in "biu" else "%.17g"
                    for idx in np.ndindex(array.shape[:-2]):
                        plane = array[idx]
                        np.savetxt(fp, plane, fmt=fmt, delimiter='\t')
                    line += 1 + rows
    archive.writestr(f"{stem}.json", json.dumps(to_jsonable(metadata), ensure_ascii=False, indent=2, allow_nan=False))


def _get_figure(engine, node_id, slot, fmt, indices=None):
    node = engine.nodes[node_id]
    if engine.manual_execution and node_id in engine.dirty_nodes:
        action = '请等实时拟合完成' if node.block_id in linked_output.FIT_BLOCKS else '请先点 ▶ 执行当前块'
        raise ValueError(f'当前图件尚未按最新设置执行；{action}')
    if engine.manual_execution and not engine._can_export_result(node_id):
        raise ValueError('已进入下一步或结果已释放；请重新执行此块后导出')
    result = engine.cached_results[node_id]
    if slot in linked_output.slots(node.block_id, result.packet):
        return linked_output.make_export(node.block_id,result.packet,node.params,slot,{fmt},indices,
                                         raw=result.raw_input or engine.cached_packets.get(node.parent_id))
    for fig in result.figures:
        if fig.slot_id == slot:
            return fig
    raise KeyError(slot)


def figure_image_export(engine, node_id, slot_id, image_format, indices=None):
    if image_format not in {"png", "svg"}:
        raise ValueError("图片导出仅支持 png / svg")
    with engine._lock:
        figure = _get_figure(engine,node_id,slot_id,image_format,indices)
    payload = figure.png_bytes if image_format == "png" else figure.svg_bytes
    if not payload:
        raise ValueError("图件未提供此图片格式")
    return payload


def build_figure_data_export(engine, node_id, slot_id, data_format, *, destination=None, indices=None):
    """Export one cached, committed figure; no endpoint or PPT checkbox required."""
    if data_format not in DATA_FORMATS:
        raise ValueError("数值导出格式仅支持 mat / txt / npy")
    with engine._lock:
        figure = _get_figure(engine,node_id,slot_id,data_format,indices)
        context = figure_context(engine, node_id, engine.cached_results[node_id])
        stem = f"{safe_name(context['block_title'])}-{safe_name(figure.export_name or figure.title or slot_id)}"
        buf = io.BytesIO() if destination is None else destination
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            write_figure_data(archive, stem, figure, {data_format}, context)
        return buf.getvalue() if destination is None else f"{stem}.zip"
