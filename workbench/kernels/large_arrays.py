"""Bounded working sets for dense NumPy packets. No persistent result cache."""
from __future__ import annotations

import errno
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from ..fit_jobs import fit_checkpoint

# Storage/iteration policy, not scientific parameters. A float64 tile is ≤ 8 MiB.
TILE_VALUES = 1 << 20
MAP_BYTES = 128 << 20


def temporary_parent():
    """Prefer disk to Linux's often RAM-backed /tmp. Respect operator overrides."""
    if sys.platform.startswith('linux') and not any(os.getenv(k) for k in ('TMPDIR', 'TEMP', 'TMP')):
        if os.path.isdir('/var/tmp') and os.access('/var/tmp', os.W_OK | os.X_OK):
            return '/var/tmp'
    return tempfile.gettempdir()


# Leave room for the OS and a useful error response. This is a preflight, not a quota.
DISK_RESERVE = 256 << 20


def require_disk(directory, nbytes, purpose):
    free = shutil.disk_usage(directory).free
    if free < nbytes + DISK_RESERVE:
        raise OSError(errno.ENOSPC, f'{purpose}需要约 {nbytes / 2**30:.2f} GiB，'
                      f'{directory} 可用 {free / 2**30:.2f} GiB（另保留 256 MiB）；未继续写入')


def empty_output(shape, dtype=np.float64):
    """Dense independent array; large files disappear with the last array/view.

    Reserve the space *before* mmap writes: extending a sparse file and catching
    MemoryError cannot recover from a later ENOSPC/SIGBUS during a page fault.
    """
    dtype = np.dtype(dtype)
    nbytes = math.prod(shape) * dtype.itemsize
    if nbytes < MAP_BYTES or not nbytes or dtype.hasobject:
        return np.empty(shape, dtype=dtype)
    directory = temporary_parent()
    try:
        with tempfile.TemporaryFile(dir=directory, prefix='eels-array-') as fp:
            require_disk(directory, nbytes, '结果映射')
            reserved = False
            if hasattr(os, 'posix_fallocate'):
                try:
                    os.posix_fallocate(fp.fileno(), 0, nbytes)
                    reserved = True
                except OSError as exc:
                    if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
                        raise
            if not reserved:
                zeros = bytes(min(1 << 20, nbytes))
                for offset in range(0, nbytes, len(zeros)):
                    fit_checkpoint()
                    fp.write(zeros[:min(len(zeros), nbytes - offset)])
                fp.flush()
                os.fsync(fp.fileno())
            return np.memmap(fp, dtype=dtype, mode='r+', shape=shape)
    except OSError as exc:
        raise ValueError(f'无法为结果在 {directory} 预留/映射 {nbytes / 2**30:.2f} GiB 临时空间；'
                         f'请检查磁盘空间/权限，或设置 TMPDIR 到可写磁盘后重新启动。({exc})') from exc


def tile_shape(shape):
    """Prefer contiguous trailing spans; even an enormous last axis is split."""
    budget = TILE_VALUES
    steps = []
    for size in reversed(shape):
        step = max(1, min(size, budget))
        steps.append(step)
        budget //= step
    return tuple(reversed(steps))


def tiles(shape, steps=None):
    """Basic slices only: preserve dimensions, strides and mapped input storage."""
    steps = steps or tile_shape(shape)
    grid = tuple((n + s - 1) // s for n, s in zip(shape, steps))
    for index in np.ndindex(grid):
        fit_checkpoint()
        yield tuple(slice(i * s, min((i + 1) * s, n)) for i, s, n in zip(index, steps, shape))


def copy_output(array, dtype):
    out = empty_output(array.shape, dtype)
    np.copyto(out, array, casting='unsafe')  # strided iterator casts directly into out
    return out


def full_output(shape, value, dtype=np.float64):
    out = empty_output(shape, dtype)
    out.fill(value)
    return out


def has_finite(array):
    return any(np.isfinite(array[k]).any() for k in tiles(array.shape))


def check_dense_work(nbytes, label):
    """Known non-streamable allocation, e.g. LAPACK SVD. Best effort on Linux;
    not an admission guarantee (other processes may allocate concurrently).
    """
    if nbytes < MAP_BYTES or not sys.platform.startswith('linux'):
        return
    limits = []
    try:
        meminfo = Path('/proc/meminfo').read_text().splitlines()
        limits.extend(int(s.split()[1]) * 1024 for s in meminfo if s.startswith('MemAvailable:'))
        # Effective cgroup v2 limits can live on an ancestor of this process.
        root = Path('/sys/fs/cgroup')
        group = next((s[3:] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::')), '')
        directory = root / group.lstrip('/')
        while directory == root or directory.is_relative_to(root):
            maximum = directory / 'memory.max'
            if maximum.is_file() and (cap := maximum.read_text().strip()) != 'max':
                limits.append(int(cap) - int((directory / 'memory.current').read_text()))
            if directory == root:
                break
            directory = directory.parent
    except (OSError, ValueError):
        pass
    if limits and nbytes > min(limits):
        raise ValueError(f'{label} 预计需要约 {nbytes / 2**30:.2f} GiB 工作内存，可用约 '
                         f'{max(0, min(limits)) / 2**30:.2f} GiB。请先 Pooling 或选择较小输入；未自动降采样或更换算法。')


def float64_input(array):
    return array if array.dtype == np.float64 else copy_output(array, np.float64)


def alignment_output_dtype(array):
    """Keep float32 storage only for float32 input; otherwise use float64 as before."""
    return np.float32 if array.dtype.type is np.float32 else np.float64


def reduction_tiles(shape, axes, steps):
    keep = [i for i in range(len(shape)) if i not in axes]
    for src in tiles(shape, steps):
        dst = tuple(src[i] for i in keep) or Ellipsis  # writeable 0D view for scalar output
        yield src, dst, all(src[i].start == 0 for i in axes), all(src[i].stop == shape[i] for i in axes)


def reduce_array(array, axes, mode='mean_valid'):
    """Float64 named-axis reductions. Accumulate actual counts, never tile means.

    mean_valid/sum_valid exclude all nonfinite input; nanmean excludes only
    NaNs; display_mean retains the legacy nansum / finite-count preview.
    strict_common is a plain sum including all NaNs/infinities.
    """
    a = np.asarray(array)
    axes = tuple(i + a.ndim if i < 0 else i for i in axes)
    if len(set(axes)) != len(axes) or not all(0 <= i < a.ndim for i in axes):
        raise ValueError('Invalid reduction axes')
    if not axes:
        return copy_output(a, np.float64)
    shape = tuple(n for i, n in enumerate(a.shape) if i not in axes)
    out = empty_output(shape)
    if not a.size:
        out.fill(0 if mode == 'strict_common' else np.nan)
        return out
    steps = tile_shape(a.shape)
    split = any(steps[i] < a.shape[i] for i in axes)
    integer = a.dtype.kind in 'biu'
    full_count = math.prod(a.shape[i] for i in axes)
    counts = empty_output(shape, np.intp) if split and not integer and mode != 'strict_common' else None
    for src, dst, first, last in reduction_tiles(a.shape, axes, steps):
        part = a[src]
        if part.dtype.kind == 'f' and part.dtype.itemsize > 8:
            part = part.astype(np.float64)
        target = out[dst]
        valid = True
        if mode != 'strict_common' and not integer:
            mask = ~np.isnan(part) if mode == 'nanmean' else np.isfinite(part)
            if not mask.all():
                valid = mask
        if valid is True:
            count = full_count if integer else math.prod(part.shape[i] for i in axes)
        else:
            count = valid.sum(axis=axes)
            if mode == 'display_mean':
                valid = ~np.isnan(part)
        if first:
            np.sum(part, axis=axes, dtype=np.float64, where=valid, out=target)
        else:
            target += np.sum(part, axis=axes, dtype=np.float64, where=valid)
        if mode == 'strict_common':
            continue
        if counts is not None:
            if first:
                counts[dst] = count
            else:
                counts[dst] += count
            count = counts[dst]
        if last:
            if mode != 'sum_valid':
                np.divide(target, count, out=target, where=count != 0)
            np.copyto(target, np.nan, where=count == 0)
    return out
