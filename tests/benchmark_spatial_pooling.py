"""Offline, real engine ingest → default Pooling → 2×2 → state. Synthetic NPY only.

Linux: TMPDIR=/var/tmp OPENBLAS_NUM_THREADS=1 .venv/bin/python -m \
    tests.benchmark_spatial_pooling [--reported-shape --heap-margin-mib 512]
Use a disk-backed TMPDIR with room for the source, both outputs and rollback.
"""
import argparse
import json
from pathlib import Path
import resource
import tempfile
import time
import tracemalloc

import numpy as np

from workbench.blocks import load_builtin_blocks
from workbench.engine import WorkbenchEngine
from workbench.kernels.npy_io import PairedAcquisitionItem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reported-shape', action='store_true')
    parser.add_argument('--heap-margin-mib', type=int, default=0)
    args = parser.parse_args()
    shape = (40, 100, 130, 1028) if args.reported_shape else (8, 20, 65, 1028)
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        source, companion = folder / 'synthetic.npy', folder / 'synthetic-haadf.npy'
        data = np.lib.format.open_memmap(source, mode='w+', dtype=np.float32, shape=shape)
        # Unwritten areas of a new, extended file on Linux are zero. Non-uniform
        # counts and one missing channel exercise sum/support on a real mmap.
        data[:2, :2, 0, 0] = [[1., 2.], [3., 4.]]
        data[1, 0, -1, -1] = np.inf
        del data
        np.save(companion, np.ones(shape[:2], dtype=np.uint16))
        load_builtin_blocks()
        engine = WorkbenchEngine(folder)
        root = engine.add_root_block(item=PairedAcquisitionItem('synth', 'Acquire', '0', 'EELS Image', source, haadf_path=companion))
        engine.serialize_state()
        if args.heap_margin_mib:
            # Cap private data growth, NOT virtual address space: disk mappings
            # still need addresses. Fail with MemoryError, not the system killer.
            line = next(s for s in Path('/proc/self/status').read_text().splitlines() if s.startswith('VmData:'))
            limit = int(line.split()[1]) * 1024 + args.heap_margin_mib * 2**20
            soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            resource.setrlimit(resource.RLIMIT_DATA, (min(soft, limit) if soft >= 0 else limit, hard))
        tracemalloc.start()
        times = []
        start = time.monotonic()
        pool = engine.add_child_block(root.node_id, 'spatial_pooling')
        def check(expected, value, signal):
            pkt = engine.cached_packets[pool.node_id]
            assert pkt.data.shape == expected and pkt.data.dtype == np.float64
            assert pkt.data[0, 0, 0, 0] == value and pkt.haadf[0, 0] == signal
            assert any('NaN' in w for w in pkt.warnings)
            state = engine.serialize_state()['nodes'][-1]
            assert state['shape'] == list(expected) and state['figures'][0]['slot_id'] == 'spatial_image'
        check(shape, 1., 1.)
        assert np.isnan(engine.cached_packets[pool.node_id].data[1, 0, -1, -1])
        times.append(time.monotonic() - start)
        start = time.monotonic()
        engine.update_node_params(pool.node_id, {'x_factor': 2, 'y_factor': 2})
        check((shape[0] // 2, shape[1] // 2, *shape[2:]), 10., 4.)
        assert np.isnan(engine.cached_packets[pool.node_id].data[0, 0, -1, -1])
        assert np.isposinf(engine.cached_packets[root.node_id].data[1, 0, -1, -1])
        times.append(time.monotonic() - start)
        print(json.dumps(dict(shape=shape, default_s=times[0], update_2x2_s=times[1],
                              peak_traced_mib=tracemalloc.get_traced_memory()[1] / 2**20,
                              process_maxrss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)))
        engine.clear_session()


if __name__ == '__main__':
    main()
