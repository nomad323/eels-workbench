"""Offline ZLP compute + render benchmark. Run each revision in a fresh process."""
import time

import numpy as np

from workbench.blocks.geometry_blocks import _compute_zlp_align, _render_zlp_align
from workbench.block_spec import BLOCK_REGISTRY
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket


def main():
    rng = np.random.default_rng(814)
    shape = (96, 64, 1024)
    a = np.empty(shape)
    e = np.arange(shape[-1])
    for plane in a:  # do not let synthetic input creation dominate peak RSS
        peak = rng.uniform(142., 158., (shape[1], 1))
        plane[:] = 3. + 1500. * np.exp(-0.5 * ((e - peak) / 2.8) ** 2) + rng.random(plane.shape)
    a[::8, ::9, 60] = np.nan
    pkt = DataPacket(sample_id='bench', data=a, axes=['z', 'q', 'E'], coords={'E': AxisCoord(.2, -30., 'eV')})
    params = BLOCK_REGISTRY['zlp_energy_align'].default_params()
    start = time.perf_counter()
    result = _compute_zlp_align(pkt, params, {})
    computed = time.perf_counter()
    _render_zlp_align(result, params, {})
    rendered = time.perf_counter()
    _render_zlp_align(result, {**params, 'zoom_halfwidth': 8.}, {})
    end = time.perf_counter()
    print(f'shape={shape} compute={computed-start:.3f}s render={rendered-computed:.3f}s '
          f'zoom={end-rendered:.3f}s valid={np.mean(result.meta["zlp_valid"]):.3f}')
    try:
        import resource
        import sys
        if sys.platform.startswith('linux'):
            print(f'process peak RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB')
    except ImportError:  # Windows can still report timings
        pass


if __name__ == '__main__':
    main()
