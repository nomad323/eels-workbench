"""Offline synthetic timing: 1028 E bins, no rendering, uploads or experiment data.
Run with: .venv/bin/python -m tests.benchmark_frame_stack
"""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from workbench.kernels.npy_io import AxisCoord
from workbench.packet import DataPacket
from workbench.scratch_blocks.frame_stack import _stack_packet


def benchmark(halfwidth, q_limit, repetitions, nq, n):
    rng = np.random.default_rng(112)
    ne = 1028
    # Frame 1 moves +1 in x, +2 q channels and +3 E channels (no wrap).
    q = rng.uniform(.3, 1, (n, nq, 1))
    e = np.arange(ne)
    profile = np.exp(-.5*((e-511)/2.7)**2) + .32*np.exp(-.5*((e-519)/1.6)**2)
    ref = (q * profile).astype(np.float32)
    moving = np.full_like(ref, np.nan)
    dq = 2 if q_limit else 0
    moving[1:, dq:, 3:] = ref[:-1, :nq-dq, :-3]
    h = rng.uniform(1, 4, n)
    pkt = DataPacket('benchmark', axes=['t', 'x', 'q', 'E'], data=np.stack([ref, moving]),
                     haadf=np.stack([h, np.r_[np.nan, h[:-1]]]), coords={'E': AxisCoord(.01, -5.11, 'eV')})
    # Keep HAADF integer-only for the matched spectral benchmark; eight random
    # pixels do not provide a stable subpixel guide at the finite frame edge.
    params = dict(refinement_radius=0) if halfwidth is None else dict(max_shift=2, refinement_radius=0, zlp_halfwidth_ch=halfwidth, zlp_max_shift_ch=32, q_max_shift_ch=q_limit)
    times = []
    for i in range(repetitions + 1):
        start = perf_counter()
        out = _stack_packet(pkt, params, {})
        if i:
            times.append(perf_counter() - start)
        np.testing.assert_allclose(out.data[n//2, nq//2, 500:525], 2*ref[n//2, nq//2, 500:525], atol=1e-6)
    print(f'2x{n}x{nq}x{ne} float32, halfwidth={halfwidth}, q_limit={q_limit}, '
          f'median={median(times):.3f}s ({repetitions} timed, one warmup)')


def time_paired_image(directory):
    """Read only the explicitly selected single paired acquisition, no exports."""
    from workbench.blocks.ingest_blocks import _compute_ingest
    from workbench.scratch_blocks.frame_stack import compute
    from workbench.kernels.nan_lines import pretrim_indices
    from workbench.kernels.npy_io import scan_synchronized_directory
    items = scan_synchronized_directory(Path(directory))
    if len(items) != 1 or not items[0].haadf_path:
        raise ValueError('Specify a directory with exactly one paired acquisition')
    p = _compute_ingest(None, {}, {'paired_item':items[0]})
    if p.axes != ['t','y','x','q','E']:
        raise ValueError('This timing/peak diagnostic expects t,y,x,q,E')
    ctx = {}; t = perf_counter(); out = compute(p, {}, ctx); elapsed = perf_counter()-t
    z = out.meta['frame_stack']['zlp_alignment']
    print(f'{p.sample_id} {p.data.shape}: {elapsed:.3f}s, output={out.data.shape}, finite={ctx["output_value_stats"].finite}/{out.data.size}')
    for k in ('valid_per_frame','shared_position_shift_per_frame','overlap_spectra_per_frame',
              'max_abs_sample_shift_ch','reference_band_extent_ch','q_range_per_frame'):
        print(k, z[k])
    # Independent observable on identical measured q/E support. A peak-bin
    # residual is meaningful for an elastic-dominated dataset, not ground truth.
    residual = []
    for y,x in np.ndindex(out.data.shape[:2]):
        src = pretrim_indices(out,dict(y=y,x=x))
        r, a = p.data[0,src['y'],src['x']], out.data[y,x]
        ok = np.isfinite(r) & np.isfinite(a)
        rp, ap = (np.sum(v,0,where=ok,dtype=float) for v in (r,a))
        if rp.max()>0 and ap.max()>0:
            residual.append(abs(int(ap.argmax())-int(rp.argmax())))
    print('q-summed |reference - stack brightest bin| (n, median/p90/max)', len(residual),
          np.percentile(residual,[50,90,100]).tolist() if residual else None)
    print('warnings:',out.warnings)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--q-limit', type=int, default=3)
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--q-channels', type=int, default=512)
    p.add_argument('--positions', type=int, default=8)
    p.add_argument('--paired-dir', help='Time new defaults once on the selected t,y,x,q,E pair instead')
    p.add_argument('--defaults', action='store_true', help='Time current spectral defaults (integer HAADF for this synthetic control)')
    args = p.parse_args()
    if args.paired_dir:
        time_paired_image(args.paired_dir)
    elif args.defaults:
        benchmark(None, 20, args.repetitions, args.q_channels, args.positions)
    else:
        for halfwidth in (16, 516):
            benchmark(halfwidth, args.q_limit, args.repetitions, args.q_channels, args.positions)
