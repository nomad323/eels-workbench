"""Locate a finite elastic band on a position's q-pooled spectrum (or single E trace).

The moving-band location is obtained with a translated reference template, not
by subtracting the two brightest-channel indices. Padding is for scoring only.
"""
import numpy as np


def _above_background(trace, lo, hi, cfg):
    """Robust prominence gate when a separate, measured background exists."""
    inside = trace[max(0,lo):min(len(trace),hi)]
    core = inside[np.isfinite(inside)]
    if len(core) < cfg['ncc']['min_channels']:
        return False
    # A one-sided falling tail starting at the first measured bin can have a
    # deceptively high normalized score. A ZLP must have two observed flanks;
    # the flanks need not be adjacent or form a continuous peak.
    peak = core.max()
    lower = np.flatnonzero(core < peak)
    if len(lower) < 2 or not np.any(core[lower[0]:lower[-1]] == peak):
        return False
    bg = np.r_[trace[:max(0,lo)], trace[min(len(trace),hi):]]
    bg = bg[np.isfinite(bg)]
    if len(bg) < max(len(core), cfg['ncc']['min_channels']):
        return True  # short/disconnected records: rely on template evidence
    median = np.median(bg)
    sigma = 1.4826*np.median(np.abs(bg-median))
    return core.max()-median > cfg['detection_snr']*sigma


def template(trace, cfg):
    good = np.isfinite(trace)
    if good.sum() < cfg['ncc']['min_channels']:
        return None
    vals = trace[good]
    baseline = np.median(vals)
    if vals.max() <= baseline:
        return None
    # A tiny symmetric binomial kernel is for envelope detection ONLY. Missing
    # bins do not become samples in the template or contribute to any NCC.
    pulse = np.where(good, trace-baseline, 0.)
    kernel = np.array([.25, .5, .25])
    envelope = np.convolve(pulse, kernel, 'same')
    n = len(trace)
    seed, radius = cfg['center'], cfg['band_floor']
    a, b = max(0, seed-radius), min(n, seed+radius+1)
    near = a + int(np.argmax(envelope[a:b]))
    if cfg['manual_center']:
        peak = seed if cfg['width'] > 0 else near
    else:
        peak = near if envelope[near] >= cfg['band_fraction']*envelope.max() else int(envelope.argmax())
    if cfg['width'] > 0:
        width = cfg['width']
    else:
        # Follow the selected lobe down both flanks, then retain at least the
        # configured context for split/multilobed ZLPs and local q dispersion.
        outside = envelope <= cfg['band_fraction'] * envelope[peak]
        left, right = np.flatnonzero(outside[:peak]), np.flatnonzero(outside[peak+1:])
        width = max(radius, peak-(left[-1] if left.size else 0), (right[0]+1 if right.size else n-1-peak))
    lo, hi = max(0, peak-width), min(n, peak+width+1)
    if hi-lo < cfg['ncc']['min_channels'] or not _above_background(trace,lo,hi,cfg):
        return None
    return int(lo), int(hi)


def locate(ref, moving, origin, cfg):
    """One masked sliding NCC per position, independent of the number of q rows.

    Require support *of the reference band*, not a fraction of the entire E
    detector. Reject separated tied templates, including at the cap guard.
    """
    n, w = len(moving), len(ref)
    radius = min(n, cfg['ncc']['limit'] + 1)
    # `starts` are physical window origins (can be negative for a partial ZLP).
    lo, hi = max(-w+1, origin-radius), min(n-1, origin+radius)
    starts = np.arange(lo, hi+1)
    region = np.pad(moving[max(0,lo):min(n,hi+w)], (max(0,-lo), max(0,hi+w-n)), constant_values=np.nan)
    a, b = np.isfinite(ref), np.isfinite(region)
    if not (a.any() and b.any()):
        return None
    x = np.where(a,ref-np.median(ref[a]),0.)
    y = np.where(b,region-np.median(region[b]),0.)
    a, b = a.astype(float), b.astype(float)
    def dot(m,r):
        return np.correlate(m,r,'valid')
    count = dot(b,a)
    size = np.maximum(count,1.)
    sx, sy = dot(b,x), dot(y,a)
    vx = np.maximum(0.,dot(b,x*x)-sx*sx/size)
    vy = np.maximum(0.,dot(y*y,a)-sy*sy/size)
    norm = np.sqrt(vx*vy)
    # A patch covering only a flat tail cannot locate an elastic feature.
    ok = ((count >= max(cfg['ncc']['min_channels'], cfg['locator_overlap']*a.sum())) &
          (vx > 1e-12*np.dot(x,x)) & (vy > 1e-12*np.dot(y,y)) & (norm > 0))
    score = np.divide(dot(y,x)-sx*sy/size, norm, out=np.full(len(starts), -np.inf), where=ok)
    best = score.max()
    if not np.isfinite(best) or best < cfg['ncc']['min_ncc']:
        return None
    ties = np.flatnonzero(score >= best-1e-12)
    if ties[-1]-ties[0] > 1:
        return None
    start = int(starts[ties[0]])
    return start if _above_background(moving,start,start+w,cfg) else None


def crop(a, start, width):
    """Same nominal band length on both grids; never wrap negative slices."""
    n = a.shape[-1]
    if 0 <= start and start+width <= n:
        return a[...,start:start+width]
    out = np.full(a.shape[:-1]+(width,),np.nan)
    lo, hi = max(0,-start), min(width,n-start)
    if lo < hi:
        out[...,lo:hi] = a[...,start+lo:start+hi]
    return out
