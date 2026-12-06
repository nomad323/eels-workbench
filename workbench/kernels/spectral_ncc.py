"""Masked 1-D normalized cross-correlation for batches of paired spectral windows."""
import numpy as np


# Roundoff in normalized dot products is not evidence for a distinct maximum.
_EPS = 64 * np.finfo(float).eps


def _center(a, mask, count):
    # Subtract an observed value first: a constant floating baseline (even 0.1)
    # has exactly zero variance. Missing entries never enter the mean or dot.
    anchor = np.take_along_axis(a, mask.argmax(axis=1)[:, None], axis=1)
    v = np.subtract(a, anchor, where=mask, out=np.zeros(mask.shape, dtype=np.float64))
    np.subtract(v, (v.sum(axis=1) / np.maximum(count, 1))[:, None], where=mask, out=v)
    return v


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def _corr(a, b):
    denom = np.sqrt(_dot(a, a)) * np.sqrt(_dot(b, b))
    return np.divide(_dot(a, b), denom, out=np.full(a.shape[0], -np.inf), where=denom > 0)


def _fractional(ref, moving, lag, direction, required):
    """Optimize NCC between adjacent integer samples on ONE common measured mask."""
    n = ref.shape[1]
    j = np.arange(n) + lag[:, None]
    k = j + direction
    a = np.take_along_axis(moving, j.clip(0, n - 1), axis=1)
    b = np.take_along_axis(moving, k.clip(0, n - 1), axis=1)
    mask = (j >= 0) & (j < n) & (k >= 0) & (k < n) & np.isfinite(ref) & np.isfinite(a) & np.isfinite(b)
    count = mask.sum(axis=1)
    r, a, b = (_center(s, mask, count) for s in (ref, a, b))
    d = b - a
    # NCC(f) ∝ (p+q*f)/sqrt(aa+2*ad*f+dd*f²), 0 < f < 1.
    # A positive denominator below makes the stationary point a maximum.
    p, q = _dot(r, a), _dot(r, d)
    aa, ad, dd = _dot(a, a), _dot(a, d), _dot(d, d)
    denom = p * dd - q * ad
    f = np.divide(q * aa - p * ad, denom, out=np.zeros_like(p), where=denom > 0)
    inside = (count >= required) & (f > 0) & (f < 1)
    f = np.where(inside, f, 0.)
    score = _corr(r, a + f[:, None] * d)
    # Dropping missing samples alone must not give a fractional lag an advantage.
    improves = score > np.maximum(_corr(r, a), _corr(r, b)) + _EPS
    return lag + direction * f, np.where(inside & improves, score, -np.inf)


def _integer_scores(ref, moving, lags, required):
    """Cheap integer screening, then exact ZNCC on the competitive lag islands.

    For wide windows compute all six linear masked correlations by FFT. For a
    short dense window edge moments are prefix differences; only the dot product
    changes with lag. Ill-conditioned variances always get an exact rescore.
    """
    from scipy.fft import rfft, irfft, next_fast_len
    n = ref.shape[1]
    wide = n >= 128 and len(lags) >= 9  # runtime crossover, not a detector constraint
    dense = np.isfinite(ref).all() and np.isfinite(moving).all()
    scores = np.full((len(lags), len(ref)), -np.inf)
    check = np.ones_like(scores, dtype=bool)
    if wide or dense:
        def prepare(x):
            mask = np.isfinite(x)
            a = _center(x, mask, mask.sum(axis=1))
            scale = np.max(np.abs(a), axis=1, keepdims=True)
            a /= np.where(scale > 0, scale, 1.)
            return mask, a
        rm, r = prepare(ref)
        mm, m = prepare(moving)
        if wide:
            size = next_fast_len(2*n-1, real=True)
            ar, br, cr = [rfft(a, size).conj() for a in (rm, r, r*r)]
            am, bm, cm = [rfft(a, size) for a in (mm, m, m*m)]
            def cross(a, b):
                return irfft(a*b, size)[:, lags % size].T
            count = np.rint(cross(ar, am))
            sx, sy, xx, yy, xy = (cross(a, b) for a, b in
                                   ((br, am), (ar, bm), (cr, am), (ar, cm), (br, bm)))
        else:
            lo, hi = np.maximum(0, -lags), np.minimum(n, n-lags)
            count = (hi-lo)[:, None]
            def prefix(a, start, stop):
                p = np.pad(np.cumsum(a, axis=1), ((0, 0), (1, 0)))
                return (p[:, stop] - p[:, start]).T
            sx, xx = prefix(r, lo, hi), prefix(r*r, lo, hi)
            sy, yy = prefix(m, lo+lags, hi+lags), prefix(m*m, lo+lags, hi+lags)
            xy = np.stack([_dot(r[:, a:b], m[:, a+k:b+k]) for a,b,k in zip(lo,hi,lags)])
        divisor = np.maximum(count, 1)
        vx, vy = xx-sx*sx/divisor, yy-sy*sy/divisor
        # Approximate scores select candidates only. Bound cancellation relative
        # to the centered row scale; never discard an inconclusive candidate.
        error = _EPS * n * (1 + np.log2(n)) / np.maximum(np.minimum(vx, vy), np.finfo(float).eps)
        stable = error < .01
        rough = np.divide(xy-sx*sy/divisor, np.sqrt(np.maximum(vx, 0)*np.maximum(vy, 0)),
                          out=np.zeros_like(xy), where=stable)
        covered = count >= required
        floor = np.max(np.where(covered & stable, rough-error, -np.inf), axis=0)
        check = covered & (~stable | (rough+error >= floor-_EPS))
    for idx, lag in enumerate(lags):
        rows = check[idx]
        if not rows.any():
            continue
        lo, hi = max(0, -lag), min(n, n-lag)
        r, m = ref[rows, lo:hi], moving[rows, lo+lag:hi+lag]
        mask = np.isfinite(r) & np.isfinite(m)
        count = mask.sum(axis=1)
        score = _corr(_center(r, mask, count), _center(m, mask, count))
        scores[idx, rows] = np.where(count >= required[rows], score, -np.inf)
    return scores


def match_windows(ref, moving, *, limit, min_channels, min_overlap, min_ncc, subchannel):
    """Return sample shifts and ZNCCs, NaN for insufficient or ambiguous matches.

    Rows are independent position/q pairs, columns are original equally spaced
    energy bins in the selected window (never pack the finite samples together).
    Both inputs are bounded tiles; no lag-by-spectrum-by-channel allocation.
    """
    ref, moving = np.asarray(ref, dtype=np.float64), np.asarray(moving, dtype=np.float64)
    n = ref.shape[1]
    batch = max(1, 65536 // n)  # bound FFT and variance scratch, even for a large caller tile
    if len(ref) > batch:
        parts = [match_windows(ref[i:i+batch], moving[i:i+batch], limit=limit, min_channels=min_channels,
                               min_overlap=min_overlap, min_ncc=min_ncc, subchannel=subchannel)
                 for i in range(0, len(ref), batch)]
        return tuple(np.concatenate(items) for items in zip(*parts))
    required = np.maximum(min_channels, min_overlap * np.maximum(
        np.isfinite(ref).sum(axis=1), np.isfinite(moving).sum(axis=1)))
    # A guard lag on each side detects maxima heading outside the allowed range;
    # never apply a guard shift. With no cap, only available overlap bounds it.
    physical = max(0, n - int(np.ceil(required.min(initial=n))))
    radius = physical if limit is None else min(limit + 1, physical)
    lags = np.arange(-radius, radius + 1)
    scores = _integer_scores(ref, moving, lags, required)

    best = scores.max(axis=0)
    tied = scores >= best - _EPS
    first = tied.argmax(axis=0)
    span = len(lags) - 1 - tied[::-1].argmax(axis=0) - first
    lag = lags[first]
    shift = lag.astype(float)
    unique = span == 0
    if subchannel:
        for direction in (-1, 1):
            # Two adjacent equal maxima are resolvable only by a better match
            # strictly between them. Separated equal maxima remain ambiguous.
            use = (unique | ((span == 1) & (direction == 1))) & np.isfinite(best) & (best < 1 - _EPS)
            if not use.any():
                continue
            rows = np.flatnonzero(use)
            candidate, score = _fractional(ref[rows], moving[rows], lag[rows], direction, required[rows])
            better = score > best[rows] + _EPS
            idx = rows[better]
            shift[idx], best[idx], unique[idx] = candidate[better], score[better], True
    good = unique & np.isfinite(best) & (best >= min_ncc - _EPS)
    if limit is not None:
        good &= np.abs(shift) <= limit
    return np.where(good, shift, np.nan), np.where(good, np.clip(best, -1, 1), np.nan)
