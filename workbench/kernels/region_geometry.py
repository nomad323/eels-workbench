"""2-D pixel geometry for partitions. Normalized editor coordinates span pixel edges."""
import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from matplotlib.path import Path


def connected_regions(score, valid, k):
    """Geodesic Voronoi cells on a four-neighbour graph. Seed every valid island."""
    islands, n = ndimage.label(valid)
    if n > k or valid.sum() < k:
        raise ValueError('有效像素不足或独立岛多于分区数；请调整分区数或取消联通')
    groups = [np.flatnonzero(islands.ravel() == i) for i in range(1, n+1)]
    quotas = np.ones(n, int)
    for _ in range(k-n):
        quotas[np.argmax([len(g)/q if len(g)>q else 0 for g,q in zip(groups, quotas)])] += 1
    seeds = []
    for g, q in zip(groups, quotas):
        ordered = g[np.argsort(score.ravel()[g], kind='stable')]
        seeds.extend(ordered[((np.arange(q)+.5)*len(g)/q).astype(int)])
    seeds = np.asarray(sorted(seeds, key=lambda i: (score.flat[i], i)))
    grid = np.arange(valid.size).reshape(valid.shape)
    left, right = [], []
    for a,b in [(grid[:-1],grid[1:]), (grid[:,:-1],grid[:,1:])]:
        keep = valid.ravel()[a] & valid.ravel()[b]
        left.append(a[keep]); right.append(b[keep])
    a,b = np.concatenate(left),np.concatenate(right)
    scale = np.std(score[valid]) or 1.
    weight = 1 + np.abs(score.ravel()[a] - score.ravel()[b])/scale
    # No graph vertex or shortest-path workspace for unmeasured pixels.
    pixels = np.flatnonzero(valid)
    ids = np.full(valid.size,-1,int)
    ids[pixels] = np.arange(len(pixels))
    graph = csr_matrix((weight,(ids[a],ids[b])), shape=(len(pixels),len(pixels)))
    _, _, source = dijkstra(graph, directed=False, indices=ids[seeds], min_only=True, return_predecessors=True)
    labels = np.full(valid.shape,-1,int)
    for i,s in enumerate(ids[seeds]):
        labels.ravel()[pixels[source == s]] = i
    return labels


def band_cuts(score, valid, k):
    """Greedy least-squares change points along columns, weighted by measured pixels."""
    n = valid.sum(axis=0); m = len(n)
    if np.count_nonzero(n) < k:
        raise ValueError('所选方向有效扫描线少于分区数')
    count = np.r_[0,np.cumsum(n)]; total = np.r_[0,np.cumsum(np.where(valid,score,0).sum(axis=0))]
    edges = [0,m]
    while len(edges) <= k:
        best = None
        for lo,hi in zip(edges,edges[1:]):
            for pos in range(lo+1,hi):
                a,b = count[pos]-count[lo],count[hi]-count[pos]
                if not a or not b: continue
                delta = (total[pos]-total[lo])/a - (total[hi]-total[pos])/b
                candidate = (delta**2*a*b/(a+b), min(a,b), -pos)
                if best is None or candidate > best: best = candidate
        edges = sorted([*edges,-best[2]])
    return [v/m for v in edges[1:-1]]


def assign_regions(score, valid, base, k, params):
    manual = params['method'] == 'manual'; connected = params.get('connected', True)
    cuts = []
    if params.get('one_direction'):
        vertical = params.get('direction','horizontal') == 'vertical'
        v,s = (valid.T,score.T) if vertical else (valid,score)
        cuts = params.get('cuts',[]) if manual else []
        if not cuts:
            cuts = band_cuts(np.zeros_like(s) if manual else s, v, k)
        cuts = np.asarray(cuts,float)
        if cuts.shape != (k-1,) or not np.all(np.diff(np.r_[0.,cuts,1.]) > 0):
            raise ValueError('直线边界数量或顺序无效，请重置边界')
        stripes = np.searchsorted(cuts,(np.arange(v.shape[1])+.5)/v.shape[1],side='right')
        labels = np.where(v,stripes,-1)
        if vertical: labels = labels.T
    elif manual:
        polys = params.get('polygons',[])
        if len(polys) != k-1:
            raise ValueError(f'请在原图上画出 {k-1} 个区域，剩余有效位置为最后一区')
        yy,xx = np.nonzero(valid)
        centers = np.column_stack(((xx+.5)/valid.shape[1],(yy+.5)/valid.shape[0]))
        labels = np.where(valid,k-1,-1)
        for i,poly in enumerate(polys):
            xy = np.asarray(poly,float)
            if xy.ndim != 2 or xy.shape[1] != 2 or len(xy)<3 or not ((xy>=0)&(xy<=1)).all():
                raise ValueError('手绘区域须含至少三个有效顶点')
            inside = Path(xy).contains_points(centers)
            if (labels[yy[inside],xx[inside]] != k-1).any():
                raise ValueError('手绘区域重叠，请重画')
            labels[yy[inside],xx[inside]] = i
    elif connected:
        labels = connected_regions(score, valid, k)
    else:
        labels = np.where(valid,base,-1)
    if manual or params.get('one_direction'):
        for i in range(k):
            n = ndimage.label(labels==i)[1]
            if not n or (connected and n>1):
                raise ValueError('边界产生空区或不连通区域，请调整边界、方向或取消联通')
    return labels, list(cuts)
