"""Railway design entry: TSP cycle + greedy shortcut chords for a 2-edge-connected
low-detour core, then greedily attached dead-end population branches."""
import json, math, sys, itertools
import numpy as np
import networkx as nx
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse.csgraph import shortest_path

# tuning
DETOUR_TARGET = 1.28
DETOUR_PRUNE = 1.30
PEOPLE_TARGET = 0.82
COVER_MARGIN = 0.02  # conservative radius (km) below 1.0

def tsp_cycle(P):
    n = len(P)
    best = None
    starts = list(range(n))
    for s in starts:
        rem = set(range(n)) - {s}
        t = [s]; cur = s
        while rem:
            nxt = min(rem, key=lambda j: (float(np.hypot(*(P[cur] - P[j]))), j))
            rem.remove(nxt); t.append(nxt); cur = nxt
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    a, b, c, d = t[i], t[i + 1], t[j], t[(j + 1) % n]
                    dab = float(np.hypot(*(P[a] - P[b])))
                    dcd = float(np.hypot(*(P[c] - P[d])))
                    dac = float(np.hypot(*(P[a] - P[c])))
                    dbd = float(np.hypot(*(P[b] - P[d])))
                    if dab + dcd > dac + dbd + 1e-9:
                        t[i + 1:j + 1] = reversed(t[i + 1:j + 1]); improved = True
        L = sum(float(np.hypot(*(P[t[i]] - P[t[(i + 1) % n]]))) for i in range(n))
        if best is None or L < best[0] - 1e-9:
            best = (L, t)
    return best[1]

def allpairs_detour(P, edges, mask, E):
    n = len(P)
    A = np.full((n, n), np.inf); np.fill_diagonal(A, 0.0)
    for a, b, w in edges:
        if w < A[a, b]:
            A[a, b] = A[b, a] = w
    D = shortest_path(A, directed=False)
    return float(np.mean(D[mask] / E[mask]))

def build_core(P):
    n = len(P)
    tour = tsp_cycle(P)
    edges = []
    eset = set()
    for i in range(n):
        a, b = tour[i], tour[(i + 1) % n]
        key = (min(a, b), max(a, b))
        if key not in eset:
            eset.add(key)
            edges.append((a, b, float(np.hypot(*(P[a] - P[b])))))
    E = cdist(P, P); mask = ~np.eye(n, dtype=bool)
    det = allpairs_detour(P, edges, mask, E)
    # candidate chords: Delaunay edges first, then all pairs
    cand = set()
    try:
        tri = Delaunay(P)
        for s in tri.simplices:
            for a, b in itertools.combinations(s, 2):
                key = (min(int(a), int(b)), max(int(a), int(b)))
                if key not in eset:
                    cand.add(key)
    except Exception:
        pass
    allcand = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in eset]
    cand = sorted(cand)
    target = DETOUR_TARGET
    while det > target:
        A = np.full((n, n), np.inf); np.fill_diagonal(A, 0.0)
        for a, b, w in edges:
            if w < A[a, b]:
                A[a, b] = A[b, a] = w
        D = shortest_path(A, directed=False)
        best = None
        # consider candidates, then all pairs if needed
        for pool in (cand, allcand):
            for a, b in pool:
                if (min(a, b), max(a, b)) in eset:
                    continue
                w = float(E[a, b])
                if w <= 1e-12:
                    continue
                nd = np.minimum(D, np.minimum(D[:, a][:, None] + w + D[b, :][None, :],
                                             D[:, b][:, None] + w + D[a, :][None, :]))
                newdet = float(np.mean(nd[mask] / E[mask]))
                gain = (det - newdet) / w
                if best is None or gain > best[0] + 1e-15:
                    best = (gain, newdet, a, b, w)
            if best is not None and best[0] > 1e-12:
                break
        if best is None or best[0] <= 1e-12:
            break
        _, det, a, b, w = best
        eset.add((min(a, b), max(a, b)))
        edges.append((a, b, w))
    # prune redundant edges while preserving 2-edge-connectivity and detour limit
    def is_2ec(ed):
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from((x, y) for x, y, _ in ed)
        if not nx.is_connected(G):
            return False
        return len(list(nx.bridges(G))) == 0
    improved = True
    while improved:
        improved = False
        order = sorted(range(len(edges)), key=lambda i: (-edges[i][2], edges[i][0], edges[i][1]))
        for idx in order:
            cand = edges[:idx] + edges[idx + 1:]
            if not is_2ec(cand):
                continue
            dd = allpairs_detour(P, cand, mask, E)
            if dd <= DETOUR_PRUNE:
                edges = cand; det = dd; improved = True; break
    return edges

def seg_dist2(X, p, q):
    """Distance from each row of X[:, :2] to segment p-q."""
    p = np.asarray(p, float); q = np.asarray(q, float)
    v = q - p
    L2 = float(np.dot(v, v))
    if L2 < 1e-12:
        return np.hypot(X[:, 0] - p[0], X[:, 1] - p[1])
    t = np.clip(((X[:, 0] - p[0]) * v[0] + (X[:, 1] - p[1]) * v[1]) / L2, 0.0, 1.0)
    px = p[0] + t * v[0]; py = p[1] + t * v[1]
    return np.hypot(X[:, 0] - px, X[:, 1] - py)

def cover_branches(nodes, edges, P, X, target, topn=110, ratio_floor=0.5):
    xy = X[:, :2]; w = X[:, 2]
    total = float(w.sum())
    covered = np.zeros(len(X), dtype=bool)
    R = 1.0 - COVER_MARGIN
    def seg_near_idx(p, q):
        p = np.asarray(p, float); q = np.asarray(q, float)
        xmin, xmax = min(p[0], q[0]) - 1.1, max(p[0], q[0]) + 1.1
        ymin, ymax = min(p[1], q[1]) - 1.1, max(p[1], q[1]) + 1.1
        idx = np.where((xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) &
                       (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax) & (~covered))[0]
        if len(idx) == 0:
            return idx
        return idx[seg_dist2(X[idx], p, q) <= R]
    def mark_seg(p, q):
        idx = seg_near_idx(p, q)
        if len(idx):
            covered[idx] = True
    for a, b in edges:
        mark_seg(nodes[a], nodes[b])
    def build_samples():
        pts = []; eidx = []; tpar = []
        for k, (a, b) in enumerate(edges):
            p = np.array(nodes[a], float); q = np.array(nodes[b], float)
            d = float(np.hypot(*(q - p)))
            m = max(2, int(d / 0.5) + 1)
            ts = np.linspace(0.0, 1.0, m)
            pts.append(p[None, :] + (q - p)[None, :] * ts[:, None])
            eidx.extend([k] * m)
            tpar.extend(ts.tolist())
        return cKDTree(np.vstack(pts)), eidx, tpar
    it = 0
    while True:
        frac = float(w[covered].sum() / total)
        if frac >= target or it > 2000:
            break
        it += 1
        tree, eidx, tpar = build_samples()
        unc = np.where(~covered)[0]
        if len(unc) == 0:
            break
        dd, nn = tree.query(xy[unc])
        order = np.argsort(-w[unc], kind="stable")
        cand = set(unc[order[:topn]].tolist())
        ratio = w[unc] / np.maximum(dd, ratio_floor)
        cand.update(unc[np.argsort(-ratio, kind="stable")[:topn]].tolist())
        cand = sorted(cand)
        best = None
        for j in cand:
            ddj, nnj = tree.query(xy[j])
            k = eidx[int(nnj)]; t = tpar[int(nnj)]
            a, b = edges[k]
            pa = np.array(nodes[a], float); pb = np.array(nodes[b], float)
            proj = pa + (pb - pa) * t
            d = float(np.hypot(*(xy[j] - proj)))
            gain = float(w[seg_near_idx(proj, xy[j])].sum())
            val = gain / max(d, 0.5)
            if best is None or val > best[0] + 1e-12:
                best = (val, j, k, t, proj)
        if best is None:
            break
        _, j, k, t, proj = best
        a, b = edges[k]
        if t <= 1e-6:
            attach = a
        elif t >= 1.0 - 1e-6:
            attach = b
        else:
            attach = len(nodes)
            nodes.append([float(proj[0]), float(proj[1])])
            edges[k] = (a, attach)
            edges.append((attach, b))
        newi = len(nodes)
        nodes.append([float(xy[j, 0]), float(xy[j, 1])])
        edges.append((attach, newi))
        mark_seg(nodes[attach], nodes[newi])
    return edges

def main():
    city = json.load(open(sys.argv[1]))
    P = np.array(city["peaks"], float)
    X = np.array(city["people"], float)
    n = len(P)
    core = build_core(P)
    nodes = [[float(p[0]), float(p[1])] for p in P]
    edges = [(int(a), int(b)) for a, b, w in core]
    edges = cover_branches(nodes, edges, P, X, PEOPLE_TARGET)
    links = [[int(a), int(b)] for a, b in edges]
    out = {"nodes": nodes, "links": links, "peaks": list(range(n))}
    json.dump(out, open(sys.argv[2], "w"))

if __name__ == "__main__":
    main()
