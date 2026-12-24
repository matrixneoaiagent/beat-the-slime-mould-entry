"""Deterministic rail network: 2-edge-connected low-detour peak core + population lane filling."""
import json, math, sys
import numpy as np
import networkx as nx
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

TARGET_DETOUR = 1.30
TARGET_PEOPLE = 0.82
COVER_TOL = 0.995


def seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 < 1e-12:
        return np.hypot(px - ax, py - ay)
    t = np.clip(((px - ax) * vx + (py - ay) * vy) / L2, 0.0, 1.0)
    return np.hypot(px - (ax + t * vx), py - (ay + t * vy))


def bridges_list(n, adj):
    disc = [-1] * n; low = [0] * n; par = [-1] * n
    bridges = set(); timer = 0
    for root in range(n):
        if disc[root] != -1:
            continue
        stack = [(root, 0)]
        disc[root] = low[root] = timer; timer += 1
        while stack:
            u, idx = stack[-1]
            if idx < len(adj[u]):
                v = adj[u][idx]; stack[-1] = (u, idx + 1)
                if v == par[u]:
                    continue
                if disc[v] == -1:
                    par[v] = u; disc[v] = low[v] = timer; timer += 1
                    stack.append((v, 0))
                else:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = par[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        bridges.add((min(u, p), max(u, p)))
    conn = all(d != -1 for d in disc)
    return bridges, conn


def floyd_graph(n, edges):
    W = np.full((n, n), np.inf); np.fill_diagonal(W, 0.0)
    for a, b, w in edges:
        if w < W[a, b]:
            W[a, b] = W[b, a] = w
    D = W
    for k in range(n):
        np.minimum(D, D[:, k][:, None] + D[k, :][None, :], out=D)
    return D


def is_2ec(n, S):
    adj = [[] for _ in range(n)]
    for a, b in S:
        adj[a].append(b); adj[b].append(a)
    br, conn = bridges_list(n, adj)
    return conn and len(br) == 0


def build_core(P):
    n = len(P); Pd = np.array(P, float)
    tri = Delaunay(Pd)
    es = set()
    for t in tri.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            a, b = int(a), int(b)
            if a != b:
                es.add((min(a, b), max(a, b)))
    W = {e: math.dist(P[e[0]], P[e[1]]) for e in es}
    D0 = cdist(Pd, Pd)
    iu = np.triu_indices(n, 1)
    sc = D0[iu]
    C = np.arange(n)

    def metric():
        D = floyd_graph(n, [(a, b, w) for (a, b), w in W.items()])
        return float((D[iu] / sc).mean())

    cur = metric()
    while True:
        G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(W.keys())
        br = set(tuple(sorted(e)) for e in nx.bridges(G))
        cand = [e for e in W if e not in br]
        cand.sort(key=lambda e: -W[e])
        best = None
        for e in cand:
            G2 = G.copy(); G2.remove_edge(*e)
            if any(True for _ in nx.bridges(G2)):
                continue
            newedges = [(a, b, w) for (a, b), w in W.items() if (a, b) != e]
            D = floyd_graph(n, newedges)
            val = float((D[iu] / sc).mean())
            if val <= TARGET_DETOUR:
                score = W[e] / (val - cur + 1e-6)
                if best is None or score > best[0]:
                    best = (score, e, val)
        if best is None:
            break
        _, e, cur = best
        del W[e]

    # Local swap / removal improvement, all peak pairs as candidate links.
    S = dict(W)
    D = floyd_graph(n, [(a, b, w) for (a, b), w in S.items()])
    cur = float((D[iu] / sc).mean())
    allpairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for _pass in range(3):
        improved = False
        order = sorted(list(S.keys()), key=lambda e: -S[e])
        for f in order:
            if f not in S:
                continue
            wf = S[f]
            S2 = dict(S); del S2[f]
            Drem = floyd_graph(n, [(a, b, w) for (a, b), w in S2.items()])
            cands = [(a, b, D0[a, b]) for a, b in allpairs
                     if (a, b) != f and (a, b) not in S2 and D0[a, b] < wf - 1e-9]
            cands.sort(key=lambda x: x[2])
            best = None
            for a, b, we in cands:
                c1 = Drem[:, a][:, None] + we + Drem[b, :][None, :]
                c2 = Drem[:, b][:, None] + we + Drem[a, :][None, :]
                Dnew = np.minimum(Drem, np.minimum(c1, c2))
                detn = float((Dnew[iu] / sc).mean())
                if detn <= TARGET_DETOUR + 1e-9:
                    Snew = dict(S2); Snew[(a, b)] = we
                    if is_2ec(n, Snew):
                        best = ((a, b, we), Snew, Dnew, detn)
                        break
            if best is not None:
                e, S, D, cur = best
                improved = True
                continue
            if is_2ec(n, S2):
                detrem = float((Drem[iu] / sc).mean())
                if detrem <= TARGET_DETOUR + 1e-9:
                    S = S2; D = Drem; cur = detrem; improved = True
        if not improved:
            break
    return [(a, b, S[(a, b)]) for a, b in S]


def build_grid(people):
    X = np.array(people, float)
    ys = np.sort(np.unique(np.round(X[:, 1], 2)))
    rows = []; cur = [ys[0]]
    for v in ys[1:]:
        if v - cur[-1] > 0.25:
            rows.append(np.mean(cur)); cur = [v]
        else:
            cur.append(v)
    rows.append(np.mean(cur)); rows = np.array(rows)
    xs = np.sort(np.unique(np.round(X[:, 0], 2)))
    cols = []; cur = [xs[0]]
    for v in xs[1:]:
        if v - cur[-1] > 0.15:
            cols.append(np.mean(cur)); cur = [v]
        else:
            cur.append(v)
    cols.append(np.mean(cur)); cols = np.array(cols)
    ri = np.argmin(np.abs(X[:, 1:2] - rows[None, :]), axis=1)
    ci = np.argmin(np.abs(X[:, 0:1] - cols[None, :]), axis=1)
    return X, rows, cols, ri, ci


def planarize(segs, peaks):
    S = len(segs)
    splits = [[0.0, 1.0] for _ in range(S)]

    def seg_params(p, q, a, b):
        rx, ry = q[0] - p[0], q[1] - p[1]
        sx, sy = b[0] - a[0], b[1] - a[1]
        den = rx * sy - ry * sx
        qpx, qpy = a[0] - p[0], a[1] - p[1]
        if abs(den) > 1e-12:
            t = (qpx * sy - qpy * sx) / den
            u = (qpx * ry - qpy * rx) / den
            if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
                return t, u
        return None

    for i in range(S):
        p, q, _ = segs[i]
        for j in range(i + 1, S):
            a, b, _ = segs[j]
            res = seg_params(p, q, a, b)
            if res is not None:
                t, u = res
                splits[i].append(min(1.0, max(0.0, t)))
                splits[j].append(min(1.0, max(0.0, u)))
            for Pt in (p, q):
                vx, vy = b[0] - a[0], b[1] - a[1]
                L2 = vx * vx + vy * vy
                if L2 > 1e-16:
                    uu = ((Pt[0] - a[0]) * vx + (Pt[1] - a[1]) * vy) / L2
                    if -1e-9 <= uu <= 1 + 1e-9:
                        uu = min(1.0, max(0.0, uu))
                        cx = a[0] + uu * vx; cy = a[1] + uu * vy
                        if math.hypot(Pt[0] - cx, Pt[1] - cy) < 1e-7:
                            splits[j].append(uu)
            for Pt in (a, b):
                vx, vy = q[0] - p[0], q[1] - p[1]
                L2 = vx * vx + vy * vy
                if L2 > 1e-16:
                    tt = ((Pt[0] - p[0]) * vx + (Pt[1] - p[1]) * vy) / L2
                    if -1e-9 <= tt <= 1 + 1e-9:
                        tt = min(1.0, max(0.0, tt))
                        cx = p[0] + tt * vx; cy = p[1] + tt * vy
                        if math.hypot(Pt[0] - cx, Pt[1] - cy) < 1e-7:
                            splits[i].append(tt)

    nodes = []; key_to_id = {}
    for p in peaks:
        nid = len(nodes); nodes.append([float(p[0]), float(p[1])])
        key_to_id[(round(float(p[0]), 5), round(float(p[1]), 5))] = nid
    peak_nodes = list(range(len(peaks)))
    links = set()
    for i, (p, q, _) in enumerate(segs):
        if math.dist(p, q) < 1e-9:
            continue
        ts = sorted(set(round(t, 9) for t in splits[i]))
        ts2 = []
        for t in ts:
            if not ts2 or t - ts2[-1] > 1e-8:
                ts2.append(t)
        ids = []
        for t in ts2:
            x = p[0] + t * (q[0] - p[0]); y = p[1] + t * (q[1] - p[1])
            found = None
            for nid, (nx_, ny_) in enumerate(nodes):
                if abs(nx_ - x) < 1e-4 and abs(ny_ - y) < 1e-4:
                    found = nid; break
            if found is None:
                key = (round(float(x), 5), round(float(y), 5))
                found = key_to_id.get(key)
                if found is None:
                    found = len(nodes)
                    nodes.append([float(x), float(y)])
                    key_to_id[key] = found
            ids.append(found)
        for u, v in zip(ids, ids[1:]):
            if u != v:
                links.add((min(u, v), max(u, v)))
    return {"nodes": nodes, "links": [list(e) for e in sorted(links)], "peaks": peak_nodes}


def main():
    city = json.load(open(sys.argv[1]))
    P = np.array(city["peaks"], float)
    people = city["people"]
    n = len(P)
    core = build_core(P)
    segs = [(P[a].copy(), P[b].copy(), "core") for a, b, w in core]

    X, rows, cols, ri, ci = build_grid(people)
    cx, cy, pop = X[:, 0], X[:, 1], X[:, 2]
    total = float(pop.sum())
    NR, NC = len(rows), len(cols)
    Ugrid = np.zeros((NR, NC))
    np.add.at(Ugrid, (ri, ci), pop)

    def cover_mask(newsegs):
        m = np.zeros(len(X), bool)
        for a, b, _ in newsegs:
            m |= seg_dist(cx, cy, a[0], a[1], b[0], b[1]) <= COVER_TOL
        return m

    covered = cover_mask(segs)
    sub = np.zeros((NR, NC))
    np.add.at(sub, (ri[covered], ci[covered]), pop[covered])
    Ugrid -= sub

    gx, gy = np.meshgrid(cols, rows)
    flatx, flaty = gx.ravel(), gy.ravel()

    def seg_dnet(segl):
        dmin = np.full(gx.shape, np.inf)
        for a, b, _ in segl:
            dd = seg_dist(flatx, flaty, a[0], a[1], b[0], b[1]).reshape(gx.shape)
            dmin = np.minimum(dmin, dd)
        return dmin

    dnet = seg_dnet(segs)
    while pop[covered].sum() / total < TARGET_PEOPLE:
        Ppre = np.cumsum(np.concatenate([np.zeros((NR, 1)), Ugrid], axis=1), axis=1)
        best = None
        for r in range(NR):
            y0 = rows[r]
            cov_rows = []
            for rr in range(max(0, r - 1), min(NR, r + 2)):
                ddy = abs(rows[rr] - y0)
                if ddy > 1.0:
                    continue
                reach = math.sqrt(max(0.0, 1.0 - ddy * ddy))
                Lidx = np.searchsorted(cols, cols - reach, side="left")
                Ridx = np.searchsorted(cols, cols + reach, side="right") - 1
                cov_rows.append((rr, Lidx, Ridx))
            A = np.zeros(NC); B = np.zeros(NC)
            for rr, Lidx, Ridx in cov_rows:
                A -= Ppre[rr, Lidx]
                B += Ppre[rr, Ridx + 1]
            gain = A[:, None] + B[None, :]
            mask = np.triu(np.ones((NC, NC), bool))
            gain = np.where(mask, gain, -1.0)
            dn = dnet[r]
            minmat = np.full((NC, NC), 1e9)
            for a in range(NC):
                minmat[a, a:] = np.minimum.accumulate(dn[a:])
            cost = (cols[None, :] - cols[:, None]) + minmat
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where((gain > 0) & (cost > 1e-6), gain / cost, -1.0)
            idx = np.unravel_index(np.argmax(ratio), ratio.shape)
            a, b = int(idx[0]), int(idx[1])
            val = float(ratio[idx])
            if best is None or val > best[0]:
                best = (val, r, a, b)
        val, r, a, b = best
        x1, x2, y0 = cols[a], cols[b], rows[r]
        newlane = (np.array([x1, y0]), np.array([x2, y0]), "lane")
        bestd = 1e9; bestq = None
        for aa, bb, _ in segs:
            cand = []
            for pt in (aa, bb):
                t = np.clip((pt[0] - x1) / (x2 - x1) if x2 > x1 else 0.0, 0.0, 1.0)
                cand.append((np.array([x1 + t * (x2 - x1), y0]), pt))
            for pt in (newlane[0], newlane[1]):
                vx, vy = bb[0] - aa[0], bb[1] - aa[1]
                L2 = vx * vx + vy * vy
                t = np.clip(((pt[0] - aa[0]) * vx + (pt[1] - aa[1]) * vy) / L2 if L2 > 1e-12 else 0.0, 0.0, 1.0)
                cand.append((pt, aa + t * np.array([vx, vy])))
            for q1, q2 in cand:
                dd = math.dist(q1, q2)
                if dd < bestd:
                    bestd = dd; bestq = (q1, q2)
        q1, q2 = bestq
        newsegs = [newlane]
        if bestd > 1e-6:
            newsegs.append((q1, q2, "conn"))
        m = cover_mask(newsegs)
        newly = m & ~covered
        covered |= m
        sub = np.zeros((NR, NC))
        np.add.at(sub, (ri[newly], ci[newly]), pop[newly])
        Ugrid -= sub
        segs.extend(newsegs)
        dnet = np.minimum(dnet, seg_dnet(newsegs))

    net = planarize(segs, P)
    json.dump(net, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
