#!/usr/bin/env python3
"""entry.py -- design a railway from where people live (Beat the slime mould).

Reads city.json {"people": [[x,y,pop],...], "peaks": [[x,y],...]} and writes
network.json {"nodes": [[x,y],...], "links": [[a,b],...], "peaks": [...]}.

Method
------
1. Start from the Gabriel graph of the 50 population peaks (short links,
   direct trips, few cut links).
2. Greedily add spurs from existing nodes to the densest uncovered cells
   (max population gained per km) until the covered population share reaches
   COV_TARGET.
3. Repair cut-off: while the share of bridge track that separates peaks is
   above CUT_TARGET, add the shortest link across the most costly bridge.
4. Repair detour: while the mean peak-to-peak detour is above DET_TARGET,
   add the directly worst pair.
5. Prune: try removing links (longest first) while all three measures stay
   inside their targets.

Deterministic (no randomness, no wall-clock), bounded step counts.
"""
import json, math, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import networkx as nx

COV_TARGET = float(os.environ.get("SM_COV", "0.78"))
DET_TARGET = float(os.environ.get("SM_DET", "1.30"))
CUT_TARGET = float(os.environ.get("SM_CUT", "0.015"))
SPANNER_STRETCH = float(os.environ.get("SM_STRETCH", "2.0"))
MAX_SPURS = int(os.environ.get("SM_SPURS", "160"))
MAX_CUT_FIX = 60
MAX_DET_FIX = 20
DO_PRUNE = os.environ.get("SM_PRUNE", "1") == "1"
STEP = 0.05
CAND_K = int(os.environ.get("SM_K", "80"))
ANCH = int(os.environ.get("SM_ANCH", "4"))


def greedy_spanner_edges(P, stretch):
    """Greedy geometric spanner: consider peak pairs shortest first; add a
    direct link when the current network path is worse than stretch x direct.
    Gives a sparse, low-detour base graph."""
    n = len(P)
    pairs = sorted((math.dist(P[i], P[j]), i, j)
                   for i in range(n) for j in range(i + 1, n))
    G = nx.Graph()
    G.add_nodes_from(range(n))
    edges = []
    for w, i, j in pairs:
        try:
            d = nx.shortest_path_length(G, i, j, weight="w")
        except nx.NetworkXNoPath:
            d = float("inf")
        if d > stretch * w + 1e-9:
            G.add_edge(i, j, w=w)
            edges.append((i, j))
    return edges


# ---------------------------------------------------------------- geometry
def gabriel_edges(P):
    """Gabriel graph on the peaks: edge i-j when no other peak lies inside
    the circle whose diameter is i-j (vectorised, n<=50)."""
    n = len(P)
    dx = P[:, None, 0] - P[None, :, 0]
    dy = P[:, None, 1] - P[None, :, 1]
    D = np.hypot(dx, dy)
    mx = (P[:, None, 0] + P[None, :, 0]) * 0.5
    my = (P[:, None, 1] + P[None, :, 1]) * 0.5
    ddx = mx[:, :, None] - P[None, None, :, 0]
    ddy = my[:, :, None] - P[None, None, :, 1]
    d2 = ddx * ddx + ddy * ddy
    r2 = (D * 0.5) ** 2
    inside = d2 <= (r2 * (1.0 - 1e-12))[:, :, None]
    k = np.arange(n)
    inside &= (k[None, None, :] != k[:, None, None]) & (k[None, None, :] != k[None, :, None])
    bad = inside.any(axis=2)
    return [(i, j) for i in range(n) for j in range(i + 1, n) if not bad[i, j]]


def edge_points(nodes, edges, step=STEP):
    out = []
    for a, b in edges:
        p, q = nodes[a], nodes[b]
        d = float(math.hypot(q[0] - p[0], q[1] - p[1]))
        m = max(2, int(d / step) + 1)
        t = np.linspace(0.0, 1.0, m)[:, None]
        out.append(p + (q - p) * t)
    if not out:
        return np.zeros((0, 2))
    return np.vstack(out)


def coverage(X, nodes, edges):
    pts = edge_points(nodes, edges)
    dist, _ = cKDTree(pts).query(X[:, :2])
    return float(X[dist <= 1.0, 2].sum() / X[:, 2].sum())


def total_length(nodes, edges):
    return float(sum(math.hypot(*(nodes[b] - nodes[a])) for a, b in edges))


def _adj(nodes, edges):
    m = len(nodes)
    rows, cols, vals = [], [], []
    for a, b in edges:
        w = float(math.hypot(*(nodes[b] - nodes[a])))
        rows += [a, b]
        cols += [b, a]
        vals += [w, w]
    return coo_matrix((vals, (rows, cols)), shape=(m, m)).tocsr()


def detour_mean(nodes, edges, terms, P):
    """Mean (network km / straight km) over all pairs of terminal peaks."""
    A = _adj(nodes, edges)
    D = dijkstra(A, directed=False, indices=terms)
    k = len(terms)
    vals = []
    for i in range(k):
        for j in range(i + 1, k):
            d = D[i, terms[j]]
            if not np.isfinite(d):
                return 10.0
            s = math.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])
            vals.append(d / s)
    return float(np.mean(vals))


def cut_structure(nodes, edges, terms):
    """Return (cut_off_share, bridges_info, T, comp).
    bridges_info: list of (comp_u, comp_v, node_u, node_v, km, contribution_km)."""
    G = nx.Graph()
    G.add_nodes_from(range(len(nodes)))
    for a, b in edges:
        G.add_edge(a, b, km=float(math.hypot(*(nodes[b] - nodes[a]))))
    length = sum(d["km"] for _, _, d in G.edges(data=True))
    bridges = list(nx.bridges(G))
    H = G.copy()
    H.remove_edges_from(bridges)
    comp = {}
    for i, c in enumerate(nx.connected_components(H)):
        for u in c:
            comp[u] = i
    T = nx.Graph()
    held = {}
    for u in terms:
        held[comp[u]] = held.get(comp[u], 0) + 1
    emap = {}
    for u, v in bridges:
        cu, cv = comp[u], comp[v]
        km = G[u][v]["km"]
        T.add_edge(cu, cv, km=km)
        emap[(min(cu, cv), max(cu, cv))] = (u, v, km)
    info = []
    low = 0.0
    for c in nx.connected_components(T):
        root = next(iter(c))
        total = sum(held.get(x, 0) for x in c)
        par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
        below = {}
        for u in nx.dfs_postorder_nodes(T, root):
            below[u] = below.get(u, 0) + held.get(u, 0)
            if u in par:
                p = par[u]
                below[p] = below.get(p, 0) + below[u]
                contrib = T[u][p]["km"] if 0 < below[u] < total else 0.0
                if contrib:
                    low += contrib
                uu, vv, km = emap[(min(u, p), max(u, p))]
                info.append((u, p, uu, vv, km, contrib))
    return (low / max(length, 1e-9), info, T, comp)


def repair_cut(nodes, edges, terms):
    """Add links across costly bridges until the cut share is small.

    For the most costly bridge, look at the nearest node pairs crossing the
    cut (excluding links that already exist), estimate how many bridge km a
    new link would turn into cycles, and pick the best saving per km."""
    existing = set()
    for a, b in edges:
        existing.add((min(a, b), max(a, b)))
    for _ in range(MAX_CUT_FIX):
        cut, info, T, comp = cut_structure(nodes, edges, terms)
        if cut <= CUT_TARGET:
            return cut
        worst = max(info, key=lambda t: t[5])
        if worst[5] <= 0:
            return cut
        cu, cv = worst[0], worst[1]
        T2 = T.copy()
        T2.remove_edge(cu, cv)
        side_a = set(nx.node_connected_component(T2, cu))
        A = [i for i in range(len(nodes)) if comp[i] in side_a]
        B = [i for i in range(len(nodes)) if comp[i] not in side_a]
        if not A or not B:
            return cut
        contrib = {}
        for (u, p, uu, vv, km, c) in info:
            contrib[(min(u, p), max(u, p))] = c
        PA, PB = nodes[A], nodes[B]
        d2 = ((PA[:, None, 0] - PB[None, :, 0]) ** 2 + (PA[:, None, 1] - PB[None, :, 1]) ** 2)
        flat = np.argsort(d2.ravel(), kind="stable")[:400]
        best = None
        tried = 0
        for kk in flat:
            ia, ib = divmod(int(kk), len(B))
            a, b = A[ia], B[ib]
            if (min(a, b), max(a, b)) in existing:
                continue
            L = math.sqrt(float(d2[ia, ib]))
            if L < 1e-6:
                continue
            path = nx.shortest_path(T, comp[a], comp[b])
            saved = 0.0
            for x, y in zip(path[:-1], path[1:]):
                saved += contrib.get((min(x, y), max(x, y)), 0.0)
            sc = saved / L
            if best is None or sc > best[0]:
                best = (sc, a, b)
            tried += 1
            if tried >= 60:
                break
        if best is None:
            return cut
        _, a, b = best
        edges.append((a, b))
        existing.add((min(a, b), max(a, b)))
        if best[0] <= 0:
            return cut
    return cut


def repair_detour(nodes, edges, terms, P):
    for _ in range(MAX_DET_FIX):
        det = detour_mean(nodes, edges, terms, P)
        if det <= DET_TARGET:
            return det
        A = _adj(nodes, edges)
        D = dijkstra(A, directed=False, indices=terms)
        worst = None
        k = len(terms)
        for i in range(k):
            for j in range(i + 1, k):
                s = math.hypot(P[i, 0] - P[j, 0], P[i, 1] - P[j, 1])
                ratio = D[i, terms[j]] / s
                if worst is None or ratio > worst[0]:
                    worst = (ratio, terms[i], terms[j])
        _, a, b = worst
        if (a, b) in edges or (b, a) in edges:
            return det
        edges.append((a, b))
    return det


# ---------------------------------------------------------------- coverage step
def add_spurs(X, nodes, edges, terms):
    cov = coverage(X, nodes, edges)
    added = 0
    Xtree = cKDTree(X[:, :2])
    while cov < COV_TARGET and added < MAX_SPURS:
        unc_mask = ~covered_mask(X, nodes, edges)
        unc = np.where(unc_mask)[0]
        if len(unc) == 0:
            break
        U = X[unc]
        utree = cKDTree(U[:, :2])
        cand = unc[np.argsort(-U[:, 2], kind="stable")[:CAND_K]]
        best = None
        for ci in cand:
            c = X[ci, :2]
            dd = np.hypot(nodes[:, 0] - c[0], nodes[:, 1] - c[1])
            for ai in np.argsort(dd)[:ANCH]:
                L = float(dd[ai])
                if L < 0.3:
                    continue
                p = nodes[ai]
                m = max(2, int(L / 0.25) + 1)
                t = np.linspace(0.0, 1.0, m)[:, None]
                pts = p + (c - p) * t
                q = utree.query_ball_point(pts, 1.0)
                idxs = set()
                for l in q:
                    idxs.update(l)
                if not idxs:
                    continue
                gain = float(U[list(idxs), 2].sum())
                sc = gain / (L + 0.2)
                if best is None or sc > best[0]:
                    best = (sc, ai, float(c[0]), float(c[1]))
        if best is None:
            break
        _, ai, x, y = best
        nodes = np.vstack([nodes, [x, y]])
        edges.append((ai, len(nodes) - 1))
        added += 1
        cov = coverage(X, nodes, edges)
    return nodes


def covered_mask(X, nodes, edges):
    pts = edge_points(nodes, edges)
    dist, _ = cKDTree(pts).query(X[:, :2])
    return dist <= 1.0


# ---------------------------------------------------------------- pruning
def _active_edges(n_nodes, edges, terms):
    """Only edges in the connected component of the first peak count (score.py)."""
    adj = [[] for _ in range(n_nodes)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen = {terms[0]}
    stack = [terms[0]]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return [(a, b) for a, b in edges if a in seen and b in seen]


def _metrics(X, nodes, edges, terms, P):
    ae = _active_edges(len(nodes), edges, terms)
    cov = coverage(X, nodes, ae)
    det = detour_mean(nodes, ae, terms, P)
    cut, _, _, _ = cut_structure(nodes, ae, terms)
    return cov, det, cut


def _connected(n_nodes, edges, terms):
    par = list(range(n_nodes))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    r0 = find(terms[0])
    return all(find(t) == r0 for t in terms) and all(find(i) == r0 for i in range(n_nodes))


def _terms_connected(n_nodes, edges, terms):
    par = list(range(n_nodes))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    r0 = find(terms[0])
    return all(find(t) == r0 for t in terms)


def prune(X, nodes, edges, terms, P):
    edges = list(edges)
    for _ in range(2):
        changed = False
        order = sorted(range(len(edges)), key=lambda i: -math.hypot(*(nodes[edges[i][1]] - nodes[edges[i][0]])))
        for i in order:
            if i >= len(edges):
                continue
            trial = edges[:i] + edges[i + 1:]
            if not _terms_connected(len(nodes), trial, terms):
                continue
            cov, det, cut = _metrics(X, nodes, trial, terms, P)
            if cov >= COV_TARGET and det <= DET_TARGET and cut <= CUT_TARGET:
                edges = trial
                changed = True
        if not changed:
            break
    return edges


# ---------------------------------------------------------------- main
def solve(city):
    X = np.asarray(city["people"], float)
    P = np.asarray(city["peaks"], float)
    n = len(P)
    nodes = P.copy()
    edges = greedy_spanner_edges(P, SPANNER_STRETCH)
    terms = list(range(n))

    # 1. curvature check: base graph must connect every peak
    if not _connected(n, edges, terms):
        edges = edges + [(0, i) for i in range(1, n)]

    # 2. coverage spurs
    nodes = add_spurs(X, nodes, edges, terms)

    # 3. cut / detour repair
    repair_cut(nodes, edges, terms)
    repair_detour(nodes, edges, terms, P)

    # 4. prune
    if DO_PRUNE:
        edges = prune(X, nodes, edges, terms, P)

    # final safety: make sure constraints hold
    cov, det, cut = _metrics(X, nodes, edges, terms, P)
    return {"nodes": [[float(a), float(b)] for a, b in nodes],
            "links": [[int(a), int(b)] for a, b in edges],
            "peaks": list(range(n))}, (cov, det, cut)


def main():
    city = json.load(open(sys.argv[1]))
    net, m = solve(city)
    json.dump(net, open(sys.argv[2], "w"))
    if os.environ.get("SM_VERBOSE"):
        print("cov %.4f det %.4f cut %.4f len %.1f" % (m[0], m[1], m[2],
              total_length(np.asarray(net["nodes"]), net["links"])), flush=True)


if __name__ == "__main__":
    main()
