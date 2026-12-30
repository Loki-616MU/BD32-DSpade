"""Coordinator: exact peeling of the candidate graph ``H = G[C]``."""
from __future__ import annotations

import numpy as np

from dspade.core.fast import static_peel_fast
from dspade.core.reference import best_suffix


def _split_components(members, s, d, w, a):
    """Connected components of the subgraph induced by ``members`` with their densities."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    k = members.size
    local = np.full(int(max(members.max(), s.max() if s.size else 0, d.max() if d.size else 0)) + 1, -1, np.int64)
    local[members] = np.arange(k)
    keep = (local[s] >= 0) & (local[d] >= 0)
    ls, ld, lw = local[s[keep]], local[d[keep]], w[keep]
    n_comp, lab = connected_components(coo_matrix((np.ones(ls.size), (ls, ld)), shape=(k, k)), directed=False)
    weight = np.bincount(lab, weights=a[members], minlength=n_comp) + np.bincount(lab[ls], weights=lw, minlength=n_comp)
    size = np.bincount(lab, minlength=n_comp)
    order = np.argsort(-weight / size, kind="stable")
    by_comp = members[np.argsort(lab, kind="stable")]          # members grouped by component, one sort for all
    start = np.concatenate([[0], np.cumsum(size)])
    return [(by_comp[start[c]:start[c + 1]], float(weight[c] / size[c])) for c in order]


def peel_candidates(cand_gid, cand_a, e_src, e_dst, e_w, top_m: int = 1, min_density: float = 0.0,
                    min_size: int = 2, max_size: int | None = None) -> dict:
    """Peel the candidate graph and extract up to ``top_m`` disjoint dense communities.

    ``cand_gid`` must be sorted and unique; edges are given by global ids.

    Returns the densest set ``S_H`` with its true density and the peeling upper bound ``U_H``
    (these feed the guarantees of docs/BOUND.md), and ``communities`` for alerting. The densest
    suffix of a peeling sequence is often the union of several unrelated dense groups, so each
    round splits it into connected components and reports them separately; the whole suffix is
    then removed and the rest is peeled again. A component outside ``min_size..max_size`` or
    below ``min_density`` is not reported.
    """
    nc = int(cand_gid.size)
    if nc == 0:
        return {"vertices": np.empty(0, np.int64), "density": 0.0, "U_H": 0.0, "communities": []}
    s = np.searchsorted(cand_gid, e_src)
    d = np.searchsorted(cand_gid, e_dst)
    w = np.asarray(e_w, dtype=np.float64)
    a = np.asarray(cand_a, dtype=np.float64)
    res = static_peel_fast(nc, s, d, w, a)
    u_h = float(res.delta.max()) if nc else 0.0
    first = res.order[res.best_start:]
    out = {"vertices": cand_gid[np.sort(first)], "density": float(res.best_density), "U_H": u_h}
    communities = []
    members, dens = first, float(res.best_density)
    alive = np.ones(nc, dtype=bool)
    rounds = 0
    while True:
        for comp, g in _split_components(members, s, d, w, a):
            if g >= min_density and g > 0.0 and comp.size >= min_size and (max_size is None or comp.size <= max_size):
                communities.append({"vertices": cand_gid[np.sort(comp)], "density": g})
        alive[members] = False
        rounds += 1
        if len(communities) >= top_m or rounds >= 2 * max(top_m, 1) + 2 or alive.sum() < min_size:
            break
        keep = alive[s] & alive[d]
        if not keep.any():
            break
        ids = np.flatnonzero(alive)
        remap = np.full(nc, -1, dtype=np.int64)
        remap[ids] = np.arange(ids.size)
        r = static_peel_fast(ids.size, remap[s[keep]], remap[d[keep]], w[keep], a[ids])
        members, dens = ids[r.order[r.best_start:]], float(r.best_density)
        if dens < min_density or dens <= 0.0:
            break
    out["communities"] = communities[:max(top_m, 1)]
    return out


def exact_peel(n, src, dst, w, a=None) -> dict:
    """Exact (single-machine, static) peeling of the whole graph: the reference of BD-32."""
    res = static_peel_fast(int(n), np.asarray(src, np.int64), np.asarray(dst, np.int64), np.asarray(w, np.float64), a)
    start, dens = best_suffix(res.delta)
    return {"vertices": np.sort(res.order[start:]), "density": float(dens), "U": float(res.delta.max()) if n else 0.0,
            "order": res.order, "delta": res.delta}
