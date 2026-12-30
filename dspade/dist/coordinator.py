"""Coordinator: exact peeling of the candidate graph ``H = G[C]``."""
from __future__ import annotations

import numpy as np

from dspade.core.fast import static_peel_fast
from dspade.core.reference import best_suffix


def peel_candidates(cand_gid, cand_a, e_src, e_dst, e_w, top_m: int = 1, min_density: float = 0.0,
                    min_size: int = 2) -> dict:
    """Peel the candidate graph and extract up to ``top_m`` disjoint dense communities.

    ``cand_gid`` must be sorted and unique; edges are given by global ids.
    Returns the densest set ``S_H``, its true density, the peeling upper bound ``U_H`` and the
    list of communities (the first one is ``S_H``; the next ones are found by removing the
    previous communities and peeling again).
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
    communities = [{"vertices": cand_gid[np.sort(first)], "density": float(res.best_density)}]
    alive = np.ones(nc, dtype=bool)
    alive[first] = False
    while len(communities) < top_m and alive.sum() >= min_size:
        keep = alive[s] & alive[d]
        if not keep.any():
            break
        ids = np.flatnonzero(alive)
        remap = np.full(nc, -1, dtype=np.int64)
        remap[ids] = np.arange(ids.size)
        r = static_peel_fast(ids.size, remap[s[keep]], remap[d[keep]], w[keep], a[ids])
        members = ids[r.order[r.best_start:]]
        if r.best_density < min_density or members.size < min_size:
            break
        communities.append({"vertices": cand_gid[np.sort(members)], "density": float(r.best_density)})
        alive[members] = False
    return {"vertices": communities[0]["vertices"], "density": communities[0]["density"], "U_H": u_h,
            "communities": communities}


def exact_peel(n, src, dst, w, a=None) -> dict:
    """Exact (single-machine, static) peeling of the whole graph: the reference of BD-32."""
    res = static_peel_fast(int(n), np.asarray(src, np.int64), np.asarray(dst, np.int64), np.asarray(w, np.float64), a)
    start, dens = best_suffix(res.delta)
    return {"vertices": np.sort(res.order[start:]), "density": float(dens), "U": float(res.delta.max()) if n else 0.0,
            "order": res.order, "delta": res.delta}
