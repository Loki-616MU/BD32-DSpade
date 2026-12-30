"""One partition of DSpade.

A worker owns the vertices of its partition. It keeps

* an :class:`~dspade.core.fast.IncPeeler` over the **ghost graph** of the partition: internal
  edges, and vertex weights raised by the weight of the vertex's cut edges (``chi``);
* the cut edges of its vertices as ``(local vertex, remote global id, weight)`` lists.

It never sees another partition's adjacency. Everything it reports has bounded size:
at most ``B`` candidate vertices plus a few scalars (docs/BOUND.md, Theorem 7).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from numba import njit

from dspade.core.fast import IncPeeler
from dspade.dist.partition import Payload
from dspade.core.store import ArrayStore


@njit(cache=True)
def _cut_append(head, nxt, start, loc):
    for i in range(loc.size):
        e = start + i
        nxt[e] = head[loc[i]]
        head[loc[i]] = e


@njit(cache=True)
def _cut_collect(head, nxt, cg, cw, gid, cand_l, cand_sorted):
    """Cut edges from own candidates to candidates of other partitions, smaller id first."""
    count = 0
    for i in range(cand_l.size):
        u = cand_l[i]
        gu = gid[u]
        e = head[u]
        while e >= 0:
            g = cg[e]
            if gu < g:
                j = np.searchsorted(cand_sorted, g)
                if j < cand_sorted.size and cand_sorted[j] == g:
                    count += 1
            e = nxt[e]
    s = np.empty(count, np.int64)
    d = np.empty(count, np.int64)
    w = np.empty(count, np.float64)
    c = 0
    for i in range(cand_l.size):
        u = cand_l[i]
        gu = gid[u]
        e = head[u]
        while e >= 0:
            g = cg[e]
            if gu < g:
                j = np.searchsorted(cand_sorted, g)
                if j < cand_sorted.size and cand_sorted[j] == g:
                    s[c] = gu
                    d[c] = g
                    w[c] = cw[e]
                    c += 1
            e = nxt[e]
    return s, d, w


def aggregate_pairs(s, d, w):
    """Sum parallel edges; returns one record per unordered pair."""
    if s.size == 0:
        return s, d, w
    lo = np.minimum(s, d)
    hi = np.maximum(s, d)
    order = np.lexsort((hi, lo))
    lo, hi, w = lo[order], hi[order], w[order]
    first = np.ones(lo.size, dtype=bool)
    first[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    idx = np.flatnonzero(first)
    return lo[idx], hi[idx], np.add.reduceat(w, idx)


class PartitionWorker:
    def __init__(self, pid: int, store_dir: str | os.PathLike | None = None):
        self.pid = int(pid)
        self.dir = Path(store_dir) if store_dir is not None else None
        if self.dir is None:
            self.peeler = IncPeeler()
            self.aux = ArrayStore(None)
        else:
            peel_dir = self.dir / "peel"
            self.aux = ArrayStore(self.dir / "aux")
            if (peel_dir / "meta.json").exists():
                self.peeler = IncPeeler.open(str(peel_dir))
            else:
                self.peeler = IncPeeler(store_dir=str(peel_dir))
        self.aux.meta.setdefault("n", 0)
        self.aux.meta.setdefault("mc", 0)
        self.aux.meta.setdefault("n_cand", 0)
        self.aux.meta.setdefault("batches", 0)

    # ------------------------------------------------------------------ round 1
    @property
    def n(self) -> int:
        return int(self.aux.meta["n"])

    def update(self, pl: Payload) -> dict:
        """Apply one micro-batch to this partition (no communication)."""
        t0 = time.perf_counter()
        n_old = self.n
        n_new = int(pl.new_gids.size)
        n = n_old + n_new
        gid = self.aux.array("gid", np.int64, n)
        chi = self.aux.array("chi", np.float64, n)
        head = self.aux.array("cut_head", np.int64, n, fill=-1)
        gid[n_old:n] = pl.new_gids
        # ghost weight: every cut edge raises the vertex weight of its local endpoint
        loc = np.concatenate([pl.cl, pl.sl])
        val = np.concatenate([pl.cw, pl.sw])
        if loc.size:
            vw_idx, inv = np.unique(loc, return_inverse=True)
            vw_val = np.bincount(inv, weights=val, minlength=vw_idx.size)
        else:
            vw_idx = np.empty(0, np.int64)
            vw_val = np.empty(0, np.float64)
        stats = self.peeler.apply(pl.isrc, pl.idst, pl.iw, n_new=n_new, vw_idx=vw_idx, vw_val=vw_val)
        if pl.cl.size:
            np.add.at(chi, pl.cl, pl.cw)
            mc = int(self.aux.meta["mc"])
            nxt = self.aux.array("cut_next", np.int64, mc + pl.cl.size)
            cg = self.aux.array("cut_gid", np.int64, mc + pl.cl.size)
            cw = self.aux.array("cut_w", np.float64, mc + pl.cl.size)
            cg[mc:mc + pl.cl.size] = pl.cg
            cw[mc:mc + pl.cl.size] = pl.cw
            _cut_append(head, nxt, mc, pl.cl)
            self.aux.meta["mc"] = mc + int(pl.cl.size)
        self.aux.meta["n"] = n
        self.aux.meta["batches"] = int(self.aux.meta["batches"]) + 1
        return {"scanned": int(stats.get("scanned", 0)), "moved": int(stats.get("moved", 0)),
                "update_s": time.perf_counter() - t0}

    def summary(self, budget: int) -> dict:
        """Bounded-size report: candidates, certificate values and the best local set."""
        t0 = time.perf_counter()
        n = self.n
        if n == 0:
            return {"pid": self.pid, "n": 0}
        order = self.peeler.order()
        delta = self.peeler.delta()
        gid = self.aux.array("gid", np.int64, n)
        chi = self.aux.array("chi", np.float64, n)
        chi_o = chi[order]
        size = n - np.arange(n)
        ghost = np.cumsum(delta[::-1])[::-1]             # f'(suffix)
        true = ghost - np.cumsum(chi_o[::-1])[::-1]      # f(suffix): ghost weight removed
        dens = true / size
        l_start = int(np.argmax(dens))
        g_start = int(np.argmax(ghost / size))
        start = max(0, n - int(budget))
        cand_l = order[start:]
        a_true = np.maximum(self.peeler.vertex_weight()[cand_l] - chi[cand_l], 0.0)
        cache = self.aux.array("cand_l", np.int64, cand_l.size)
        cache[:cand_l.size] = cand_l
        self.aux.meta["n_cand"] = int(cand_l.size)
        self.aux.flush()
        self.peeler.flush()
        return {
            "pid": self.pid, "n": n,
            "cand_gid": gid[cand_l].copy(), "cand_a": a_true,
            "theta": float(delta[:start].max()) if start > 0 else 0.0,
            "U": float(delta.max()),
            "L": float(dens[l_start]), "L_start": l_start, "L_size": n - l_start,
            "chi_bar": float(chi_o[g_start:].mean()),
            "chi_max": float(chi.max()) if n else 0.0,
            "summary_s": time.perf_counter() - t0,
        }

    # ------------------------------------------------------------------ round 2
    def candidate_edges(self, cand_sorted: np.ndarray):
        """Edges with both endpoints in the global candidate set that this partition must report."""
        n_cand = int(self.aux.meta["n_cand"])
        if n_cand == 0:
            e = np.empty(0, np.int64)
            return e, e.copy(), np.empty(0, np.float64)
        n = self.n
        gid = self.aux.array("gid", np.int64, n)
        cand_l = np.array(self.aux.array("cand_l", np.int64, n_cand)[:n_cand])
        own = np.sort(cand_l)
        ss, dd, ww = [], [], []
        for u in cand_l:                                   # internal edges among own candidates
            nb, wt = self.peeler.neighbors(int(u))
            if nb.size == 0:
                continue
            keep = nb > u
            if not keep.any():
                continue
            nb, wt = nb[keep], wt[keep]
            j = np.searchsorted(own, nb)
            j[j == own.size] = 0
            hit = own[j] == nb
            if hit.any():
                ss.append(np.full(int(hit.sum()), gid[u], np.int64))
                dd.append(gid[nb[hit]])
                ww.append(wt[hit])
        if int(self.aux.meta["mc"]):
            mc = int(self.aux.meta["mc"])
            s, d, w = _cut_collect(self.aux.array("cut_head", np.int64, n), self.aux.array("cut_next", np.int64, mc),
                                   self.aux.array("cut_gid", np.int64, mc), self.aux.array("cut_w", np.float64, mc),
                                   gid, cand_l, cand_sorted)
            ss.append(s)
            dd.append(d)
            ww.append(w)
        if not ss:
            e = np.empty(0, np.int64)
            return e, e.copy(), np.empty(0, np.float64)
        return aggregate_pairs(np.concatenate(ss), np.concatenate(dd), np.concatenate(ww))

    def suffix_gids(self, start: int) -> np.ndarray:
        """Global ids of the suffix ``order[start:]`` (used when a local set is the answer)."""
        gid = self.aux.array("gid", np.int64, self.n)
        return gid[self.peeler.order()[int(start):]].copy()
