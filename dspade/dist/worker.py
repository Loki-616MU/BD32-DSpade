"""One partition of DSpade.

A worker owns the vertices of its partition. It keeps

* an :class:`~dspade.core.fast.IncPeeler` over the **ghost graph** of the partition: internal
  edges, and vertex weights raised by the weight of the vertex's cut edges (``chi``);
* a *report list* per vertex: the edges (internal or cut) for which this vertex was the
  lower-degree endpoint, stored as ``(other endpoint's global id, weight)``.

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
def _rep_append(head, nxt, start, loc):
    for i in range(loc.size):
        e = start + i
        nxt[e] = head[loc[i]]
        head[loc[i]] = e


@njit(cache=True)
def _rep_collect(head, nxt, rg, rw, gid, cand_l, cand_sorted):
    """Edges kept by own candidates whose other endpoint is a candidate (of any partition)."""
    count = 0
    for i in range(cand_l.size):
        e = head[cand_l[i]]
        while e >= 0:
            j = np.searchsorted(cand_sorted, rg[e])
            if j < cand_sorted.size and cand_sorted[j] == rg[e]:
                count += 1
            e = nxt[e]
    s = np.empty(count, np.int64)
    d = np.empty(count, np.int64)
    w = np.empty(count, np.float64)
    c = 0
    for i in range(cand_l.size):
        u = cand_l[i]
        e = head[u]
        while e >= 0:
            j = np.searchsorted(cand_sorted, rg[e])
            if j < cand_sorted.size and cand_sorted[j] == rg[e]:
                s[c] = gid[u]
                d[c] = rg[e]
                w[c] = rw[e]
                c += 1
            e = nxt[e]
    return s, d, w


@njit(cache=True)
def _suffix_weight(seq, rank, head, nxt, nbr, wt, self_w, cnt):
    """f of the last ``cnt`` vertices of the peeling order, from their own weights and edges."""
    own = 0.0
    twice = 0.0
    for i in range(cnt):
        u = seq[i]                      # the peeler stores the order reversed: seq[0] is removed last
        own += self_w[u]
        e = head[u]
        while e >= 0:
            if rank[nbr[e]] < cnt:
                twice += wt[e]
            e = nxt[e]
    return own + 0.5 * twice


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
        self.aux.meta.setdefault("mr", 0)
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
        self_w = self.aux.array("self_w", np.float64, n)     # true vertex weight a_u (self-loops)
        head = self.aux.array("rep_head", np.int64, n, fill=-1)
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
        if pl.sl.size:
            np.add.at(self_w, pl.sl, pl.sw)
        if pl.rl.size:
            mr = int(self.aux.meta["mr"])
            nxt = self.aux.array("rep_next", np.int64, mr + pl.rl.size)
            rg = self.aux.array("rep_gid", np.int64, mr + pl.rl.size)
            rw = self.aux.array("rep_w", np.float64, mr + pl.rl.size)
            rg[mr:mr + pl.rl.size] = pl.rg
            rw[mr:mr + pl.rl.size] = pl.rw
            _rep_append(head, nxt, mr, pl.rl)
            self.aux.meta["mr"] = mr + int(pl.rl.size)
        self.aux.meta["n"] = n
        self.aux.meta["batches"] = int(self.aux.meta["batches"]) + 1
        return {"scanned": int(stats.get("scanned", 0)), "moved": int(stats.get("moved", 0)),
                "update_s": time.perf_counter() - t0}

    def summary(self, budget: int, lam: float | None = None) -> dict:
        """Bounded-size report: candidates, certificate values and the best local set.

        Candidates are the last ``budget`` vertices of the local sequence. With an alert
        threshold ``lam`` the candidate suffix starts no earlier than the first vertex whose
        removal weight reaches ``lam``: fewer candidates are sent when few vertices matter, and
        ``theta < lam`` then certifies that every set whose vertices all have peeling weight
        >= lam inside the set (an optimal set of density >= lam is one) lies inside the
        candidates (docs/BOUND.md, Theorem 4).
        """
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
        if lam is not None:
            above = np.flatnonzero(delta >= lam)
            start = max(start, int(above[0]) if above.size else n)
        cand_l = order[start:]
        a_true = np.array(self.aux.array("self_w", np.float64, n)[cand_l])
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
        mr = int(self.aux.meta["mr"])
        if n_cand == 0 or mr == 0:
            e = np.empty(0, np.int64)
            return e, e.copy(), np.empty(0, np.float64)
        n = self.n
        cand_l = np.array(self.aux.array("cand_l", np.int64, n_cand)[:n_cand])
        s, d, w = _rep_collect(self.aux.array("rep_head", np.int64, n), self.aux.array("rep_next", np.int64, mr),
                               self.aux.array("rep_gid", np.int64, mr), self.aux.array("rep_w", np.float64, mr),
                               self.aux.array("gid", np.int64, n), cand_l, cand_sorted)
        return aggregate_pairs(s, d, w)

    def suffix(self, start: int) -> tuple[np.ndarray, float]:
        """Global ids and true density of the suffix ``order[start:]`` (a local set as the answer).

        The density is recomputed from the vertices' own weights and internal edges, not from
        ghost weight minus cut weight, so it is exact for any range of weights."""
        n = self.n
        cnt = n - int(start)
        gid = self.aux.array("gid", np.int64, n)
        p = self.peeler
        f = _suffix_weight(p.seq, p.rank, p.head, p.nxt, p.nbr, p.wt, self.aux.array("self_w", np.float64, n), cnt)
        return gid[p.order()[int(start):]].copy(), float(f) / max(1, cnt)
