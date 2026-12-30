"""Streaming vertex partitioners and batch routing.

The router sees each micro-batch once, assigns every vertex it has not seen before to a
partition, and splits the batch into

* internal edges  ``(pid, local_u, local_v, w)``      sent to one partition,
* cut records     ``(pid, local_u, w)``               sent to both endpoint partitions (ghost weight),
* self-loops      ``(pid, local_u, w)``               a vertex-weight increase,
* report records  ``(pid, local_u, other_global_id, w)``  one per edge, sent to the partition of the
  endpoint that had the smaller degree when the edge arrived. A partition answers "which edges
  join two candidates?" from these lists only, so the long adjacency lists of hubs are never
  scanned in the boundary round.

Two placement rules:

``hash``      partition = mix(vertex id) mod k. Oblivious to structure; about (k-1)/k of the
              edge weight becomes cut weight.
``affinity``  a new vertex joins the partition of the neighbour it arrives with, unless that
              partition is over its capacity ``(1+eps) * n/k``; two new vertices go together to
              the currently *open* partition, which is replaced by the least-loaded one after
              ``chunk`` vertices. Accounts that transact with each other, or that first appear
              together, stay together, which lowers the cut weight that appears in the bound
              (docs/BOUND.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

HASH, AFFINITY = 0, 1
MODES = {"hash": HASH, "affinity": AFFINITY}


@njit(cache=True)
def _mix(x):
    z = np.uint64(x) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _least_loaded(sizes):
    best = 0
    for p in range(1, sizes.size):
        if sizes[p] < sizes[best]:
            best = p
    return best


@njit(cache=True)
def _place(g, p, part, lidx, sizes, new_gid, new_pid, n_new):
    part[g] = p
    lidx[g] = sizes[p]
    sizes[p] += 1
    new_gid[n_new] = g
    new_pid[n_new] = p
    return n_new + 1


@njit(cache=True)
def _route(src, dst, w, part, lidx, sizes, deg, k, mode, eps, seed, chunk, open_state,
           new_gid, new_pid, i_pid, i_u, i_v, i_w, c_pid, c_l, c_w, s_pid, s_l, s_w, r_pid, r_l, r_g, r_w):
    n_new = 0
    n_int = 0
    n_cut = 0
    n_self = 0
    n_rep = 0
    total = 0
    for p in range(k):
        total += sizes[p]
    for i in range(src.size):
        u = src[i]
        v = dst[i]
        pu = part[u]
        pv = part[v]
        if pu < 0 or pv < 0:
            if mode == HASH:
                if pu < 0:
                    pu = np.int64(_mix(u + seed) % np.uint64(k))
                    n_new = _place(u, pu, part, lidx, sizes, new_gid, new_pid, n_new)
                    total += 1
                if u != v and pv < 0:
                    pv = np.int64(_mix(v + seed) % np.uint64(k))
                    n_new = _place(v, pv, part, lidx, sizes, new_gid, new_pid, n_new)
                    total += 1
            else:
                cap = np.int64((1.0 + eps) * (total + 2) / k) + 16
                if pu < 0 and pv < 0:
                    if open_state[1] <= 0 or sizes[open_state[0]] >= cap:
                        open_state[0] = _least_loaded(sizes)
                        open_state[1] = chunk
                    p = open_state[0]
                    open_state[1] -= 2
                    n_new = _place(u, p, part, lidx, sizes, new_gid, new_pid, n_new)
                    total += 1
                    pu = p
                    if u != v:
                        n_new = _place(v, p, part, lidx, sizes, new_gid, new_pid, n_new)
                        total += 1
                elif pu < 0:
                    p = pv if sizes[pv] < cap else _least_loaded(sizes)
                    n_new = _place(u, p, part, lidx, sizes, new_gid, new_pid, n_new)
                    total += 1
                    pu = p
                else:
                    p = pu if sizes[pu] < cap else _least_loaded(sizes)
                    n_new = _place(v, p, part, lidx, sizes, new_gid, new_pid, n_new)
                    total += 1
            pu = part[u]
            pv = part[v]
        if u == v:
            s_pid[n_self] = pu
            s_l[n_self] = lidx[u]
            s_w[n_self] = w[i]
            n_self += 1
        else:
            if pu == pv:
                i_pid[n_int] = pu
                i_u[n_int] = lidx[u]
                i_v[n_int] = lidx[v]
                i_w[n_int] = w[i]
                n_int += 1
            else:
                c_pid[n_cut] = pu
                c_l[n_cut] = lidx[u]
                c_w[n_cut] = w[i]
                n_cut += 1
                c_pid[n_cut] = pv
                c_l[n_cut] = lidx[v]
                c_w[n_cut] = w[i]
                n_cut += 1
            # the endpoint with the smaller degree keeps the edge for the boundary round
            if deg[u] < deg[v] or (deg[u] == deg[v] and u < v):
                r_pid[n_rep] = pu
                r_l[n_rep] = lidx[u]
                r_g[n_rep] = v
            else:
                r_pid[n_rep] = pv
                r_l[n_rep] = lidx[v]
                r_g[n_rep] = u
            r_w[n_rep] = w[i]
            n_rep += 1
            deg[u] += 1
            deg[v] += 1
    return n_new, n_int, n_cut, n_self, n_rep


@dataclass
class Payload:
    """Everything one partition needs for one micro-batch."""
    pid: int
    new_gids: np.ndarray
    isrc: np.ndarray
    idst: np.ndarray
    iw: np.ndarray
    cl: np.ndarray
    cw: np.ndarray
    sl: np.ndarray
    sw: np.ndarray
    rl: np.ndarray
    rg: np.ndarray
    rw: np.ndarray

    def records(self) -> int:
        """Records shipped to the partition (an edge's report record travels with its edge record)."""
        return int(self.new_gids.size + self.iw.size + self.cw.size + self.sw.size)


def _split(pids, k, *cols):
    order = np.argsort(pids, kind="stable")
    sp = pids[order]
    bounds = np.searchsorted(sp, np.arange(k + 1))
    return [tuple(c[order[bounds[p]:bounds[p + 1]]] for c in cols) for p in range(k)]


class Router:
    def __init__(self, k: int, mode: str = "affinity", eps: float = 0.1, seed: int = 0, capacity: int = 1024,
                 chunk: int = 64):
        if mode not in MODES:
            raise ValueError(f"unknown partitioner {mode!r}; choose from {sorted(MODES)}")
        self.k = int(k)
        self.mode = mode
        self.eps = float(eps)
        self.seed = int(seed)
        self.chunk = int(chunk)
        self._open = np.zeros(2, dtype=np.int64)        # [open partition, vertices left in its chunk]
        self.part = np.full(capacity, -1, dtype=np.int32)
        self.lidx = np.full(capacity, -1, dtype=np.int64)
        self.sizes = np.zeros(self.k, dtype=np.int64)
        self.deg = np.zeros(capacity, dtype=np.int64)
        self.total_weight = 0.0
        self.cut_weight = 0.0
        self.n_edges = 0
        self.n_cut_edges = 0

    def _ensure(self, max_id: int) -> None:
        cap = self.part.shape[0]
        if max_id < cap:
            return
        new_cap = cap
        while new_cap <= max_id:
            new_cap *= 2
        part = np.full(new_cap, -1, dtype=np.int32)
        lidx = np.full(new_cap, -1, dtype=np.int64)
        deg = np.zeros(new_cap, dtype=np.int64)
        part[:cap] = self.part
        lidx[:cap] = self.lidx
        deg[:cap] = self.deg
        self.part, self.lidx, self.deg = part, lidx, deg

    def route(self, src, dst, w) -> dict[int, Payload]:
        src = np.ascontiguousarray(src, dtype=np.int64)
        dst = np.ascontiguousarray(dst, dtype=np.int64)
        w = np.ascontiguousarray(w, dtype=np.float64)
        m = src.size
        if m == 0:
            return {}
        self._ensure(int(max(src.max(), dst.max())))
        new_gid = np.empty(2 * m, np.int64)
        new_pid = np.empty(2 * m, np.int64)
        i_pid, i_u, i_v, i_w = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.float64)
        c_pid, c_l, c_w = np.empty(2 * m, np.int64), np.empty(2 * m, np.int64), np.empty(2 * m, np.float64)
        s_pid, s_l, s_w = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.float64)
        r_pid, r_l, r_g, r_w = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m, np.float64)
        n_new, n_int, n_cut, n_self, n_rep = _route(
            src, dst, w, self.part, self.lidx, self.sizes, self.deg, self.k, MODES[self.mode], self.eps, self.seed,
            self.chunk, self._open, new_gid, new_pid, i_pid, i_u, i_v, i_w, c_pid, c_l, c_w, s_pid, s_l, s_w,
            r_pid, r_l, r_g, r_w)
        self.n_edges += m
        self.n_cut_edges += n_cut // 2
        self.total_weight += float(w.sum())
        self.cut_weight += float(c_w[:n_cut].sum()) / 2.0
        news = _split(new_pid[:n_new], self.k, new_gid[:n_new])
        ints = _split(i_pid[:n_int], self.k, i_u[:n_int], i_v[:n_int], i_w[:n_int])
        cuts = _split(c_pid[:n_cut], self.k, c_l[:n_cut], c_w[:n_cut])
        selfs = _split(s_pid[:n_self], self.k, s_l[:n_self], s_w[:n_self])
        reps = _split(r_pid[:n_rep], self.k, r_l[:n_rep], r_g[:n_rep], r_w[:n_rep])
        out: dict[int, Payload] = {}
        for p in range(self.k):
            pl = Payload(p, news[p][0], *ints[p], *cuts[p], *selfs[p], *reps[p])
            if pl.records():
                out[p] = pl
        return out

    @property
    def cut_fraction(self) -> float:
        """Share of the edge weight seen so far that lies on cut edges."""
        return self.cut_weight / self.total_weight if self.total_weight > 0 else 0.0
