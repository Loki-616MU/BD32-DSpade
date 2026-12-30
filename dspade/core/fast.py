"""Numba implementation of Spade's peeling on flat arrays.

``static_peel_fast``  greedy peeling from scratch (the exact reference of the project).
``IncPeeler``         incremental maintenance of a valid peeling sequence under batches of
                      edge insertions, new vertices and vertex-weight increases.

Internally the sequence is stored **reversed**: ``seq[0]`` is the vertex peeled last and
``seq[n-1]`` the vertex peeled first. A new vertex (weight 0, no edges) is a valid first
vertex of any peeling sequence, so it is simply appended. The reordering pass therefore walks
``seq`` from high indices to low ones; see ``RefIncPeeler`` in ``reference.py`` for the same
algorithm written in the natural direction, and docs/BOUND.md section 5.1 for the argument
why the result is a valid peeling sequence.
"""
from __future__ import annotations

import heapq
import time

import numpy as np
from numba import njit

from dspade.core.reference import PeelResult, best_suffix
from dspade.core.store import ArrayStore


# --------------------------------------------------------------------------- static peeling
@njit(cache=True)
def _static_peel(n, src, dst, w, a):
    weight = a.copy()
    deg = np.zeros(n + 1, dtype=np.int64)
    for i in range(src.size):
        s = src[i]
        d = dst[i]
        if s == d:
            weight[s] += w[i]
        else:
            deg[s + 1] += 1
            deg[d + 1] += 1
            weight[s] += w[i]
            weight[d] += w[i]
    ptr = np.cumsum(deg)
    fill = ptr[:-1].copy()
    nbr = np.empty(ptr[n], dtype=np.int64)
    wt = np.empty(ptr[n], dtype=np.float64)
    for i in range(src.size):
        s = src[i]
        d = dst[i]
        if s != d:
            nbr[fill[s]] = d
            wt[fill[s]] = w[i]
            fill[s] += 1
            nbr[fill[d]] = s
            wt[fill[d]] = w[i]
            fill[d] += 1
    heap = [(weight[v], v) for v in range(n)]
    heapq.heapify(heap)
    removed = np.zeros(n, dtype=np.bool_)
    order = np.empty(n, dtype=np.int64)
    delta = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        x, v = heapq.heappop(heap)
        if removed[v] or x != weight[v]:
            continue
        removed[v] = True
        order[i] = v
        delta[i] = x
        i += 1
        for e in range(ptr[v], ptr[v + 1]):
            u = nbr[e]
            if not removed[u]:
                weight[u] -= wt[e]
                heapq.heappush(heap, (weight[u], u))
    return order, delta


def static_peel_fast(n, src, dst, w, a=None) -> PeelResult:
    """Exact greedy peeling of the whole graph (CSR + binary heap with lazy deletion)."""
    n = int(n)
    if n == 0:
        return PeelResult(np.empty(0, np.int64), np.empty(0, np.float64), 0, 0.0)
    a = np.zeros(n, dtype=np.float64) if a is None else np.ascontiguousarray(a, dtype=np.float64)
    order, delta = _static_peel(n, np.ascontiguousarray(src, dtype=np.int64), np.ascontiguousarray(dst, dtype=np.int64),
                                np.ascontiguousarray(w, dtype=np.float64), a)
    start, dens = best_suffix(delta)
    return PeelResult(order, delta, start, dens)


# --------------------------------------------------------------------------- incremental peeling
@njit(cache=True)
def _insert(src, dst, w, vw_idx, vw_val, rank, a, inc, cnt, head, nxt, nbr, wt, m2, cand):
    """Store the batch and credit every vertex whose weight at its removal time grew.
    ``cand`` receives the credited vertices (with repetitions). Returns (m2, n_cand)."""
    nc = 0
    for i in range(vw_idx.size):
        v = vw_idx[i]
        a[v] += vw_val[i]
        inc[v] += vw_val[i]
        cnt[v] += 1
        cand[nc] = v
        nc += 1
    for i in range(src.size):
        s = src[i]
        d = dst[i]
        c = w[i]
        if s == d:                       # a self-loop is vertex weight
            a[s] += c
            inc[s] += c
            cnt[s] += 1
            cand[nc] = s
            nc += 1
            continue
        nbr[m2] = d
        wt[m2] = c
        nxt[m2] = head[s]
        head[s] = m2
        m2 += 1
        nbr[m2] = s
        wt[m2] = c
        nxt[m2] = head[d]
        head[d] = m2
        m2 += 1
        v = s if rank[s] > rank[d] else d    # the endpoint peeled earlier sees one more edge
        inc[v] += c
        cnt[v] += 1
        cand[nc] = v
        nc += 1
    return m2, nc


@njit(cache=True)
def _reorder(seq, rank, dv, inc, cnt, in_t, cur, head, nxt, nbr, wt, dirty):
    """One pass over the affected region. ``dirty``: ranks of credited vertices, descending."""
    heap = [(0.0, np.int64(-1))]
    heap.pop()
    t_size = 0
    di = 0
    scanned = 0
    moved = 0
    if dirty.size == 0:
        return scanned, moved
    j = dirty[0]          # next old rank to look at (walking down); ranks above j are done
    out = j               # next rank to write (out >= j)
    while True:
        if t_size == 0:
            while di < dirty.size and dirty[di] > j:
                di += 1
            if di == dirty.size:
                break
            j = dirty[di]
            out = j
        u = seq[j] if j >= 0 else np.int64(-1)
        if j >= 0 and cnt[u] > 0:
            # the weight of u grew: postpone it
            j -= 1
            scanned += 1
            cur[u] = dv[u] + inc[u]
            inc[u] = 0.0
            cnt[u] = 0
            in_t[u] = 1
            t_size += 1
            heapq.heappush(heap, (cur[u], u))
            e = head[u]
            while e >= 0:
                y = nbr[e]
                if in_t[y] == 0 and rank[y] <= j:      # y not scanned yet: u is still there at y's turn
                    inc[y] += wt[e]
                    cnt[y] += 1
                e = nxt[e]
            continue
        while len(heap) > 0 and (in_t[heap[0][1]] == 0 or cur[heap[0][1]] != heap[0][0]):
            heapq.heappop(heap)
        if j >= 0 and not (len(heap) > 0 and heap[0][0] < dv[u]):
            # unchanged weight, not larger than min(T): emitted as before. The run of such
            # vertices is shifted by |T| positions in one tight loop.
            t_min = heap[0][0] if len(heap) > 0 else np.inf
            shift = out - j
            j0 = j
            while True:
                seq[out] = u
                rank[u] = out
                out -= 1
                j -= 1
                scanned += 1
                if j < 0:
                    break
                u = seq[j]
                if cnt[u] > 0 or t_min < dv[u]:
                    break
            if shift != 0:
                moved += j0 - j
            continue
        else:
            x, u = heapq.heappop(heap)
            in_t[u] = 0
            t_size -= 1
            e = head[u]
            while e >= 0:
                y = nbr[e]
                if in_t[y] == 1:
                    cur[y] -= wt[e]
                    heapq.heappush(heap, (cur[y], y))
                elif rank[y] <= j and cnt[y] > 0:
                    cnt[y] -= 1
                    if cnt[y] == 0:
                        inc[y] = 0.0
                    else:
                        inc[y] -= wt[e]
                e = nxt[e]
        if rank[u] != out:
            moved += 1
        seq[out] = u
        rank[u] = out
        dv[u] = x
        out -= 1
    return scanned, moved


@njit(cache=True)
def _neighbors(head, nxt, nbr, wt, v):
    k = 0
    e = head[v]
    while e >= 0:
        k += 1
        e = nxt[e]
    ids = np.empty(k, dtype=np.int64)
    ws = np.empty(k, dtype=np.float64)
    e = head[v]
    i = 0
    while e >= 0:
        ids[i] = nbr[e]
        ws[i] = wt[e]
        i += 1
        e = nxt[e]
    return ids, ws


_EMPTY_I = np.empty(0, dtype=np.int64)
_EMPTY_F = np.empty(0, dtype=np.float64)


class IncPeeler:
    """Exact incremental peeling state of one graph over vertices ``0..n-1``.

    With ``store_dir`` every array is an ``np.memmap`` file updated in place; another process can
    continue with ``IncPeeler.open(store_dir)`` without loading the graph.
    """

    def __init__(self, store_dir: str | None = None, vertex_capacity: int = 1024, edge_capacity: int = 4096):
        self._st = ArrayStore(store_dir)
        if self._st.exists():
            raise FileExistsError(f"{store_dir} already holds a peeler state; use IncPeeler.open()")
        self._st.meta.update(n=0, m=0, m2=0, version=0)
        self._ensure(vertex_capacity, 2 * edge_capacity)
        self._st.flush()

    @classmethod
    def open(cls, store_dir: str) -> "IncPeeler":
        self = cls.__new__(cls)
        self._st = ArrayStore(store_dir)
        if not self._st.exists():
            raise FileNotFoundError(f"no peeler state in {store_dir}")
        self._ensure(0, 0)
        return self

    # -- storage
    def _ensure(self, n_cap: int, e_cap: int) -> None:
        st = self._st
        self.seq = st.array("seq", np.int64, n_cap)
        self.rank = st.array("rank", np.int64, n_cap)
        self.dv = st.array("dv", np.float64, n_cap)
        self.a = st.array("a", np.float64, n_cap)
        self.inc = st.array("inc", np.float64, n_cap)
        self.cnt = st.array("cnt", np.int64, n_cap)
        self.in_t = st.array("in_t", np.uint8, n_cap)
        self.cur = st.array("cur", np.float64, n_cap)
        self.head = st.array("head", np.int64, n_cap, fill=-1)
        self.nxt = st.array("nxt", np.int64, e_cap)
        self.nbr = st.array("nbr", np.int64, e_cap)
        self.wt = st.array("wt", np.float64, e_cap)

    @property
    def n(self) -> int:
        return int(self._st.meta["n"])

    @property
    def m(self) -> int:
        return int(self._st.meta["m"])

    @property
    def version(self) -> int:
        return int(self._st.meta["version"])

    # -- update
    def apply(self, src, dst, w, n_new: int = 0, new_a=None, vw_idx=None, vw_val=None) -> dict:
        t0 = time.perf_counter()
        src = np.ascontiguousarray(src, dtype=np.int64)
        dst = np.ascontiguousarray(dst, dtype=np.int64)
        w = np.ascontiguousarray(w, dtype=np.float64)
        vw_idx = _EMPTY_I if vw_idx is None else np.ascontiguousarray(vw_idx, dtype=np.int64)
        vw_val = _EMPTY_F if vw_val is None else np.ascontiguousarray(vw_val, dtype=np.float64)
        meta = self._st.meta
        n_old = int(meta["n"])
        n = n_old + int(n_new)
        m2 = int(meta["m2"])
        self._ensure(n, m2 + 2 * src.size)
        if n_new:
            ids = np.arange(n_old, n, dtype=np.int64)
            self.seq[n_old:n] = ids          # appended = peeled first, weight 0
            self.rank[n_old:n] = ids
            self.dv[n_old:n] = 0.0
            self.a[n_old:n] = 0.0
            if new_a is not None:
                new_a = np.asarray(new_a, dtype=np.float64)
                pos = np.flatnonzero(new_a > 0)
                if pos.size:
                    vw_idx = np.concatenate([vw_idx, ids[pos]])
                    vw_val = np.concatenate([vw_val, new_a[pos]])
        if src.size and (int(src.max()) >= n or int(dst.max()) >= n or int(src.min()) < 0 or int(dst.min()) < 0):
            raise IndexError("edge endpoint outside 0..n-1")
        if vw_idx.size and (int(vw_idx.max()) >= n or int(vw_idx.min()) < 0):
            raise IndexError("vertex-weight index outside 0..n-1")
        scanned = moved = 0
        if src.size or vw_idx.size:
            cand = np.empty(src.size + vw_idx.size, dtype=np.int64)
            m2, nc = _insert(src, dst, w, vw_idx, vw_val, self.rank, self.a, self.inc, self.cnt,
                             self.head, self.nxt, self.nbr, self.wt, m2, cand)
            dirty = np.unique(np.asarray(self.rank)[cand[:nc]])[::-1].copy()
            scanned, moved = _reorder(self.seq, self.rank, self.dv, self.inc, self.cnt, self.in_t, self.cur,
                                      self.head, self.nxt, self.nbr, self.wt, dirty)
        meta["n"] = n
        meta["m"] = int(meta["m"]) + int(src.size)
        meta["m2"] = int(m2)
        meta["version"] = int(meta["version"]) + 1
        return {"scanned": int(scanned), "moved": int(moved), "seconds": time.perf_counter() - t0}

    # -- views
    def order(self) -> np.ndarray:
        return np.array(self.seq[:self.n][::-1])

    def delta(self) -> np.ndarray:
        n = self.n
        return np.asarray(self.dv)[np.asarray(self.seq[:n])[::-1]]

    def position(self) -> np.ndarray:
        n = self.n
        return (n - 1) - np.array(self.rank[:n])

    def vertex_weight(self) -> np.ndarray:
        return np.array(self.a[:self.n])

    def removal_weight(self) -> np.ndarray:
        """delta by vertex id (``removal_weight()[v]`` = peeling weight of ``v`` when removed)."""
        return np.array(self.dv[:self.n])

    def densest(self) -> tuple[int, float]:
        return best_suffix(self.delta())

    def neighbors(self, v: int):
        if not 0 <= v < self.n:
            raise IndexError(v)
        return _neighbors(self.head, self.nxt, self.nbr, self.wt, int(v))

    def flush(self) -> None:
        self._st.flush()
