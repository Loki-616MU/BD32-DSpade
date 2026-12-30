"""Pure-Python reference implementation of Spade's peeling (the oracle of the test-suite).

Everything here is written for clarity. ``dspade.core.fast`` holds the numba version that the
rest of the project uses; it is tested against this module.

Model (docs/DESIGN.md, section 1): undirected weighted multigraph, vertex weights ``a >= 0``,
edge weights ``c > 0``; a self-loop adds its weight to the vertex weight.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass
class PeelResult:
    order: np.ndarray        # int64[n], first-peeled first
    delta: np.ndarray        # float64[n], delta[i] = peeling weight of order[i] when it was removed
    best_start: int          # the densest suffix is order[best_start:]
    best_density: float


def best_suffix(delta) -> tuple[int, float]:
    """Densest suffix of a peeling sequence: ``argmax_i sum(delta[i:]) / (n - i)`` (first maximum)."""
    delta = np.asarray(delta, dtype=np.float64)
    n = delta.size
    if n == 0:
        return 0, 0.0
    dens = np.cumsum(delta[::-1])[::-1] / (n - np.arange(n))
    i = int(np.argmax(dens))
    return i, float(dens[i])


def _build(n, src, dst, w, a=None):
    adj = [dict() for _ in range(n)]
    aw = np.zeros(n, dtype=np.float64) if a is None else np.array(a, dtype=np.float64, copy=True)
    for s, d, x in zip(np.asarray(src).tolist(), np.asarray(dst).tolist(), np.asarray(w, dtype=np.float64).tolist()):
        if s == d:
            aw[s] += x
        else:
            adj[s][d] = adj[s].get(d, 0.0) + x
            adj[d][s] = adj[d].get(s, 0.0) + x
    return adj, aw


def static_peel(n, src, dst, w, a=None) -> PeelResult:
    """Greedy peeling from scratch with a min-heap (ties broken by vertex id)."""
    adj, aw = _build(n, src, dst, w, a)
    weight = [float(aw[v]) + sum(adj[v].values()) for v in range(n)]
    heap = [(weight[v], v) for v in range(n)]
    heapq.heapify(heap)
    removed = [False] * n
    order = np.empty(n, dtype=np.int64)
    delta = np.empty(n, dtype=np.float64)
    i = 0
    while heap:
        x, v = heapq.heappop(heap)
        if removed[v] or x != weight[v]:
            continue
        removed[v] = True
        order[i] = v
        delta[i] = x
        i += 1
        for u, c in adj[v].items():
            if not removed[u]:
                weight[u] -= c
                heapq.heappush(heap, (weight[u], u))
    start, dens = best_suffix(delta)
    return PeelResult(order, delta, start, dens)


def is_valid_peeling(n, src, dst, w, a, order, delta=None, tol=1e-9) -> bool:
    """Check from first principles that ``order`` is a valid peeling sequence of the graph:
    a permutation in which every removed vertex has minimum peeling weight among the vertices
    still present. If ``delta`` is given it must equal the removal weights."""
    order = np.asarray(order, dtype=np.int64)
    if order.size != n or (n and not np.array_equal(np.sort(order), np.arange(n))):
        return False
    adj, aw = _build(n, src, dst, w, a)
    weight = [float(aw[v]) + sum(adj[v].values()) for v in range(n)]
    scale = tol * max(1.0, max(weight, default=0.0))
    heap = [(weight[v], v) for v in range(n)]
    heapq.heapify(heap)
    removed = [False] * n
    for i, v in enumerate(order.tolist()):
        while removed[heap[0][1]] or heap[0][0] != weight[heap[0][1]]:
            heapq.heappop(heap)
        if weight[v] > heap[0][0] + scale:
            return False
        if delta is not None and abs(float(delta[i]) - weight[v]) > scale:
            return False
        removed[v] = True
        for u, c in adj[v].items():
            if not removed[u]:
                weight[u] -= c
                heapq.heappush(heap, (weight[u], u))
    return True


class RefIncPeeler:
    """Dict-based incremental peeling (Spade's reordering, generalised to a batch that may also
    add vertices and raise vertex weights). Same public methods as ``fast.IncPeeler``.

    The sequence is kept as ``order`` (first-peeled first). A batch only raises weights. The
    pass walks the old order from the first changed position and keeps a heap ``T`` of
    *postponed* vertices together with their current peeling weight in the set of vertices that
    have not been emitted yet.
    """

    def __init__(self, store_dir=None, vertex_capacity=0, edge_capacity=0):
        self._order: list[int] = []
        self._pos: list[int] = []
        self._dv: list[float] = []          # removal weight, by vertex
        self._a: list[float] = []
        self._adj: list[dict] = []
        self.m = 0
        self.version = 0

    @property
    def n(self) -> int:
        return len(self._order)

    def apply(self, src, dst, w, n_new: int = 0, new_a=None, vw_idx=None, vw_val=None) -> dict:
        src = np.asarray(src, dtype=np.int64).tolist()
        dst = np.asarray(dst, dtype=np.int64).tolist()
        w = np.asarray(w, dtype=np.float64).tolist()
        inc: dict[int, float] = {}      # pending weight increase of a vertex not scanned yet
        cnt: dict[int, int] = {}        # number of reasons behind inc (0 -> the weight is unchanged)

        def credit(v, x):
            inc[v] = inc.get(v, 0.0) + x
            cnt[v] = cnt.get(v, 0) + 1

        # 1. new vertices go to the front with weight 0 (always valid); their own weight is a pending increase
        if n_new:
            first = self.n
            self._order = list(range(first, first + n_new)) + self._order
            self._dv.extend([0.0] * n_new)
            self._a.extend([0.0] * n_new)
            self._adj.extend(dict() for _ in range(n_new))
            self._pos = [0] * self.n
            for i, v in enumerate(self._order):
                self._pos[v] = i
            if new_a is not None:
                for j, x in enumerate(np.asarray(new_a, dtype=np.float64).tolist()):
                    if x > 0:
                        self._a[first + j] += x
                        credit(first + j, x)
        # 2. vertex-weight increases and edges
        if vw_idx is not None:
            for v, x in zip(np.asarray(vw_idx).tolist(), np.asarray(vw_val, dtype=np.float64).tolist()):
                self._a[v] += x
                credit(v, x)
        pos, adj = self._pos, self._adj
        for s, d, x in zip(src, dst, w):
            self.m += 1
            if s == d:
                self._a[s] += x
                credit(s, x)
                continue
            adj[s][d] = adj[s].get(d, 0.0) + x
            adj[d][s] = adj[d].get(s, 0.0) + x
            credit(s if pos[s] < pos[d] else d, x)      # the earlier endpoint now sees one more edge
        # 3. one reordering pass
        n = self.n
        old = self._order
        dirty = sorted(pos[v] for v in cnt)
        di = 0
        j = 0                 # next old position to look at
        out = 0               # next position to write (out <= j)
        heap: list = []
        cur: dict[int, float] = {}      # current weight of the vertices in T
        scanned = moved = 0
        while True:
            if not cur:
                while di < len(dirty) and dirty[di] < j:
                    di += 1
                if di == len(dirty):
                    break
                j = out = dirty[di]         # untouched gap: order and weights stay as they are
            if j < n and cnt.get(old[j], 0) > 0:
                u = old[j]                  # its weight grew: postpone it
                j += 1
                scanned += 1
                cur[u] = self._dv[u] + inc.pop(u)
                cnt.pop(u)
                heapq.heappush(heap, (cur[u], u))
                for y, c in adj[u].items():     # u is still present at the turn of every later vertex
                    if y not in cur and pos[y] >= j:
                        credit(y, c)
                continue
            while heap and (heap[0][1] not in cur or cur[heap[0][1]] != heap[0][0]):
                heapq.heappop(heap)
            if j < n and not (heap and heap[0][0] < self._dv[old[j]]):
                u = old[j]                  # unchanged weight and not larger than min(T): emit as before
                j += 1
                scanned += 1
                x = self._dv[u]
            else:
                x, u = heapq.heappop(heap)  # the smallest postponed vertex goes first
                del cur[u]
                for y, c in adj[u].items():
                    if y in cur:
                        cur[y] -= c
                        heapq.heappush(heap, (cur[y], y))
                    elif pos[y] >= j and y in cnt:
                        cnt[y] -= 1
                        if cnt[y] == 0:
                            del cnt[y], inc[y]
                        else:
                            inc[y] -= c
            if pos[u] != out:
                moved += 1
            # positions below ``j`` are never read again, so writing in place is safe; a vertex
            # that is still unscanned keeps its old position >= j until it is handled
            self._order_write(out, u, x)
            out += 1
        self.version += 1
        return {"scanned": scanned, "moved": moved, "seconds": 0.0}

    def _order_write(self, i, v, x):
        self._order[i] = v
        self._pos[v] = i
        self._dv[v] = x

    def order(self) -> np.ndarray:
        return np.array(self._order, dtype=np.int64)

    def delta(self) -> np.ndarray:
        return np.array([self._dv[v] for v in self._order], dtype=np.float64)

    def position(self) -> np.ndarray:
        return np.array(self._pos, dtype=np.int64)

    def vertex_weight(self) -> np.ndarray:
        return np.array(self._a, dtype=np.float64)

    def densest(self) -> tuple[int, float]:
        return best_suffix(self.delta())

    def neighbors(self, v: int):
        items = sorted(self._adj[v].items())
        return (np.array([k for k, _ in items], dtype=np.int64), np.array([c for _, c in items], dtype=np.float64))

    def flush(self) -> None:
        pass
