"""Edge-suspiciousness schemes of the Spade paper.

``DG``  dense subgraph (Charikar): every transaction counts 1.
``DW``  dense weighted subgraph: the transaction's own weight (amount-based, from the dataset).
``FD``  Fraudar: ``1 / log(deg(dst) + 5)``; a payment to a popular receiver counts less.

For FD the degree of the receiver grows while the stream is read. The Spade paper gives the
weight of the *new* edge only and does not say that earlier edges are re-weighted, and its
incremental lemma assumes fixed weights for existing edges. We therefore freeze the weight of
an edge at the moment it is inserted (degree of the receiver including that edge).
"""
from __future__ import annotations

import numpy as np
from numba import njit

SCHEMES = ("DG", "DW", "FD")


@njit(cache=True)
def _fraudar_frozen(dst, n, c):
    deg = np.zeros(n, dtype=np.int64)
    w = np.empty(dst.size, dtype=np.float64)
    for i in range(dst.size):
        deg[dst[i]] += 1
        w[i] = 1.0 / np.log(deg[dst[i]] + c)
    return w


def edge_weights(stream, scheme: str = "DW", c: float = 5.0) -> np.ndarray:
    scheme = scheme.upper()
    if scheme == "DG":
        return np.ones(stream.src.size, dtype=np.float64)
    if scheme == "DW":
        return np.asarray(stream.w, dtype=np.float64)
    if scheme == "FD":
        return _fraudar_frozen(np.asarray(stream.dst, dtype=np.int64), int(stream.n_nodes), float(c))
    raise ValueError(f"unknown scheme {scheme!r}; choose from {SCHEMES}")
