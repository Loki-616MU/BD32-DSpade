"""Per-vertex features read from a peeling state.

They cost one pass over the peeling order and need no labels, so a supervised model can use
the dense-subgraph structure that the peeler maintains anyway.
"""
from __future__ import annotations

import numpy as np

from dspade.core import IncPeeler

FEATURE_NAMES = ("delta", "core", "rank", "suffix_density", "in_densest")


def peel_features(p: IncPeeler, n: int | None = None) -> np.ndarray:
    """``(n, 5)`` float32 array, one row per vertex id.

    delta            peeling weight of the vertex at the moment it is removed (log1p)
    core             largest delta seen up to its removal: a weighted core number (log1p)
    rank             position in the peeling order, 0 = removed first, 1 = removed last
    suffix_density   density of the set that is left when the vertex is removed (log1p)
    in_densest       1 if the vertex belongs to the densest suffix
    Vertices the peeler has not seen yet (ids ``>= p.n``) get zeros.
    """
    m = p.n
    n = m if n is None else n
    out = np.zeros((n, 5), dtype=np.float32)
    if m == 0:
        return out
    order = p.order()                              # removed first ... removed last
    dv = p.removal_weight()
    d = dv[order]
    core = np.maximum.accumulate(d)
    left = np.arange(m, 0, -1, dtype=np.float64)   # vertices left, itself included
    sdens = np.cumsum(d[::-1])[::-1] / left
    start = int(np.argmax(sdens))
    out[order, 0] = np.log1p(d)
    out[order, 1] = np.log1p(core)
    out[order, 2] = np.arange(m, dtype=np.float64) / max(1, m - 1)
    out[order, 3] = np.log1p(sdens)
    out[order[start:], 4] = 1.0
    return out
