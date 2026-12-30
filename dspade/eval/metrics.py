"""Metrics of the BD-32 study: error versus exact peeling and detection quality."""
from __future__ import annotations

import numpy as np


def set_density(vertices, src, dst, w, a=None) -> float:
    """True density g(S) of a vertex set, computed from the edge list (independent check)."""
    vertices = np.asarray(vertices, dtype=np.int64)
    if vertices.size == 0:
        return 0.0
    n = int(max(vertices.max(), src.max() if len(src) else 0, dst.max() if len(dst) else 0)) + 1
    inside = np.zeros(n, dtype=bool)
    inside[vertices] = True
    loop = src == dst
    f = float(w[inside[src] & inside[dst] & ~loop].sum()) + float(w[loop & inside[src]].sum())
    if a is not None:
        f += float(np.asarray(a)[vertices].sum())
    return f / vertices.size


def jaccard(a, b) -> float:
    a, b = np.unique(a), np.unique(b)
    if a.size == 0 and b.size == 0:
        return 1.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / (a.size + b.size - inter)


def prf(pred_nodes, node_label, seen=None) -> dict:
    """Precision, recall and F1 of the fraud class over labelled nodes (label -1 is ignored).

    ``seen`` (bool mask) restricts the evaluation to nodes that have appeared in the stream.
    """
    node_label = np.asarray(node_label)
    pred = np.zeros(node_label.size, dtype=bool)
    pred_nodes = np.asarray(pred_nodes, dtype=np.int64)
    pred[pred_nodes[pred_nodes < node_label.size]] = True
    known = node_label >= 0
    if seen is not None:
        known &= seen
    tp = int((pred & known & (node_label == 1)).sum())
    fp = int((pred & known & (node_label == 0)).sum())
    fn = int((~pred & known & (node_label == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def union_vertices(communities) -> np.ndarray:
    if not communities:
        return np.empty(0, np.int64)
    return np.unique(np.concatenate([np.asarray(c["vertices"], dtype=np.int64) for c in communities]))
