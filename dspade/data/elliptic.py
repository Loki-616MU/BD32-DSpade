"""Loader for the Elliptic Bitcoin transaction graph dataset."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dspade.data.stream import EdgeStream


def load_elliptic(
    dir_path: str | os.PathLike[str],
    weight: str = "unit",
) -> EdgeStream:
    """Load the Elliptic Bitcoin dataset from ``dir_path`` into an ``EdgeStream``.

    Expects the three standard CSV files in ``dir_path``:
    - ``elliptic_txs_features.csv`` (no header: col 0 = txId, col 1 = time step 1..49,
      remaining columns = 165 anonymized features)
    - ``elliptic_txs_classes.csv`` (``txId,class`` with ``"1"`` illicit, ``"2"`` licit,
      ``"unknown"``)
    - ``elliptic_txs_edgelist.csv`` (``txId1,txId2``)
    """
    if weight != "unit":
        raise ValueError(
            f"Unsupported weight mode {weight!r} for Elliptic; only 'unit' is supported "
            "(features are standardized and contain no raw transaction amount)"
        )

    base = Path(dir_path)
    features_path = base / "elliptic_txs_features.csv"
    classes_path = base / "elliptic_txs_classes.csv"
    edges_path = base / "elliptic_txs_edgelist.csv"

    for p in (features_path, classes_path, edges_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required Elliptic file not found: {p}")

    feat_df = pd.read_csv(features_path, header=None)
    if feat_df.shape[1] < 3:
        raise ValueError(
            f"elliptic_txs_features.csv must have at least 3 columns "
            f"(txId, time_step, features...), got {feat_df.shape[1]}"
        )

    tx_ids = feat_df.iloc[:, 0].astype(str).to_numpy()
    tx_index = pd.Index(tx_ids)
    if not tx_index.is_unique:
        raise ValueError("Duplicate txId values found in elliptic_txs_features.csv")

    n_nodes = len(tx_ids)
    node_time = feat_df.iloc[:, 1].to_numpy(dtype=np.int64, copy=True)
    node_x = feat_df.iloc[:, 2:].to_numpy(dtype=np.float32, copy=True)

    # Classes: "1" = illicit -> 1, "2" = licit -> 0, "unknown" -> -1
    classes_df = pd.read_csv(classes_path, dtype={"txId": str, "class": str})
    node_label = np.full(n_nodes, -1, dtype=np.int8)
    cls_idx = tx_index.get_indexer(classes_df["txId"].to_numpy())
    cls_vals_raw = classes_df["class"].astype(str).str.strip().to_numpy()
    valid_cls = cls_idx >= 0
    n_classes_unmatched = int(len(cls_idx) - np.count_nonzero(valid_cls))
    if np.any(valid_cls):
        mapped = np.full(np.count_nonzero(valid_cls), -1, dtype=np.int8)
        raw_valid = cls_vals_raw[valid_cls]
        mapped[raw_valid == "1"] = 1
        mapped[raw_valid == "2"] = 0
        node_label[cls_idx[valid_cls]] = mapped

    # Edges: directed flow txId1 -> txId2
    edges_df = pd.read_csv(edges_path, dtype={"txId1": str, "txId2": str})
    n_edges_raw = len(edges_df)
    src_raw = tx_index.get_indexer(edges_df["txId1"].to_numpy())
    dst_raw = tx_index.get_indexer(edges_df["txId2"].to_numpy())

    present_mask = (src_raw >= 0) & (dst_raw >= 0)
    n_dropped_missing = int(n_edges_raw - np.count_nonzero(present_mask))
    src = src_raw[present_mask].astype(np.int64, copy=False)
    dst = dst_raw[present_mask].astype(np.int64, copy=False)

    non_self = src != dst
    n_dropped_self = int(src.size - np.count_nonzero(non_self))
    src = src[non_self]
    dst = dst[non_self]

    if src.size > 0:
        t = np.maximum(node_time[src], node_time[dst]).astype(np.int64, copy=False)
        order = np.argsort(t, kind="stable")
        src = src[order]
        dst = dst[order]
        t = t[order]

        ls = node_label[src]
        ld = node_label[dst]
        edge_label = np.full(src.size, -1, dtype=np.int8)
        edge_label[(ls == 0) & (ld == 0)] = 0
        edge_label[(ls == 1) | (ld == 1)] = 1
        w = np.ones(src.size, dtype=np.float64)
    else:
        t = np.empty(0, dtype=np.int64)
        edge_label = np.empty(0, dtype=np.int8)
        w = np.empty(0, dtype=np.float64)

    meta: dict[str, Any] = {
        "source": str(base),
        "weight": weight,
        "node_time": node_time,
        "n_features": int(node_x.shape[1]),
        "n_edges_raw": int(n_edges_raw),
        "n_edges_dropped_missing": n_dropped_missing,
        "n_edges_dropped_self_loop": n_dropped_self,
        "n_classes_unmatched": n_classes_unmatched,
    }

    return EdgeStream(
        name="elliptic",
        n_nodes=n_nodes,
        src=src,
        dst=dst,
        w=w,
        t=t,
        edge_label=edge_label,
        node_label=node_label,
        node_x=node_x,
        meta=meta,
    )
