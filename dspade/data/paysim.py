"""Loader for the PaySim mobile-money fraud CSV dataset (ealaxi/paysim1)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dspade.data.stream import EdgeStream, compute_weights

DEFAULT_TYPES: tuple[str, ...] = ("TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT", "CASH_IN")
_USECOLS = ["step", "type", "amount", "nameOrig", "nameDest", "isFraud"]


def _map_edge_endpoints(
    orig_arr: np.ndarray, dest_arr: np.ndarray, vocab: dict[str, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Assign dense int64 node IDs in stream order of first appearance.

    For each transaction ``(orig, dest)``, ``orig`` is registered before ``dest``.
    """
    n = len(orig_arr)
    src = np.empty(n, dtype=np.int64)
    dst = np.empty(n, dtype=np.int64)
    next_id = len(vocab)
    for i in range(n):
        o = orig_arr[i]
        oid = vocab.get(o)
        if oid is None:
            oid = next_id
            vocab[o] = oid
            next_id += 1
        src[i] = oid

        d = dest_arr[i]
        did = vocab.get(d)
        if did is None:
            did = next_id
            vocab[d] = did
            next_id += 1
        dst[i] = did
    return src, dst


def _remap_first_appearance(
    src: np.ndarray, dst: np.ndarray, n_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Remap dense node IDs so they appear in order 0, 1, 2, ... along (src, dst)."""
    remap = np.full(n_nodes, -1, dtype=np.int64)
    next_id = 0
    new_src = np.empty_like(src)
    new_dst = np.empty_like(dst)
    for i in range(len(src)):
        s = int(src[i])
        ns = int(remap[s])
        if ns < 0:
            ns = next_id
            remap[s] = ns
            next_id += 1
        new_src[i] = ns

        d = int(dst[i])
        nd = int(remap[d])
        if nd < 0:
            nd = next_id
            remap[d] = nd
            next_id += 1
        new_dst[i] = nd
    return new_src, new_dst


def load_paysim(
    csv_path: str | os.PathLike[str],
    sample_frac: float | None = None,
    max_rows: int | None = None,
    weight: str = "log_amount",
    types: Sequence[str] = DEFAULT_TYPES,
    seed: int = 0,
    chunksize: int = 250_000,
) -> EdgeStream:
    """Load PaySim ``PS_20174392719_1491204439457_log.csv`` into an ``EdgeStream``.

    Reads in chunks to bound peak memory. Accounts (``nameOrig`` and ``nameDest``)
    are mapped to dense integer IDs in order of first appearance in the cleaned stream.
    Self-transfers are dropped; zero/non-positive amount rows are dropped for
    ``weight="amount"`` and ``weight="log_amount"``.
    """
    if weight not in ("unit", "amount", "log_amount"):
        raise ValueError(
            f"Unsupported weight mode {weight!r}; expected 'unit', 'amount', or 'log_amount'"
        )
    if sample_frac is not None:
        if not (0.0 < sample_frac <= 1.0):
            raise ValueError(f"sample_frac must be in (0, 1], got {sample_frac}")
    if max_rows is not None and max_rows < 0:
        raise ValueError(f"max_rows must be >= 0, got {max_rows}")
    if chunksize < 1:
        raise ValueError(f"chunksize must be >= 1, got {chunksize}")

    types_tuple = tuple(types)
    type_set = set(types_tuple)
    rng = np.random.default_rng(seed)

    vocab: dict[str, int] = {}
    src_chunks: list[np.ndarray] = []
    dst_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    t_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []

    rows_raw = 0
    rows_dropped_type = 0
    rows_dropped_self = 0
    rows_dropped_zero = 0
    rows_dropped_sample = 0

    reader = pd.read_csv(
        csv_path,
        usecols=_USECOLS,
        dtype={
            "step": np.int64,
            "type": str,
            "amount": np.float64,
            "nameOrig": str,
            "nameDest": str,
            "isFraud": np.int8,
        },
        chunksize=chunksize,
    )

    for chunk in reader:
        if max_rows is not None:
            remaining = max_rows - rows_raw
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining]

        rows_raw += len(chunk)
        if len(chunk) == 0:
            continue

        # 1. Transaction type filter
        type_mask = chunk["type"].isin(type_set).to_numpy()
        rows_dropped_type += int(len(chunk) - np.count_nonzero(type_mask))
        if not np.any(type_mask):
            continue
        chunk = chunk.loc[type_mask]

        # 2. Drop self-transfers
        orig_arr = chunk["nameOrig"].to_numpy()
        dest_arr = chunk["nameDest"].to_numpy()
        self_mask = orig_arr != dest_arr
        rows_dropped_self += int(len(orig_arr) - np.count_nonzero(self_mask))
        if not np.any(self_mask):
            continue

        # 3. Compute weights and drop zero/non-positive amount rows when required
        amt_arr = chunk["amount"].to_numpy(dtype=np.float64, copy=False)[self_mask]
        step_arr = chunk["step"].to_numpy(dtype=np.int64, copy=False)[self_mask]
        fraud_arr = chunk["isFraud"].to_numpy(dtype=np.int8, copy=False)[self_mask]
        orig_arr = orig_arr[self_mask]
        dest_arr = dest_arr[self_mask]

        w_arr, w_keep = compute_weights(amt_arr, weight)
        rows_dropped_zero += int(len(amt_arr) - np.count_nonzero(w_keep))
        if w_arr.size == 0:
            continue
        if not np.all(w_keep):
            step_arr = step_arr[w_keep]
            fraud_arr = fraud_arr[w_keep]
            orig_arr = orig_arr[w_keep]
            dest_arr = dest_arr[w_keep]

        # 4. Reproducible stream-order-preserving sampling
        if sample_frac is not None and sample_frac < 1.0:
            s_keep = rng.random(w_arr.size) < sample_frac
            rows_dropped_sample += int(w_arr.size - np.count_nonzero(s_keep))
            if not np.any(s_keep):
                continue
            w_arr = w_arr[s_keep]
            step_arr = step_arr[s_keep]
            fraud_arr = fraud_arr[s_keep]
            orig_arr = orig_arr[s_keep]
            dest_arr = dest_arr[s_keep]

        src_c, dst_c = _map_edge_endpoints(orig_arr, dest_arr, vocab)
        src_chunks.append(src_c)
        dst_chunks.append(dst_c)
        w_chunks.append(w_arr)
        t_chunks.append(step_arr.astype(np.int64, copy=False))
        y_chunks.append(fraud_arr.astype(np.int8, copy=False))

    n_nodes = len(vocab)
    if src_chunks:
        src = np.concatenate(src_chunks)
        dst = np.concatenate(dst_chunks)
        w = np.concatenate(w_chunks)
        t = np.concatenate(t_chunks)
        edge_label = np.concatenate(y_chunks)
    else:
        src = np.empty(0, dtype=np.int64)
        dst = np.empty(0, dtype=np.int64)
        w = np.empty(0, dtype=np.float64)
        t = np.empty(0, dtype=np.int64)
        edge_label = np.empty(0, dtype=np.int8)

    resorted = False
    if t.size > 1 and np.any(t[1:] < t[:-1]):
        order = np.argsort(t, kind="stable")
        src = src[order]
        dst = dst[order]
        w = w[order]
        t = t[order]
        edge_label = edge_label[order]
        src, dst = _remap_first_appearance(src, dst, n_nodes)
        resorted = True

    node_label = np.zeros(n_nodes, dtype=np.int8)
    if edge_label.size > 0:
        fraud_mask = edge_label == 1
        if np.any(fraud_mask):
            node_label[src[fraud_mask]] = 1
            node_label[dst[fraud_mask]] = 1

    meta: dict[str, Any] = {
        "source": str(csv_path),
        "weight": weight,
        "types": types_tuple,
        "sample_frac": sample_frac,
        "max_rows": max_rows,
        "seed": int(seed),
        "rows_before_cleaning": int(rows_raw),
        "rows_after_cleaning": int(src.size),
        "rows_dropped_type": int(rows_dropped_type),
        "rows_dropped_self_transfer": int(rows_dropped_self),
        "rows_dropped_zero_amount": int(rows_dropped_zero),
        "rows_dropped_sample": int(rows_dropped_sample),
        "resorted_by_time": resorted,
    }

    return EdgeStream(
        name="paysim",
        n_nodes=n_nodes,
        src=src,
        dst=dst,
        w=w,
        t=t,
        edge_label=edge_label,
        node_label=node_label,
        node_x=None,
        meta=meta,
    )
