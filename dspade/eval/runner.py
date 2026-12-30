"""Experiment runners: replay a stream in micro-batches and compare

* exact peeling (static re-peel of everything seen so far; the reference of the brief),
* single-machine incremental peeling (the Spade reproduction, objective 1),
* DSpade (partition-aware incremental peeling, objective 2).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from numba import njit

from dspade.core.fast import IncPeeler, static_peel_fast
from dspade.core.reference import best_suffix
from dspade.dist import DSpade
from dspade.eval.metrics import jaccard, prf, union_vertices


@njit(cache=True)
def _relabel(src, dst, n):
    new = np.full(n, -1, dtype=np.int64)
    nxt = 0
    s = np.empty_like(src)
    d = np.empty_like(dst)
    for i in range(src.size):
        if new[src[i]] < 0:
            new[src[i]] = nxt
            nxt += 1
        if new[dst[i]] < 0:
            new[dst[i]] = nxt
            nxt += 1
        s[i] = new[src[i]]
        d[i] = new[dst[i]]
    return s, d, new, nxt


def first_appearance(src, dst, n_nodes, node_label=None):
    """Relabel vertices in order of first appearance, so the vertices seen after any prefix
    of the stream are exactly ``0..n_seen-1``. Returns ``(src, dst, n_used, node_label, old_of_new)``."""
    s, d, new, used = _relabel(np.asarray(src, np.int64), np.asarray(dst, np.int64), int(n_nodes))
    old_of_new = np.empty(used, dtype=np.int64)
    mask = new >= 0
    old_of_new[new[mask]] = np.flatnonzero(mask)
    lab = None if node_label is None else np.asarray(node_label)[old_of_new]
    return s, d, used, lab, old_of_new


def batch_bounds(m: int, batch_size: int, warmup: int = 0):
    """Slices of the stream: one warm-up batch (the initial graph), then micro-batches."""
    bounds = []
    if warmup > 0:
        bounds.append((0, min(warmup, m)))
    start = min(warmup, m)
    while start < m:
        bounds.append((start, min(m, start + batch_size)))
        start += batch_size
    return bounds


def run_accuracy(src, dst, w, node_label=None, *, k=4, budget=512, partitioner="affinity", batch_size=10_000,
                 warmup=0, top_m=1, max_size=None, alert_density=None, boundary_round=True, exact_every=1, max_batches=None,
                 single=True, store_root=None, seed=0, tag=None, exact_cache=None) -> pd.DataFrame:
    """Replay the stream and record, per micro-batch, the error against exact peeling.

    ``exact_cache`` (a dict) keeps the exact results per stream prefix, so several configurations
    replayed over the same batches pay for exact peeling once.

    ``src``/``dst`` must be first-appearance labelled (see :func:`first_appearance`).
    """
    eng = DSpade(k=k, budget=budget, partitioner=partitioner, top_m=top_m, boundary_round=boundary_round,
                 store_root=store_root, seed=seed, max_size=max_size, alert_density=alert_density)
    inc = IncPeeler() if single else None
    n_seen = 0
    rows = []
    bounds = batch_bounds(len(src), batch_size, warmup)
    if max_batches:
        bounds = bounds[:max_batches]
    for b, (lo, hi) in enumerate(bounds):
        s, d, x = src[lo:hi], dst[lo:hi], w[lo:hi]
        n_now = int(max(s.max(), d.max())) + 1 if hi > lo else n_seen
        n_now = max(n_now, n_seen)
        row = {"batch": b, "edges": hi, "batch_edges": hi - lo, "nodes": n_now, "k": k, "budget": budget,
               "partitioner": partitioner, "boundary_round": boundary_round}
        if tag is not None:
            row["tag"] = tag
        # --- DSpade
        res = eng.process_batch(s, d, x)
        row.update(g_hat=res.density, size_hat=res.size, ub=res.ub, cert_ratio=res.ratio, covered=res.covered,
                   theta=res.theta, U=res.U, U_H=res.U_H, chi_bar=res.chi_bar, local_best=res.local_best,
                   source=res.source, n_candidates=res.n_candidates, cut_fraction=res.cut_fraction)
        row.update({f"t_{key}": val for key, val in res.timings.items()})
        row.update({f"c_{key}": val for key, val in res.comm.items()})
        # --- single-machine incremental (Spade reproduction)
        if inc is not None:
            t0 = time.perf_counter()
            st = inc.apply(s, d, x, n_new=n_now - n_seen)
            _, g_inc = inc.densest()
            row.update(g_inc=g_inc, t_inc=time.perf_counter() - t0, inc_scanned=int(st.get("scanned", 0)))
        # --- exact peeling of everything seen so far
        if exact_every and (b % exact_every == 0 or b == len(bounds) - 1):
            if exact_cache is not None and hi in exact_cache:
                g_ex, s_ex, ub_ex, t_ex = exact_cache[hi]
            else:
                t0 = time.perf_counter()
                ex = static_peel_fast(n_now, src[:hi], dst[:hi], w[:hi])
                start, g_ex = best_suffix(ex.delta)
                t_ex = time.perf_counter() - t0
                s_ex, ub_ex = ex.order[start:].copy(), float(ex.delta.max())
                if exact_cache is not None:
                    exact_cache[hi] = (g_ex, s_ex, ub_ex, t_ex)
            row["t_exact"] = t_ex
            row.update(g_exact=g_ex, size_exact=int(s_ex.size), ratio=res.density / g_ex if g_ex > 0 else 1.0,
                       jaccard=jaccard(res.vertices, s_ex), ub_exact=ub_ex)
            if inc is not None:
                row["ratio_inc"] = row["g_inc"] / g_ex if g_ex > 0 else 1.0
            if node_label is not None:
                seen = np.zeros(node_label.size, dtype=bool)
                seen[:n_now] = True
                pe = prf(s_ex, node_label, seen)
                row.update(f1_exact=pe["f1"], p_exact=pe["precision"], r_exact=pe["recall"])
        if node_label is not None:
            seen = np.zeros(node_label.size, dtype=bool)
            seen[:n_now] = True
            ph = prf(union_vertices(res.communities), node_label, seen)
            row.update(f1_hat=ph["f1"], p_hat=ph["precision"], r_hat=ph["recall"])
        n_seen = n_now
        rows.append(row)
    return pd.DataFrame(rows)


def run_latency(src, dst, w, *, batch_size, warmup, k=4, budget=512, partitioner="affinity", max_batches=50,
                static_every=10, backend=None, store_root=None, tag=None) -> pd.DataFrame:
    """Per-batch latency of static re-peeling, single-machine incremental and DSpade."""
    eng = DSpade(k=k, budget=budget, partitioner=partitioner, backend=backend, store_root=store_root)
    inc = IncPeeler()
    n_seen = 0
    rows = []
    bounds = batch_bounds(len(src), batch_size, warmup)[:max_batches + (1 if warmup else 0)]
    for b, (lo, hi) in enumerate(bounds):
        s, d, x = src[lo:hi], dst[lo:hi], w[lo:hi]
        n_now = max(int(max(s.max(), d.max())) + 1, n_seen)
        t0 = time.perf_counter()
        res = eng.process_batch(s, d, x)
        t_ds = time.perf_counter() - t0
        t0 = time.perf_counter()
        inc.apply(s, d, x, n_new=n_now - n_seen)
        inc.densest()
        t_inc = time.perf_counter() - t0
        row = {"batch": b, "warmup": bool(warmup and b == 0), "edges": hi, "batch_edges": hi - lo, "nodes": n_now,
               "k": k, "budget": budget, "partitioner": partitioner, "t_dspade": t_ds, "t_inc": t_inc,
               "g_hat": res.density, "cert_ratio": res.ratio, "covered": res.covered}
        row.update({f"t_{key}": val for key, val in res.timings.items()})
        row.update({f"c_{key}": val for key, val in res.comm.items()})
        if static_every and b % static_every == 0:
            t0 = time.perf_counter()
            ex = static_peel_fast(n_now, src[:hi], dst[:hi], w[:hi])
            best_suffix(ex.delta)
            row["t_static"] = time.perf_counter() - t0
        if tag is not None:
            row["tag"] = tag
        n_seen = n_now
        rows.append(row)
    return pd.DataFrame(rows)
