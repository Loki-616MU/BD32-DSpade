"""DSpade driver: route -> local update -> boundary round -> coordinate.

The driver is independent of where the partition workers run. A *backend* executes the three
worker calls; :class:`InProcessBackend` runs them in this process (used for tests, for the
accuracy study and as the reference for the Spark backend in ``dspade.spark``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from dspade.dist.coordinator import peel_candidates
from dspade.dist.partition import Payload, Router
from dspade.dist.worker import PartitionWorker, aggregate_pairs


class InProcessBackend:
    """Workers are objects in the driver process, executed one after another.

    Per-worker times are recorded, so both the sequential total and the time a cluster with one
    core per partition would need (the maximum) can be reported.
    """
    name = "inprocess"

    def __init__(self, k: int, store_root: str | None = None):
        self.k = k
        root = Path(store_root) if store_root else None
        self.workers = [PartitionWorker(p, None if root is None else root / f"p{p}") for p in range(k)]

    def update(self, payloads: dict[int, Payload], budget: int, lam=None) -> tuple[dict[int, dict], list[float]]:
        out, times = {}, []
        for p, pl in payloads.items():
            t0 = time.perf_counter()
            stats = self.workers[p].update(pl)
            summ = self.workers[p].summary(budget, lam)
            summ.update(stats)
            out[p] = summ
            times.append(time.perf_counter() - t0)
        return out, times

    def candidate_edges(self, pids: list[int], cand_sorted: np.ndarray):
        parts, times = [], []
        for p in pids:
            t0 = time.perf_counter()
            parts.append(self.workers[p].candidate_edges(cand_sorted))
            times.append(time.perf_counter() - t0)
        return parts, times

    def suffix(self, pid: int, start: int) -> tuple[np.ndarray, float]:
        return self.workers[pid].suffix(start)


@dataclass
class BatchResult:
    batch_id: int
    n_edges: int
    density: float                 # g(S_hat): true density of the reported set
    size: int
    vertices: np.ndarray           # global ids of S_hat
    source: str                    # "coordinator" or "local:<pid>"
    ub: float                      # certified upper bound on g*  (Theorem 5.1)
    ratio: float                   # certified ratio  g(S_hat) / ub  <= g(S_hat) / g*
    covered: bool                  # theta < g(S_hat): same 1/2 guarantee as exact peeling (Theorem 5.2)
    theta: float
    U: float
    U_H: float
    chi_bar: float                 # loss term of the communication-free bound (Theorem 3)
    local_best: float              # max_p L_p
    n_candidates: int
    cut_fraction: float
    communities: list = field(default_factory=list)
    comm: dict = field(default_factory=dict)       # records sent, by step (Theorem 7)
    timings: dict = field(default_factory=dict)    # seconds


class DSpade:
    def __init__(self, k: int = 4, budget: int = 512, partitioner: str = "affinity", backend=None,
                 store_root: str | None = None, top_m: int = 1, min_density: float = 0.0,
                 eps: float = 0.1, seed: int = 0, boundary_round: bool = True,
                 max_size: int | None = None, alert_density: float | None = None):
        self.k = int(k)
        self.budget = int(budget)
        self.router = Router(self.k, partitioner, eps=eps, seed=seed)
        self.backend = backend if backend is not None else InProcessBackend(self.k, store_root)
        self.top_m = int(top_m)
        self.min_density = float(min_density)
        self.boundary_round = bool(boundary_round)
        self.max_size = max_size
        self.alert_density = alert_density     # threshold mode for candidates (Theorem 4)
        self.summaries: dict[int, dict] = {}
        self.batch_id = 0
        self.last: BatchResult | None = None

    def process_batch(self, src, dst, w) -> BatchResult:
        t_all = time.perf_counter()
        tm, comm = {}, {}
        w = np.asarray(w, dtype=np.float64)
        if w.size and not (np.isfinite(w).all() and w.min() > 0.0):
            raise ValueError("edge weights must be finite and > 0 (the peeling model needs c_uv > 0)")
        # 1. route ------------------------------------------------------------------
        t0 = time.perf_counter()
        payloads = self.router.route(src, dst, w)
        tm["route"] = time.perf_counter() - t0
        comm["route_records"] = int(sum(pl.records() for pl in payloads.values()))
        # 2. local incremental update (round 1) ---------------------------------------
        t0 = time.perf_counter()
        summ, times = self.backend.update(payloads, self.budget, self.alert_density)
        tm["local_wall"] = time.perf_counter() - t0
        tm["local_sum"] = float(sum(times))
        tm["local_max"] = float(max(times)) if times else 0.0
        self.summaries.update(summ)
        comm["summary_records"] = int(sum(s["cand_gid"].size + 8 for s in summ.values() if s["n"]))
        live = [s for s in self.summaries.values() if s["n"]]
        U = max((s["U"] for s in live), default=0.0)
        theta = max((s["theta"] for s in live), default=0.0)
        chi_bar = max((s["chi_bar"] for s in live), default=0.0)
        best_local = max(live, key=lambda s: s["L"], default=None)
        # 3. boundary round (round 2) -------------------------------------------------
        coord = {"vertices": np.empty(0, np.int64), "density": 0.0, "U_H": 0.0, "communities": []}
        n_cand = 0
        tm["boundary_wall"] = tm["boundary_sum"] = tm["boundary_max"] = tm["coordinate"] = 0.0
        comm["broadcast_records"] = comm["edge_records"] = 0
        if self.boundary_round and live:
            cand_gid = np.concatenate([s["cand_gid"] for s in live])
            cand_a = np.concatenate([s["cand_a"] for s in live])
            order = np.argsort(cand_gid, kind="stable")
            cand_gid, cand_a = cand_gid[order], cand_a[order]
            n_cand = int(cand_gid.size)
            pids = [s["pid"] for s in live]
            t0 = time.perf_counter()
            parts, times = self.backend.candidate_edges(pids, cand_gid)
            tm["boundary_wall"] = time.perf_counter() - t0
            tm["boundary_sum"] = float(sum(times))
            tm["boundary_max"] = float(max(times)) if times else 0.0
            comm["broadcast_records"] = n_cand * len(pids)
            comm["edge_records"] = int(sum(p[0].size for p in parts))
            t0 = time.perf_counter()
            es = np.concatenate([p[0] for p in parts]) if parts else np.empty(0, np.int64)
            ed = np.concatenate([p[1] for p in parts]) if parts else np.empty(0, np.int64)
            ew = np.concatenate([p[2] for p in parts]) if parts else np.empty(0, np.float64)
            es, ed, ew = aggregate_pairs(es, ed, ew)
            coord = peel_candidates(cand_gid, cand_a, es, ed, ew, self.top_m, self.min_density,
                                    max_size=self.max_size)
            tm["coordinate"] = time.perf_counter() - t0
        # 4. answer and certificate ---------------------------------------------------
        local_best = best_local["L"] if best_local else 0.0
        use_local = best_local is not None and (local_best > coord["density"] or coord["vertices"].size == 0)
        if use_local:
            # the true density of the local set, recomputed from its own edges (Theorem 1)
            vertices, density = self.backend.suffix(best_local["pid"], best_local["L_start"])
            use_local = density > coord["density"] or coord["vertices"].size == 0
        if use_local:
            vertices = np.sort(vertices)
            density, source = float(density), f"local:{best_local['pid']}"
            communities = [c for c in coord["communities"] if not np.isin(c["vertices"], vertices).any()]
            if self.max_size is None or vertices.size <= self.max_size:
                communities = [{"vertices": vertices, "density": density}] + communities
            communities = communities[:max(self.top_m, 1)]
        else:
            vertices, density, source = coord["vertices"], float(coord["density"]), "coordinator"
            communities = coord["communities"]
        if self.boundary_round:
            ub = min(U, max(theta, coord["U_H"]))
            covered = bool(theta < density)
        else:
            ub, covered = U, False
        tm["total"] = time.perf_counter() - t_all
        # time a cluster with one core per partition would need (workers run in parallel)
        tm["parallel_est"] = tm["route"] + tm["local_max"] + tm["boundary_max"] + tm["coordinate"]
        self.batch_id += 1
        self.last = BatchResult(
            batch_id=self.batch_id, n_edges=int(np.asarray(src).size), density=density, size=int(vertices.size),
            vertices=vertices, source=source, ub=float(ub), ratio=float(density / ub) if ub > 0 else 1.0,
            covered=covered, theta=float(theta), U=float(U), U_H=float(coord["U_H"]), chi_bar=float(chi_bar),
            local_best=float(local_best), n_candidates=n_cand, cut_fraction=self.router.cut_fraction,
            communities=communities, comm=comm, timings=tm)
        return self.last
