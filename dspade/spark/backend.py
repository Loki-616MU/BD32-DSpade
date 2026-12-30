"""Spark execution backend: one Spark task per partition worker.

Worker state lives in ``store_root/p<pid>`` as memory-mapped arrays (see
:mod:`dspade.dist.store`), so a task re-attaches to its partition in O(1) and updates it in
place; nothing but the micro-batch payload and the bounded summaries crosses the network.
``store_root`` must be visible to every executor (a local directory in local mode, a shared
mount on a cluster).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from dspade.dist.partition import Payload


def _task_update(arg):
    from dspade.dist.worker import PartitionWorker
    pid, payload, budget, root, seq, lam = arg
    t0 = time.perf_counter()
    worker = PartitionWorker(pid, Path(root) / f"p{pid}")
    if int(worker.aux.meta["batches"]) < seq:      # at-least-once delivery -> apply a batch once
        stats = worker.update(payload)
    else:
        stats = {"scanned": 0, "moved": 0, "update_s": 0.0}
    summ = worker.summary(budget, lam)
    summ.update(stats)
    summ["task_s"] = time.perf_counter() - t0
    return pid, summ


def _task_edges(arg):
    from dspade.dist.worker import PartitionWorker
    pid, root, cand = arg
    t0 = time.perf_counter()
    worker = PartitionWorker(pid, Path(root) / f"p{pid}")
    s, d, w = worker.candidate_edges(cand.value)
    return pid, s, d, w, time.perf_counter() - t0


def _task_suffix(arg):
    from dspade.dist.worker import PartitionWorker
    pid, root, start = arg
    return PartitionWorker(pid, Path(root) / f"p{pid}").suffix_gids(start)


class SparkBackend:
    name = "spark"

    def __init__(self, spark, k: int, store_root: str):
        self.spark = spark
        self.sc = spark.sparkContext
        self.k = int(k)
        self.root = str(Path(store_root).resolve())
        Path(self.root).mkdir(parents=True, exist_ok=True)
        self.seq = {p: 0 for p in range(self.k)}

    def update(self, payloads: dict[int, Payload], budget: int, lam=None):
        if not payloads:
            return {}, []
        args = []
        for p, pl in payloads.items():
            self.seq[p] += 1
            args.append((p, pl, budget, self.root, self.seq[p], lam))
        res = self.sc.parallelize(args, len(args)).map(_task_update).collect()
        out = dict(res)
        return out, [s["task_s"] for s in out.values()]

    def candidate_edges(self, pids, cand_sorted: np.ndarray):
        if not pids:
            return [], []
        bc = self.sc.broadcast(cand_sorted)
        res = self.sc.parallelize([(p, self.root, bc) for p in pids], len(pids)).map(_task_edges).collect()
        bc.unpersist(blocking=False)
        return [(r[1], r[2], r[3]) for r in res], [r[4] for r in res]

    def suffix_gids(self, pid: int, start: int) -> np.ndarray:
        return self.sc.parallelize([(pid, self.root, start)], 1).map(_task_suffix).collect()[0]
