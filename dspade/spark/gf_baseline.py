"""Static distributed peeling on GraphFrames (baseline).

Bahmani, Kumar and Vassilvitskii (PVLDB 2012): in every round remove *all* vertices whose
weighted degree is at most ``2 (1 + eps)`` times the current density. This needs
``O(log_{1+eps} n)`` rounds and returns a ``2 (1 + eps)``-approximation. It recomputes from
scratch, so it is what a Spark user would run without an incremental algorithm; DSpade is
compared against it for latency.
"""
from __future__ import annotations

import time


def bahmani_peel(spark, edges, eps: float = 0.1, max_rounds: int = 200, collect_vertices: bool = True) -> dict:
    """``edges``: DataFrame with columns ``src``, ``dst`` (long) and ``w`` (double)."""
    from graphframes import GraphFrame
    from graphframes.lib import AggregateMessages as AM
    from pyspark.sql import functions as F

    t0 = time.perf_counter()
    e = (edges.where(F.col("src") != F.col("dst"))
         .select(F.least("src", "dst").alias("src"), F.greatest("src", "dst").alias("dst"), "w")
         .groupBy("src", "dst").agg(F.sum("w").alias("w")).localCheckpoint())
    v = e.select(F.col("src").alias("id")).union(e.select(F.col("dst").alias("id"))).distinct().localCheckpoint()
    best = {"density": 0.0, "size": 0, "round": -1, "v": None}
    rounds = 0
    history = []
    while rounds < max_rounds:
        n = v.count()
        if n == 0:
            break
        f = e.agg(F.sum("w")).first()[0] or 0.0
        dens = f / n
        history.append((rounds, n, dens))
        if dens > best["density"]:
            best = {"density": float(dens), "size": int(n), "round": rounds, "v": v}
        if f == 0.0:
            break
        g = GraphFrame(v, e)
        wd = g.aggregateMessages([F.sum(AM.msg).alias("wd")], sendToSrc=[AM.edge["w"]], sendToDst=[AM.edge["w"]])
        thr = 2.0 * (1.0 + eps) * dens
        v = wd.where(F.col("wd") > thr).select("id").localCheckpoint()
        e = (e.join(v.withColumnRenamed("id", "src"), "src", "left_semi")
              .join(v.withColumnRenamed("id", "dst"), "dst", "left_semi")
              .select("src", "dst", "w").localCheckpoint())
        rounds += 1
    out = {"density": best["density"], "size": best["size"], "rounds": rounds, "best_round": best["round"],
           "history": history, "seconds": time.perf_counter() - t0}
    if collect_vertices and best["v"] is not None:
        out["vertices"] = sorted(r[0] for r in best["v"].collect())
    return out
