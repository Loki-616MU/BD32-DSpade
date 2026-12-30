"""Structured Streaming job: transaction files -> micro-batches -> DSpade -> alerts.

A producer drops Parquet files of transactions into a directory. The streaming query reads
``max_files_per_trigger`` files per micro-batch and hands each micro-batch to
:meth:`DSpade.process_batch`; the dense communities found are written to the alert sink.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from dspade.spark.alerts import make_alert_docs

SCHEMA = "seq long, src long, dst long, w double, t long"


def write_stream_files(out_dir: str, src, dst, w, t, edges_per_file: int) -> int:
    """Replay a dataset as a directory of Parquet files (the stream source)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    m = len(src)
    n_files = 0
    for start in range(0, m, edges_per_file):
        end = min(m, start + edges_per_file)
        pd.DataFrame({"seq": np.arange(start, end, dtype=np.int64), "src": src[start:end], "dst": dst[start:end],
                      "w": np.asarray(w[start:end], dtype=np.float64), "t": t[start:end]}
                     ).to_parquet(out / f"part-{n_files:06d}.parquet", index=False)
        n_files += 1
    return n_files


def run_stream(spark, engine, input_dir: str, checkpoint_dir: str, sink=None, stream_name: str = "stream",
               max_files_per_trigger: int = 1, alert_density: float = 0.0, on_batch=None) -> list[dict]:
    """Run the query until the files present are consumed (``Trigger.AvailableNow``).

    Returns one log row per micro-batch. ``on_batch(result, row)`` is called after each batch.
    """
    log: list[dict] = []
    state = {"last_epoch": -1}

    def handle(df, epoch_id):
        if epoch_id <= state["last_epoch"]:          # foreachBatch is at-least-once
            return
        t0 = time.perf_counter()
        pdf = df.toPandas().sort_values("seq")
        t_collect = time.perf_counter() - t0
        if len(pdf) == 0:
            return
        res = engine.process_batch(pdf["src"].to_numpy(np.int64), pdf["dst"].to_numpy(np.int64),
                                   pdf["w"].to_numpy(np.float64))
        docs = make_alert_docs(res, stream_name, alert_density)
        t1 = time.perf_counter()
        n_alerts = sink.write(docs) if sink is not None else 0
        row = {"epoch": int(epoch_id), "n_edges": int(len(pdf)), "density": res.density, "size": res.size,
               "ub": res.ub, "ratio": res.ratio, "covered": res.covered, "source": res.source,
               "n_candidates": res.n_candidates, "cut_fraction": res.cut_fraction, "alerts": n_alerts,
               "collect_s": t_collect, "sink_s": time.perf_counter() - t1,
               "batch_s": time.perf_counter() - t0, **{f"t_{k}": v for k, v in res.timings.items()},
               **{f"c_{k}": v for k, v in res.comm.items()}}
        log.append(row)
        state["last_epoch"] = epoch_id
        if on_batch is not None:
            on_batch(res, row)

    query = (spark.readStream.schema(SCHEMA).option("maxFilesPerTrigger", max_files_per_trigger)
             .parquet(input_dir).writeStream.foreachBatch(handle)
             .option("checkpointLocation", checkpoint_dir).trigger(availableNow=True).start())
    query.awaitTermination()
    return log
