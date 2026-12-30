"""Spark layer: the Spark backend must give exactly the in-process results; streaming, the
GraphFrames baseline and the alert sinks work end to end. Skipped when no JVM is available."""
import shutil

import numpy as np
import pytest

pyspark = pytest.importorskip("pyspark")
if shutil.which("java") is None:
    pytest.skip("no Java runtime on PATH", allow_module_level=True)

from dspade.data import make_upi
from dspade.dist import DSpade, exact_peel
from dspade.spark.alerts import JsonlAlertSink, MongoAlertSink, make_alert_docs
from dspade.spark.backend import SparkBackend
from dspade.spark.session import make_session
from dspade.spark.streaming import run_stream, write_stream_files


@pytest.fixture(scope="module")
def spark():
    s = make_session("dspade-tests", master="local[2]", graphframes=True, driver_memory="1g", shuffle_partitions=4)
    yield s
    s.stop()


@pytest.fixture(scope="module")
def stream():
    return make_upi(n_users=3000, n_merchants=150, n_tx=30_000, n_rings=3, ring_size=20, seed=3)


def test_spark_backend_matches_inprocess(spark, stream, tmp_path):
    ref = DSpade(k=3, budget=64, partitioner="affinity", top_m=3)
    eng = DSpade(k=3, budget=64, partitioner="affinity", top_m=3,
                 backend=SparkBackend(spark, 3, str(tmp_path / "state")))
    for lo in range(0, 30_000, 5_000):
        sl = slice(lo, lo + 5_000)
        a = ref.process_batch(stream.src[sl], stream.dst[sl], stream.w[sl])
        b = eng.process_batch(stream.src[sl], stream.dst[sl], stream.w[sl])
        assert b.density == pytest.approx(a.density, rel=1e-12)
        assert np.array_equal(a.vertices, b.vertices)
        assert b.ub == pytest.approx(a.ub, rel=1e-12)
        assert b.covered == a.covered and b.n_candidates == a.n_candidates
        assert b.comm == a.comm


def test_streaming_job_writes_alerts(spark, stream, tmp_path):
    n_files = write_stream_files(str(tmp_path / "in"), stream.src, stream.dst, stream.w, stream.t, 6_000)
    assert n_files == 5 or n_files == 6
    eng = DSpade(k=2, budget=128, partitioner="affinity", top_m=3, max_size=100,
                 backend=SparkBackend(spark, 2, str(tmp_path / "state")))
    sink = JsonlAlertSink(str(tmp_path / "alerts.jsonl"))
    log = run_stream(spark, eng, str(tmp_path / "in"), str(tmp_path / "ckpt"), sink, "upi-test", 1, alert_density=1.0)
    assert len(log) == n_files
    assert sum(r["n_edges"] for r in log) == len(stream.src)
    assert sink.count > 0 and (tmp_path / "alerts.jsonl").stat().st_size > 0
    # the streamed result equals a replay of the same batches without Spark
    ref = DSpade(k=2, budget=128, partitioner="affinity", top_m=3, max_size=100)
    for lo in range(0, len(stream.src), 6_000):
        r = ref.process_batch(stream.src[lo:lo + 6_000], stream.dst[lo:lo + 6_000], stream.w[lo:lo + 6_000])
    assert log[-1]["density"] == pytest.approx(r.density, rel=1e-12)


def test_graphframes_baseline_bound(spark, stream):
    from dspade.spark.gf_baseline import bahmani_peel
    import pandas as pd
    m = 8_000
    pdf = pd.DataFrame({"src": stream.src[:m], "dst": stream.dst[:m], "w": stream.w[:m]})
    out = bahmani_peel(spark, spark.createDataFrame(pdf), eps=0.1)
    ex = exact_peel(stream.n_nodes, stream.src[:m], stream.dst[:m], stream.w[:m])
    # exact peeling is within a factor 2 of the optimum, Bahmani within 2(1+eps)
    assert out["density"] >= ex["density"] / (2 * 1.1) - 1e-9
    assert out["density"] <= ex["U"] + 1e-9
    assert out["rounds"] >= 1 and len(out["vertices"]) == out["size"]


def test_mongo_sink_is_idempotent(stream):
    mongomock = pytest.importorskip("mongomock")
    eng = DSpade(k=2, budget=128, top_m=3, max_size=100)
    res = eng.process_batch(stream.src, stream.dst, stream.w)
    docs = make_alert_docs(res, "upi-test", min_density=1.0)
    assert docs and all(d["size"] <= 100 for d in docs)
    sink = MongoAlertSink(client=mongomock.MongoClient())
    sink.write(docs)
    sink.write(docs)                      # a micro-batch delivered twice must not duplicate alerts
    assert sink.coll.count_documents({}) == len(docs)
    top = sink.coll.find_one(sort=[("density", -1)])
    assert top["accounts"] and top["certified_ratio"] <= 1.0


def test_mongo_sink_against_a_real_server(stream):
    """Runs only when MONGO_URI points at a MongoDB server (see README)."""
    import os
    import uuid
    uri = os.environ.get("MONGO_URI")
    if not uri:
        pytest.skip("MONGO_URI not set")
    eng = DSpade(k=2, budget=128, top_m=3, max_size=100)
    res = eng.process_batch(stream.src, stream.dst, stream.w)
    docs = make_alert_docs(res, "upi-test", min_density=1.0)
    name = "alerts_test_" + uuid.uuid4().hex[:8]
    sink = MongoAlertSink(uri, db="dspade_test", collection=name)
    try:
        sink.write(docs)
        sink.write(docs)
        assert sink.coll.count_documents({}) == len(docs)
        top = sink.coll.find_one(sort=[("density", -1)])
        assert top["accounts"] == [int(v) for v in res.communities[top["rank"]]["vertices"]]
        assert "stream_1_batch_id_1" in sink.coll.index_information()
    finally:
        sink.coll.drop()
        sink.close()
