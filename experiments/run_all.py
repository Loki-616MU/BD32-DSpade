"""Run the BD-32 study and write one CSV per experiment.

    python experiments/run_all.py --profile quick --datasets upi --out experiments/results/local
    python experiments/run_all.py --profile full --datasets upi,paysim,elliptic \
        --paysim /kaggle/input/.../PS_20174392719_1491204439457_log.csv \
        --elliptic /kaggle/input/.../elliptic_bitcoin_dataset --out /kaggle/working/results

Experiments
  e1  reproduction of Spade on one machine: static peeling vs incremental peeling (DG, DW, FD)
  e2  error versus exact peeling: partitions, budget, partitioner, boundary round
  e3  per-batch latency: static, single-machine incremental, DSpade (in-process and Spark)
  e4  scalability with graph size and with cores (Spark), GraphFrames static baseline
  e5  end-to-end Structured Streaming job with alerts
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dspade.core import IncPeeler, static_peel_fast  # noqa: E402
from dspade.data import load_elliptic, load_paysim, make_upi  # noqa: E402
from dspade.dist import DSpade  # noqa: E402
from dspade.eval.metrics import prf, union_vertices  # noqa: E402
from dspade.eval.runner import batch_bounds, first_appearance, run_accuracy, run_latency  # noqa: E402
from dspade.eval.weights import edge_weights  # noqa: E402

PROFILES = {
    "quick": dict(upi_tx=300_000, upi_users=30_000, upi_merch=1_500, paysim_rows=300_000, e1_batches=40,
                  acc_batches=20, lat_batches=15, scale_tx=[200_000, 500_000], cores=[1, 2], gf_edges=[50_000]),
    "full": dict(upi_tx=2_000_000, upi_users=200_000, upi_merch=10_000, paysim_rows=None, e1_batches=200,
                 acc_batches=40, lat_batches=30, scale_tx=[1_000_000, 2_000_000, 5_000_000, 10_000_000],
                 cores=[1, 2, 4], gf_edges=[100_000, 1_000_000]),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def warm_jit():
    """Compile the numba kernels on a tiny graph, so that no timed call includes compilation."""
    rng = np.random.default_rng(0)
    s, d = rng.integers(0, 50, 400), rng.integers(0, 50, 400)
    keep = s != d
    s, d, w = s[keep], d[keep], rng.random(int(keep.sum())) + 0.1
    static_peel_fast(50, s, d, w)
    h = len(s) // 2
    eng = DSpade(k=2, budget=16, top_m=2, max_size=20)
    eng.process_batch(s[:h], d[:h], w[:h])
    eng.process_batch(s[h:], d[h:], w[h:])


def load(name, args, prof):
    if name == "upi":
        st = make_upi(n_users=prof["upi_users"], n_merchants=prof["upi_merch"], n_tx=prof["upi_tx"],
                      n_rings=max(4, prof["upi_users"] // 10_000), seed=0)
    elif name == "paysim":
        st = load_paysim(args.paysim, max_rows=prof["paysim_rows"])
    elif name == "elliptic":
        st = load_elliptic(args.elliptic)
    else:
        raise ValueError(name)
    src, dst, n, lab, _ = first_appearance(st.src, st.dst, st.n_nodes, st.node_label)
    info = st.summary()
    info.update(dataset=name, nodes_in_stream=int(n))
    return {"name": name, "stream": st, "src": src, "dst": dst, "n": n, "label": lab, "info": info}


def weights(ds, scheme):
    return edge_weights(ds["stream"], scheme)


# ------------------------------------------------------------------------------------ e1
def e1_reproduce(ds, prof):
    rows = []
    src, dst, m = ds["src"], ds["dst"], len(ds["src"])
    warm = int(0.9 * m)
    n0 = int(max(src[:warm].max(), dst[:warm].max())) + 1
    for scheme in ("DG", "DW", "FD"):
        w = weights(ds, scheme)
        t_static = []
        for _ in range(3):
            t0 = time.perf_counter()
            ex = static_peel_fast(n0, src[:warm], dst[:warm], w[:warm])
            t_static.append(time.perf_counter() - t0)
        t_static = float(np.median(t_static))
        for bs in (1, 10, 100, 1_000, 10_000, 100_000):
            nb = min(prof["e1_batches"], (m - warm) // bs)
            if nb < 1:
                continue
            p = IncPeeler()
            p.apply(src[:warm], dst[:warm], w[:warm], n_new=n0)
            n_seen, t_tot, scanned = n0, 0.0, 0
            for b in range(nb):
                lo = warm + b * bs
                hi = lo + bs
                n_now = max(n_seen, int(max(src[lo:hi].max(), dst[lo:hi].max())) + 1)
                t0 = time.perf_counter()
                st = p.apply(src[lo:hi], dst[lo:hi], w[lo:hi], n_new=n_now - n_seen)
                t_tot += time.perf_counter() - t0
                scanned += st["scanned"]
                n_seen = n_now
            hi = warm + nb * bs
            g_inc = p.densest()[1]
            g_ex = static_peel_fast(n_seen, src[:hi], dst[:hi], w[:hi]).best_density
            rows.append(dict(dataset=ds["name"], scheme=scheme, batch_size=bs, batches=nb, nodes=n_seen, edges=hi,
                             static_s=t_static, inc_batch_s=t_tot / nb, inc_us_per_edge=1e6 * t_tot / (nb * bs),
                             speedup_per_batch=t_static / (t_tot / nb), scanned_per_edge=scanned / (nb * bs),
                             scanned_frac=scanned / nb / n_seen, g_inc=g_inc, g_exact=g_ex,
                             g_static_warm=ex.best_density))
            log("e1", ds["name"], scheme, "bs", bs, f"static {t_static * 1e3:.0f} ms, inc {1e6 * t_tot / (nb * bs):.1f} us/edge")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ e2
def e2_accuracy(ds, prof, scheme="FD"):
    src, dst, lab = ds["src"], ds["dst"], ds["label"]
    w = weights(ds, scheme)
    bs = max(1, len(src) // prof["acc_batches"])
    configs = [dict(k=k, budget=512, partitioner="affinity") for k in (1, 2, 4, 8, 16)]
    configs += [dict(k=4, budget=b, partitioner="affinity") for b in (16, 64, 256, 1024, 2048, 4096)]
    configs += [dict(k=4, budget=b, partitioner="hash") for b in (64, 512, 2048)]
    configs += [dict(k=k, budget=512, partitioner="affinity", boundary_round=False) for k in (2, 4, 8, 16)]
    frames = []
    cache = {}
    for i, cfg in enumerate(configs):
        t0 = time.perf_counter()
        df = run_accuracy(src, dst, w, lab, batch_size=bs, top_m=12, max_size=200, exact_every=1, single=(i == 0),
                          exact_cache=cache, **cfg)
        df["dataset"], df["scheme"], df["config"] = ds["name"], scheme, i
        frames.append(df)
        ok = df.dropna(subset=["g_exact"])
        log("e2", ds["name"], scheme, cfg, f"ratio mean {ok.ratio.mean():.4f} min {ok.ratio.min():.4f} "
            f"cert {df.cert_ratio.mean():.3f} covered {df.covered.mean():.2f} F1 {df.f1_hat.iloc[-1]:.3f} "
            f"({time.perf_counter() - t0:.0f}s)")
    return pd.concat(frames, ignore_index=True)


def e2_detection(ds, prof):
    """Detection F1 of the reported communities, per suspiciousness scheme, DSpade vs exact peeling.

    Both methods produce one ranked list of up to 25 communities; ``top_m`` takes its first m."""
    from dspade.dist.coordinator import peel_candidates
    from dspade.dist.worker import aggregate_pairs
    src, dst, lab, n = ds["src"], ds["dst"], ds["label"], ds["n"]
    tops = (1, 3, 6, 12, 25)
    rows = []

    def add(scheme, method, comms):
        for top_m in tops:
            flagged = union_vertices(comms[:top_m])
            pr = prf(flagged, lab)
            rows.append(dict(dataset=ds["name"], scheme=scheme, top_m=top_m, method=method, f1=pr["f1"],
                             precision=pr["precision"], recall=pr["recall"], flagged=int(flagged.size),
                             communities=min(top_m, len(comms))))

    for scheme in ("DG", "DW", "FD"):
        w = weights(ds, scheme)
        s, d, ww = aggregate_pairs(src, dst, w)
        ex = peel_candidates(np.arange(n), np.zeros(n), s, d, ww, top_m=max(tops), max_size=200)
        add(scheme, "exact", ex["communities"])
        for budget in (512, 2048, 8192):
            eng = DSpade(k=4, budget=budget, partitioner="affinity", top_m=max(tops), max_size=200)
            for lo, hi in batch_bounds(len(src), max(1, len(src) // prof["acc_batches"])):
                res = eng.process_batch(src[lo:hi], dst[lo:hi], w[lo:hi])
            add(scheme, f"dspade_B{budget}", res.communities)
        log("e2d", ds["name"], scheme, "best F1 exact", max(r["f1"] for r in rows if r["scheme"] == scheme and r["method"] == "exact"),
            "dspade", max(r["f1"] for r in rows if r["scheme"] == scheme and r["method"] != "exact"))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ e3
def e3_latency(ds, prof, spark=None, tmp=None, scheme="FD"):
    src, dst = ds["src"], ds["dst"]
    w = weights(ds, scheme)
    m = len(src)
    frames = []
    for bs in (100, 1_000, 10_000, 100_000):
        warm = m // 2
        if (m - warm) // bs < 3:
            continue
        df = run_latency(src, dst, w, batch_size=bs, warmup=warm, k=4, budget=512, max_batches=prof["lat_batches"],
                         static_every=5, tag="inprocess")
        frames.append(df)
        if spark is not None:
            from dspade.spark.backend import SparkBackend
            root = Path(tmp) / f"lat_{ds['name']}_{bs}"
            df = run_latency(src, dst, w, batch_size=bs, warmup=warm, k=4, budget=512,
                             max_batches=min(prof["lat_batches"], 15), static_every=0,
                             backend=SparkBackend(spark, 4, str(root)), tag="spark")
            frames.append(df)
        d = frames[-1 if spark is None else -2]
        d = d[~d.warmup]
        log("e3", ds["name"], "bs", bs, f"static {d.t_static.mean() * 1e3:.0f} ms, inc {d.t_inc.mean() * 1e3:.1f} ms, "
            f"dspade {d.t_dspade.mean() * 1e3:.1f} ms (parallel est {d.t_parallel_est.mean() * 1e3:.1f} ms)")
    out = pd.concat(frames, ignore_index=True)
    out["dataset"], out["scheme"] = ds["name"], scheme
    return out


# ------------------------------------------------------------------------------------ e4
def e4_scalability(prof, spark_factory, tmp, scheme="FD"):
    from dspade.spark.backend import SparkBackend
    rows = []
    for n_tx in prof["scale_tx"]:
        st = make_upi(n_users=n_tx // 10, n_merchants=n_tx // 200, n_tx=n_tx, n_rings=max(4, n_tx // 100_000), seed=1)
        src, dst, n, lab, _ = first_appearance(st.src, st.dst, st.n_nodes, st.node_label)
        w = edge_weights(st, scheme)
        m = len(src)
        warm = int(0.9 * m)
        t0 = time.perf_counter()
        static_peel_fast(n, src, dst, w)
        t_static = time.perf_counter() - t0
        for k in (1, 2, 4, 8):
            df = run_latency(src, dst, w, batch_size=10_000, warmup=warm, k=k, budget=512, max_batches=10, static_every=0)
            d = df[~df.warmup]
            rows.append(dict(kind="size_k", n_tx=m, nodes=n, k=k, cores=None, backend="inprocess", static_s=t_static,
                             warm_s=float(df[df.warmup].t_dspade.sum()), batch_s=float(d.t_dspade.mean()),
                             parallel_est_s=float(d.t_parallel_est.mean()), inc_s=float(d.t_inc.mean()),
                             local_max_s=float(d.t_local_max.mean()), local_sum_s=float(d.t_local_sum.mean())))
        log("e4", n_tx, "static", f"{t_static:.2f}s", rows[-2])
        if spark_factory is not None and n_tx == prof["scale_tx"][min(1, len(prof["scale_tx"]) - 1)]:
            for cores in prof["cores"]:
                spark = spark_factory(cores)
                root = Path(tmp) / f"scale_{n_tx}_{cores}"
                df = run_latency(src, dst, w, batch_size=10_000, warmup=warm, k=4, budget=512, max_batches=10,
                                 static_every=0, backend=SparkBackend(spark, 4, str(root)))
                d = df[~df.warmup]
                rows.append(dict(kind="cores", n_tx=m, nodes=n, k=4, cores=cores, backend="spark", static_s=t_static,
                                 warm_s=float(df[df.warmup].t_dspade.sum()), batch_s=float(d.t_dspade.mean()),
                                 parallel_est_s=float(d.t_parallel_est.mean()), inc_s=float(d.t_inc.mean()),
                                 local_max_s=float(d.t_local_wall.mean()), local_sum_s=float(d.t_local_sum.mean())))
                log("e4 cores", cores, rows[-1])
                spark.stop()
    return pd.DataFrame(rows)


def e4_graphframes(prof, spark, scheme="FD"):
    """Static distributed peeling (Bahmani et al.) on GraphFrames versus exact peeling and DSpade."""
    from dspade.spark.gf_baseline import bahmani_peel
    rows = []
    for n_tx in prof["gf_edges"]:
        st = make_upi(n_users=n_tx // 10, n_merchants=n_tx // 200, n_tx=n_tx, n_rings=max(4, n_tx // 100_000), seed=2)
        src, dst, n, lab, _ = first_appearance(st.src, st.dst, st.n_nodes, st.node_label)
        w = edge_weights(st, scheme)
        t0 = time.perf_counter()
        ex = static_peel_fast(n, src, dst, w)
        t_exact = time.perf_counter() - t0
        rows.append(dict(edges=len(src), nodes=n, method="exact_static_numba", seconds=t_exact, density=ex.best_density,
                         size=int(n - ex.best_start), rounds=0, g_exact=ex.best_density))
        eng = DSpade(k=4, budget=512)
        t0 = time.perf_counter()
        res = eng.process_batch(src, dst, w)
        rows.append(dict(edges=len(src), nodes=n, method="dspade_bulk_load", seconds=time.perf_counter() - t0,
                         density=res.density, size=res.size, rounds=0, g_exact=ex.best_density))
        pdf = pd.DataFrame({"src": src, "dst": dst, "w": w})
        for eps in (0.5, 0.1):
            try:
                out = bahmani_peel(spark, spark.createDataFrame(pdf).repartition(8), eps=eps, collect_vertices=False)
            except Exception as exc:  # keep what was measured
                log("gf failed", n_tx, eps, repr(exc)[:300])
                continue
            rows.append(dict(edges=len(src), nodes=n, method=f"graphframes_bahmani_eps{eps}", seconds=out["seconds"],
                             density=out["density"], size=out["size"], rounds=out["rounds"], g_exact=ex.best_density))
            log("gf", rows[-1])
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ e5
def e5_streaming(ds, spark, tmp, scheme="FD", mongo_uri=None):
    from dspade.spark.alerts import JsonlAlertSink, MongoAlertSink
    from dspade.spark.backend import SparkBackend
    from dspade.spark.streaming import run_stream, write_stream_files
    st = ds["stream"]
    w = weights(ds, scheme)
    root = Path(tmp) / f"stream_{ds['name']}"
    per_file = max(1_000, len(ds["src"]) // 50)
    n_files = write_stream_files(str(root / "in"), ds["src"], ds["dst"], w, st.t, per_file)
    eng = DSpade(k=4, budget=4096, partitioner="affinity", top_m=25, max_size=200,
                 backend=SparkBackend(spark, 4, str(root / "state")))
    sink = MongoAlertSink(mongo_uri, collection=f"alerts_{ds['name']}") if mongo_uri else JsonlAlertSink(str(root / "alerts.jsonl"))
    seen = {"f1": []}

    def on_batch(res, row):
        row.update(prf(union_vertices(res.communities), ds["label"]))

    rows = run_stream(spark, eng, str(root / "in"), str(root / "ckpt"), sink, ds["name"], 1, alert_density=0.0,
                      on_batch=on_batch)
    df = pd.DataFrame(rows)
    df["dataset"], df["files"], df["sink"] = ds["name"], n_files, type(sink).__name__
    log("e5", ds["name"], f"{len(df)} micro-batches, mean batch {df.batch_s.mean() * 1e3:.0f} ms, alerts {sink.count}, "
        f"final F1 {df.f1.iloc[-1]:.3f}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="quick", choices=sorted(PROFILES))
    ap.add_argument("--datasets", default="upi")
    ap.add_argument("--experiments", default="e1,e2,e2d,e3,e4,gf,e5")
    ap.add_argument("--paysim", default=os.environ.get("PAYSIM_CSV", ""))
    ap.add_argument("--elliptic", default=os.environ.get("ELLIPTIC_DIR", ""))
    ap.add_argument("--out", default="experiments/results/local")
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--no-spark", action="store_true")
    ap.add_argument("--mongo", default=os.environ.get("MONGO_URI", ""))
    args = ap.parse_args()
    prof = PROFILES[args.profile]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.tmp or out / "_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    exps = set(args.experiments.split(","))

    def save(df, name):
        df.to_csv(out / f"{name}.csv", index=False)
        log("wrote", out / f"{name}.csv", len(df), "rows")

    spark = None
    make = None
    if not args.no_spark:
        from dspade.spark.session import make_session

        def make(cores):
            return make_session("dspade-exp", master=f"local[{cores}]", graphframes=True, driver_memory="6g")

    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count(),
           "profile": args.profile, "numpy": np.__version__}
    try:
        import numba
        import pyspark
        env.update(numba=numba.__version__, pyspark=pyspark.__version__)
    except Exception:
        pass
    infos = []
    datasets = [load(n, args, prof) for n in args.datasets.split(",") if n]
    for ds in datasets:
        infos.append(ds["info"])
        log("dataset", ds["info"])
    json.dump({"env": env, "datasets": infos}, open(out / "run_info.json", "w"), indent=1, default=str)

    failed = []
    warm_jit()

    def guarded(name, fn):
        t0 = time.perf_counter()
        try:
            save(fn(), name)
        except Exception as exc:  # one failed experiment must not lose the others
            import traceback
            traceback.print_exc()
            failed.append((name, repr(exc)[:300]))
        log(name, f"{time.perf_counter() - t0:.0f}s")

    for name, fn, fname in (("e1", e1_reproduce, "e1_reproduce"), ("e2", e2_accuracy, "e2_accuracy"),
                            ("e2d", e2_detection, "e2_detection")):
        if name in exps:
            for ds in datasets:
                guarded(f"{fname}_{ds['name']}", lambda ds=ds, fn=fn: fn(ds, prof))
    if "e4" in exps:
        guarded("e4_scalability", lambda: e4_scalability(prof, make, tmp))
    if make is not None and exps & {"e3", "gf", "e5"}:
        spark = make(os.cpu_count() or 2)
    if "e3" in exps:
        for ds in datasets:
            guarded(f"e3_latency_{ds['name']}", lambda ds=ds: e3_latency(ds, prof, spark, tmp))
    if "e5" in exps and spark is not None:
        for ds in datasets:
            guarded(f"e5_streaming_{ds['name']}", lambda ds=ds: e5_streaming(ds, spark, tmp, mongo_uri=args.mongo or None))
    if "gf" in exps and spark is not None:
        guarded("e4_graphframes", lambda: e4_graphframes(prof, spark))
    if spark is not None:
        spark.stop()
    json.dump({"env": env, "datasets": infos, "failed": failed}, open(out / "run_info.json", "w"), indent=1, default=str)
    for name in ("e1_reproduce", "e2_accuracy", "e2_detection", "e3_latency", "e5_streaming"):
        parts = sorted(out.glob(f"{name}_*.csv"))
        if parts:
            pd.concat([pd.read_csv(f) for f in parts], ignore_index=True).to_csv(out / f"{name}.csv", index=False)
            for f in parts:
                f.unlink()
    log("done")


if __name__ == "__main__":
    main()
