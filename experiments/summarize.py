"""Print the headline tables of a results directory (used to write the report)."""
import sys

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
R = sys.argv[1].rstrip("/") + "/"


def show(title, df):
    print(f"\n## {title}")
    print(df.to_string())


def main():
    try:
        e1 = pd.read_csv(R + "e1_reproduce.csv")
        show("e1 reproduction", e1[["dataset", "scheme", "batch_size", "static_s", "inc_us_per_edge", "speedup_per_batch",
                                    "scanned_frac"]].round(4))
    except FileNotFoundError:
        pass
    try:
        e2 = pd.read_csv(R + "e2_accuracy.csv")
        g = e2.groupby(["dataset", "config"]).agg(
            k=("k", "first"), B=("budget", "first"), part=("partitioner", "first"), br=("boundary_round", "first"),
            ratio_mean=("ratio", "mean"), ratio_min=("ratio", "min"), cert=("cert_ratio", "mean"),
            covered=("covered", "mean"), jac=("jaccard", "mean"), cut=("cut_fraction", "last"),
            cand=("n_candidates", "last"), edge_rec=("c_edge_records", "mean"), f1=("f1_hat", "last"),
            f1_exact=("f1_exact", "last"))
        show("e2 accuracy", g.round(3))
        v = e2.dropna(subset=["g_exact"])
        print("bound violations: ub<g_exact", int((v.ub < v.g_exact - 1e-9).sum()),
              "| covered and g_hat<g_exact/2", int((v.covered & (v.g_hat < v.g_exact / 2 - 1e-9)).sum()),
              "| g_hat>ub", int((e2.g_hat > e2.ub * (1 + 1e-12) + 1e-9).sum()),
              "| g_hat>2 g_exact", int((v.g_hat > 2 * v.g_exact + 1e-9).sum()), "| rows", len(e2), "exact rows", len(v))
    except FileNotFoundError:
        pass
    try:
        d = pd.read_csv(R + "e2_detection.csv")
        show("e2 detection F1", d.pivot_table(index=["dataset", "scheme", "top_m"], columns="method", values="f1").round(3))
    except FileNotFoundError:
        pass
    try:
        e3 = pd.read_csv(R + "e3_latency.csv")
        e3 = e3[~e3.warmup]
        show("e3 latency (seconds)", e3.groupby(["dataset", "tag", "batch_edges"]).agg(
            static=("t_static", "mean"), inc=("t_inc", "mean"), dspade=("t_dspade", "mean"),
            par=("t_parallel_est", "mean"), route=("t_route", "mean"), local_wall=("t_local_wall", "mean"),
            bnd=("t_boundary_wall", "mean"), coord=("t_coordinate", "mean")).round(4))
    except FileNotFoundError:
        pass
    for name in ("e4_scalability", "e4_graphframes"):
        try:
            show(name, pd.read_csv(R + name + ".csv").round(4))
        except FileNotFoundError:
            pass
    try:
        e5 = pd.read_csv(R + "e5_streaming.csv")
        show("e5 streaming", e5.groupby("dataset").agg(batches=("epoch", "count"), edges=("n_edges", "sum"),
                                                        batch_s=("batch_s", "mean"), engine_s=("t_total", "mean"),
                                                        alerts=("alerts", "sum"), f1=("f1", "last"),
                                                        ratio=("ratio", "mean"), covered=("covered", "mean")).round(4))
    except FileNotFoundError:
        pass


main()
