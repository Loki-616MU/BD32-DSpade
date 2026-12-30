#!/usr/bin/env python
"""Condense the result tables into the tables of the report.

    python experiments/summarize.py --results experiments/results/kaggle

Writes ``summary.json`` (every table as header + rows, used by report/build_report.js) and
``SUMMARY.md`` (the same tables as Markdown) into the results directory.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = {"upi": "UPI-like (synthetic)", "paysim": "PaySim", "elliptic": "Elliptic"}
ORDER = ["upi", "paysim", "elliptic"]


def f(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return f"{v:,.{nd}f}"


def ms(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "-"
    v = 1e3 * v
    return f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def table(title, header, rows, note=""):
    return {"title": title, "header": header, "rows": [[str(c) for c in r] for r in rows], "note": note}


def t_datasets(res):
    info = json.load(open(res / "run_info.json"))
    rows = []
    for d in info["datasets"]:
        rows.append([NAMES[d["dataset"]], f(d["nodes_in_stream"]), f(d["n_edges"]), f(d["fraud_nodes"]), f(d["fraud_edges"]),
                     f(d["unknown_nodes"]), f(d["time_steps"])])
    return table("Datasets as used in the study", ["Dataset", "Nodes", "Edges", "Fraud nodes", "Fraud edges", "Unlabelled nodes",
                                                   "Time steps"], rows), info


def t_reproduce(res):
    df = pd.read_csv(res / "e1_reproduce.csv")
    rows = []
    for d in ORDER:
        for s in ("DG", "DW", "FD"):
            x = df[(df.dataset == d) & (df.scheme == s)].set_index("batch_size")
            if x.empty:
                continue

            def cell(bs, col, fmt):
                return fmt(x.loc[bs, col]) if bs in x.index else "-"
            rows.append([NAMES[d], s, f(int(x.edges.max())), ms(x.static_s.iloc[0]),
                         cell(1, "inc_us_per_edge", lambda v: f(v, 1)), cell(1000, "inc_us_per_edge", lambda v: f(v, 1)),
                         cell(1, "speedup_per_batch", lambda v: f(v, 0)), cell(100, "speedup_per_batch", lambda v: f(v, 0)),
                         cell(10_000, "speedup_per_batch", lambda v: f(v, 1)),
                         f"{float(np.max(np.abs(x.g_inc - x.g_exact) / x.g_exact)):.0e}".replace("0e+00", "0")])
    return table("Reproduction of Spade on one machine: static re-peeling against incremental peeling",
                 ["Dataset", "Scheme", "Edges", "Static peel (ms)", "Inc., batch 1 (us/edge)", "Inc., batch 1,000 (us/edge)",
                  "Speed-up, batch 1", "Speed-up, batch 100", "Speed-up, batch 10,000", "Density difference to static"], rows,
                 "Speed-up = time of one static re-peeling / time of one incremental batch. Density difference = largest relative "
                 "difference between the density of the incremental and of the static peeling order (ties may be broken differently).")


def t_accuracy(res):
    df = pd.read_csv(res / "e2_accuracy.csv")
    ex = df[df.g_exact.notna()]
    out = []
    rows = []
    for d in ORDER:
        x = ex[(ex.dataset == d) & (ex.k == 4) & (ex.partitioner == "affinity") & ex.boundary_round]
        for b, g in x.groupby("budget"):
            traffic = (g.c_summary_records + g.c_broadcast_records + g.c_edge_records).mean()
            rows.append([NAMES[d], f(int(b)), f(g.ratio.mean()), f(g.ratio.min()), f(g.cert_ratio.mean()),
                         f(100 * g.covered.mean(), 0) + " %", f(g.n_candidates.mean(), 0), f(traffic, 0)])
    out.append(table("Error against exact peeling for different budgets (k = 4, affinity partitioner, FD weights)",
                     ["Dataset", "Budget B", "Density ratio, mean", "Density ratio, worst batch", "Certified ratio, mean",
                      "Batches covered", "Candidates", "Records exchanged per batch"], rows,
                     "Density ratio = g(DSpade) / g(exact peeling). Certified ratio = g(DSpade) / upper bound, computed online."))
    rows = []
    for d in ORDER:
        x = ex[(ex.dataset == d) & (ex.budget == 512) & (ex.partitioner == "affinity")]
        for k, g in x.groupby("k"):
            a, b = g[g.boundary_round], g[~g.boundary_round]
            rows.append([NAMES[d], f(int(k)), f(100 * a.cut_fraction.iloc[-1], 1) + " %" if len(a) else "-",
                         f(a.ratio.mean()) if len(a) else "-", f(a.ratio.min()) if len(a) else "-",
                         f(b.ratio.mean()) if len(b) else "-", f(b.ratio.min()) if len(b) else "-"])
    out.append(table("Effect of the number of partitions and of the boundary round (B = 512, affinity partitioner)",
                     ["Dataset", "k", "Cut edges", "Ratio with boundary round, mean", "worst batch", "Ratio, local sets only, mean",
                      "worst batch"], rows))
    rows = []
    for d in ORDER:
        x = ex[(ex.dataset == d) & (ex.k == 4) & ex.boundary_round & ex.budget.isin([64, 512, 2048])]
        for (b, p), g in x.groupby(["budget", "partitioner"]):
            rows.append([NAMES[d], f(int(b)), p, f(100 * g.cut_fraction.iloc[-1], 1) + " %", f(g.ratio.mean()), f(g.ratio.min()),
                         f(g.cert_ratio.mean())])
    out.append(table("Partition-aware placement against hash placement (k = 4)",
                     ["Dataset", "Budget B", "Partitioner", "Cut edges", "Density ratio, mean", "worst batch", "Certified ratio"], rows))
    # every inequality of docs/BOUND.md that can be checked from the measurements
    tol = 1e-9
    v = ex
    br = v[v.boundary_round]
    checks = [
        ["Rows with an exact-peeling reference", len(v), ""],
        ["g(DSpade) > upper bound (Theorems 2 and 5.1)", int((v.g_hat > v.ub * (1 + tol)).sum()), "must be 0"],
        ["g(exact peeling) > upper bound (Theorem 5.1)", int((v.g_exact > v.ub * (1 + tol)).sum()), "must be 0"],
        ["covered, yet g(DSpade) < g(exact)/2 (Theorem 5.2, Corollary 6)", int((v.covered & (v.g_hat < v.g_exact / 2 - tol)).sum()), "must be 0"],
        ["g(DSpade) > 2 g(exact peeling) (Corollary 6)", int((v.g_hat > 2 * v.g_exact * (1 + tol)).sum()), "must be 0"],
        ["g(exact) - g(DSpade) > upper bound - g(DSpade) (Corollary 6)", int(((v.g_exact - v.g_hat) > (v.ub - v.g_hat) + tol * v.ub).sum()), "must be 0"],
        ["g(DSpade) < g(exact)/2 - chi-bar, local sets only (Theorem 3)",
         int((v[~v.boundary_round].g_hat < v[~v.boundary_round].g_exact / 2 - v[~v.boundary_round].chi_bar - tol).sum()), "must be 0"],
        ["candidates > k x B (Theorem 7)", int((br.n_candidates > br.k * br.budget).sum()), "must be 0"],
        ["candidate pair records > candidates x (candidates - 1) (Theorem 7)", int((br.c_edge_records > br.n_candidates * (br.n_candidates - 1)).sum()), "must be 0"],
        ["routing records > 4 x batch edges (Theorem 7)", int((v.c_route_records > 4 * v.batch_edges).sum()), "must be 0"],
        ["k = 1: density differs from exact peeling by more than 0.01 %", int((np.abs(v[v.k == 1].ratio - 1) > 1e-4).sum()), "must be 0"],
    ]
    out.append(table("Checks of the proved bounds on all measured batches", ["Check", "Count", "Expected"],
                     [[c[0], f(c[1]), c[2]] for c in checks]))
    return out, checks


def t_latency(res):
    df = pd.read_csv(res / "e3_latency.csv")
    df = df[~df.warmup]
    rows = []
    for d in ORDER:
        for bs in (100, 1_000, 10_000, 100_000):
            x = df[(df.dataset == d) & (df.batch_edges == bs)]
            a, s = x[x.tag == "inprocess"], x[x.tag == "spark"]
            if a.empty:
                continue
            rows.append([NAMES[d], f(bs), f(int(a.edges.min())), ms(a.t_static.mean()), ms(a.t_inc.mean()), ms(a.t_dspade.mean()),
                         ms(a.t_parallel_est.mean()), ms(s.t_dspade.mean()) if len(s) else "-",
                         f(a.t_static.mean() / a.t_parallel_est.mean(), 1)])
    return table("Update latency per micro-batch in milliseconds (k = 4, B = 512, FD weights)",
                 ["Dataset", "Batch (edges)", "Edges before", "Static re-peel", "Incremental, one machine", "DSpade, partitions in turn",
                  "DSpade, partitions in parallel", "DSpade on Spark (local)", "Static / DSpade parallel"], rows,
                 "'In turn' is the measured time of the whole batch on one core. 'In parallel' adds the routing, the slowest "
                 "partition of each round and the coordinator: the time with one core per partition.")


def t_scalability(res):
    df = pd.read_csv(res / "e4_scalability.csv")
    a = df[df.kind == "size_k"]
    rows = []
    for (n, k), g in a.groupby(["n_tx", "k"]):
        r = g.iloc[0]
        rows.append([f(int(n)), f(int(r.nodes)), f(int(k)), ms(r.static_s), ms(r.inc_s), ms(r.batch_s), ms(r.parallel_est_s),
                     ms(r.local_sum_s), ms(r.local_max_s)])
    t1 = table("Scalability with graph size and partitions (UPI-like graphs, batches of 10,000 edges, times in ms)",
               ["Edges", "Nodes", "k", "Static re-peel", "Incremental, one machine", "DSpade, in turn", "DSpade, in parallel",
                "Local work, all partitions", "Slowest partition"], rows)
    c = df[df.kind == "cores"]
    rows = [[f(int(r.n_tx)), f(int(r.cores)), f(r.batch_s, 3), f(r.local_max_s, 3), f(c.batch_s.iloc[0] / r.batch_s, 2)]
            for r in c.itertuples()]
    t2 = table("Spark backend: time per batch against the number of cores (local mode, k = 4)",
               ["Edges", "Cores", "Batch (s)", "Round 1 wall time (s)", "Speed-up"], rows)
    return [t1, t2]


def t_graphframes(res):
    p = res / "e4_graphframes.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    names = {"exact_static_numba": "Exact peeling, one machine (ours, numba)", "dspade_bulk_load": "DSpade, whole graph as one batch",
             "graphframes_bahmani_eps0.5": "GraphFrames, Bahmani et al., eps = 0.5",
             "graphframes_bahmani_eps0.1": "GraphFrames, Bahmani et al., eps = 0.1"}
    rows = [[f(int(r.edges)), names.get(r.method, r.method), f(r.seconds, 2), f(r.density), f(r.density / r.g_exact), f(int(r.size)),
             f(int(r.rounds)) if r.rounds else "-"] for r in df.itertuples()]
    return table("Static distributed baseline on GraphFrames against exact peeling and DSpade (UPI-like graphs, FD weights)",
                 ["Edges", "Method", "Seconds", "Density", "Density / exact", "Set size", "Rounds"], rows)


def t_detection(res):
    df = pd.read_csv(res / "e2_detection.csv")
    rows = []
    for d in ORDER:
        for s in ("DG", "DW", "FD"):
            for m, name in (("exact", "Exact peeling"), ("dspade_B512", "DSpade, B = 512"), ("dspade_B2048", "DSpade, B = 2,048"),
                            ("dspade_B8192", "DSpade, B = 8,192")):
                x = df[(df.dataset == d) & (df.scheme == s) & (df.method == m)]
                if x.empty:
                    continue
                b = x.loc[x.f1.idxmax()]
                rows.append([NAMES[d], s, name, f(b.f1), f(b.precision), f(b.recall), f(int(b.top_m)), f(int(b.flagged))])
    return table("Detection quality of the reported communities (best top-m per row; communities of at most 200 accounts)",
                 ["Dataset", "Scheme", "Method", "F1", "Precision", "Recall", "top-m", "Accounts flagged"], rows)


def t_streaming(res):
    p = res / "e5_streaming.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    rows = []
    for d in ORDER:
        x = df[df.dataset == d]
        if x.empty:
            continue
        rows.append([NAMES[d], f(len(x)), f(int(x.n_edges.mean())), f(x.batch_s.mean(), 3), f(x.batch_s.quantile(0.95), 3),
                     f(x.t_total.mean(), 3), f(x.sink_s.mean() * 1e3, 1), f(int(x.alerts.sum())), x.sink.iloc[0], f(x.f1.iloc[-1])])
    return table("Structured Streaming job, end to end (file source, foreachBatch, k = 4, B = 4,096, FD weights)",
                 ["Dataset", "Micro-batches", "Edges per batch", "Batch, mean (s)", "Batch, p95 (s)", "DSpade part (s)",
                  "Alert sink (ms)", "Alerts written", "Sink", "F1 at the end"], rows)


def t_training(train):
    p = train / "train_summary.csv"
    if not p.exists():
        return None, None
    df = pd.read_csv(p)
    info = json.load(open(train / "train_info.json")) if (train / "train_info.json").exists() else {}
    tasks = {"upi": "UPI-like", "elliptic": "Elliptic", "paysim": "PaySim"}
    rows = [[tasks[r.task], r.model, r.features, f(int(r.n_features)), f(r.f1_mean) + (" ± " + f(r.f1_std) if not np.isnan(r.f1_std) else ""),
             f(r.precision), f(r.recall), f(r.pr_auc), f(r.fit_s, 1), f(int(r.seeds))] for r in df.itertuples()]
    return table("Supervised detectors without and with peeling features (test split, fraud class)",
                 ["Task", "Model", "Features", "Number of features", "F1 (mean ± sd)", "Precision", "Recall", "PR-AUC", "Fit (s)", "Seeds"],
                 rows), info


def to_md(t):
    lines = [f"**{t['title']}**", "", "| " + " | ".join(t["header"]) + " |", "|" + "|".join(["---"] * len(t["header"])) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in t["rows"]]
    if t.get("note"):
        lines += ["", t["note"]]
    return "\n".join(lines)


def t_facts(res):
    """Numbers the report text quotes that are in no table: how large the exact densest set is, and how much of the order one insertion scans."""
    facts = {}
    p = res / "e2_accuracy.csv"
    if p.exists():
        df = pd.read_csv(p)
        df = df[(df.k == 4) & (df.budget == 512) & (df.partitioner == "affinity") & (df.boundary_round == True)]  # noqa: E712
        for d, g in df.groupby("dataset"):
            facts.setdefault(NAMES.get(d, d), {}).update(
                exact_size_mean=float(g.size_exact.mean()), exact_size_share=float((g.size_exact / g.nodes).mean()),
                answer_size_share=float((g.size_hat / g.nodes).mean()), theta_mean=float(g.theta.mean()), g_exact_mean=float(g.g_exact.mean()))
    p = res / "e1_reproduce.csv"
    if p.exists():
        df = pd.read_csv(p)
        for d, g in df[df.batch_size == 1].groupby("dataset"):
            facts.setdefault(NAMES.get(d, d), {}).update(scan_share_min=float(g.scanned_frac.min()), scan_share_max=float(g.scanned_frac.max()),
                                                         edges_per_node=float((g.edges / g.nodes).mean()))
    return facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results/kaggle")
    ap.add_argument("--train", default=None)
    args = ap.parse_args()
    res = Path(args.results)
    train = Path(args.train) if args.train else res
    out = {}
    out["datasets"], info = t_datasets(res)
    out["reproduce"] = t_reproduce(res)
    acc, checks = t_accuracy(res)
    out["accuracy_budget"], out["accuracy_k"], out["accuracy_partitioner"], out["checks"] = acc
    out["latency"] = t_latency(res)
    out["scalability"], out["cores"] = t_scalability(res)
    out["graphframes"] = t_graphframes(res)
    out["detection"] = t_detection(res)
    out["streaming"] = t_streaming(res)
    out["training"], train_info = t_training(train)
    out = {k: v for k, v in out.items() if v is not None}
    mongo = json.load(open(res / "mongo_alerts.json")) if (res / "mongo_alerts.json").exists() else None
    facts = t_facts(res)
    json.dump({"tables": out, "env": info.get("env"), "failed": info.get("failed"), "train_env": (train_info or {}).get("env"),
               "train_tasks": (train_info or {}).get("tasks"), "mongo": mongo, "parts": info.get("parts"), "facts": facts}, open(res / "summary.json", "w"), indent=1, default=str)
    (res / "SUMMARY.md").write_text("\n\n".join(to_md(t) for t in out.values()) + "\n")
    print((res / "SUMMARY.md").read_text())


if __name__ == "__main__":
    main()
