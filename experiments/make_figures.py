#!/usr/bin/env python
"""Figures of the study from the result tables.

    python experiments/make_figures.py --results experiments/results/kaggle --out docs/figures

Static PNG files for the report and the README: white surface, one axis per panel, series
colours fixed per entity, lines labelled at their ends.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREY = "#9a9a9a"
NAMES = {"upi": "Synthetic UPI-like", "paysim": "PaySim", "elliptic": "Elliptic Bitcoin"}

plt.rcParams.update({
    "font.size": 9.5, "font.family": "DejaVu Sans", "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2.0,
    "lines.markersize": 5.5, "legend.frameon": False, "legend.fontsize": 8.8, "figure.dpi": 200,
    "savefig.facecolor": "white", "savefig.bbox": "tight",
})


def panels(n, w=3.9, h=3.1, sharey=False):
    fig, axes = plt.subplots(1, n, figsize=(w * n, h), sharey=sharey)
    return fig, np.atleast_1d(axes)


def plain_log(ax, x=True, y=True):
    """Log axes with ticks at 1-2-5 written as plain numbers."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    for on, axis in ((x, ax.xaxis), (y, ax.yaxis)):
        if on:
            lo, hi = axis.get_view_interval()
            subs = [1.0] if hi / max(lo, 1e-300) > 300 else [1.0, 2.0, 5.0]
            axis.set_major_locator(LogLocator(base=10, subs=subs, numticks=12))
            axis.set_major_formatter(fmt)
            axis.set_minor_formatter(NullFormatter())


def datasets_of(df):
    return [d for d in ("upi", "paysim", "elliptic") if d in set(df.dataset)]


def finish(fig, path, legend_from=None, ncol=4):
    if legend_from is not None:
        h, lab = legend_from.get_legend_handles_labels()
        fig.tight_layout()
        fig.legend(h, lab, loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 0.02))
    else:
        fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(path)


def fig_reproduce(res, out):
    df = pd.read_csv(res / "e1_reproduce.csv")
    ds = datasets_of(df)
    fig, axes = panels(len(ds))
    for ax, d in zip(axes, ds):
        for scheme, col in (("DG", BLUE), ("DW", ORANGE), ("FD", AQUA)):
            x = df[(df.dataset == d) & (df.scheme == scheme)].sort_values("batch_size")
            ax.plot(x.batch_size, x.speedup_per_batch, marker="o", color=col, label=scheme)
        ax.axhline(1.0, color=AXIS, linewidth=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(NAMES[d])
        ax.set_xlabel("edges per batch")
        plain_log(ax)
    axes[0].set_ylabel("speed-up over static re-peeling")
    axes[-1].annotate("static re-peeling = 1", xy=(1, 1.0), xycoords=("axes fraction", "data"), xytext=(-4, 5),
                      textcoords="offset points", ha="right", fontsize=8.2, color=INK2)
    finish(fig, out / "reproduce_speedup.png", axes[0], ncol=3)


def fig_accuracy(res, out):
    df = pd.read_csv(res / "e2_accuracy.csv")
    df = df[df.g_exact.notna()]
    ds = datasets_of(df)
    # --- ratio against the budget (k = 4)
    fig, axes = panels(len(ds), sharey=True)
    for ax, d in zip(axes, ds):
        x = df[(df.dataset == d) & (df.k == 4) & (df.boundary_round)]
        for part, col, name in (("affinity", BLUE, "affinity partitioner"), ("hash", ORANGE, "hash partitioner")):
            g = x[x.partitioner == part].groupby("budget").ratio.agg(["mean", "min"]).reset_index()
            ax.plot(g.budget, g["mean"], marker="o", color=col, label=name + ", mean")
            ax.plot(g.budget, g["min"], marker="o", color=col, linestyle=(0, (2, 2)), linewidth=1.4, markersize=3.5,
                    label=name + ", worst batch")
        ax.axhline(0.5, color=AXIS, linewidth=1.2)
        ax.set_xscale("log", base=2)
        ax.set_title(NAMES[d])
        ax.set_xlabel("budget B (candidates per partition)")
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("density / exact-peeling density")
    axes[-1].annotate("worst case of exact peeling: 1/2 of the optimum", xy=(1, 0.5), xycoords=("axes fraction", "data"),
                      xytext=(-4, -11), textcoords="offset points", fontsize=8.0, color=INK2, ha="right")
    finish(fig, out / "accuracy_budget.png", axes[0], ncol=4)
    # --- ratio against the number of partitions, with and without the boundary round
    fig, axes = panels(len(ds), sharey=True)
    for ax, d in zip(axes, ds):
        x = df[(df.dataset == d) & (df.budget == 512) & (df.partitioner == "affinity")]
        for br, col, name in ((True, BLUE, "with boundary round"), (False, ORANGE, "local sets only")):
            g = x[x.boundary_round == br].groupby("k").ratio.mean().reset_index()
            ax.plot(g.k, g.ratio, marker="o", color=col, label=name)
        ax.set_xscale("log", base=2)
        ax.set_title(NAMES[d])
        ax.set_xlabel("partitions k (B = 512)")
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("density / exact-peeling density")
    finish(fig, out / "accuracy_partitions.png", axes[0], ncol=2)
    # --- certificate against the truth
    fig, axes = panels(len(ds), sharey=True)
    for ax, d in zip(axes, ds):
        x = df[(df.dataset == d) & (df.boundary_round) & (df.partitioner == "affinity") & (df.k == 4)]
        g = x.groupby("budget").agg(cert=("cert_ratio", "mean"), ratio=("ratio", "mean"), cov=("covered", "mean")).reset_index()
        ax.plot(g.budget, g.ratio.clip(upper=1.0), marker="o", color=BLUE, label="measured: density / exact peeling")
        ax.plot(g.budget, g.cert, marker="o", color=AQUA, label="certified online: density / upper bound")
        ax.plot(g.budget, g["cov"], marker="o", color=YELLOW, label="share of batches certified as covered")
        ax.set_xscale("log", base=2)
        ax.set_title(NAMES[d])
        ax.set_xlabel("budget B (k = 4)")
        ax.set_ylim(0, 1.08)
    axes[0].set_ylabel("ratio")
    finish(fig, out / "certificate.png", axes[0], ncol=3)
    # --- traffic
    fig, axes = panels(len(ds))
    for ax, d in zip(axes, ds):
        x = df[(df.dataset == d) & (df.boundary_round) & (df.partitioner == "affinity") & (df.k == 4) & (df.budget == 512)]
        x = x[x.batch_edges == x.batch_edges.max()].sort_values("edges")      # the last batch of a stream is short
        traffic = x.c_summary_records + x.c_broadcast_records + x.c_edge_records
        ax.plot(x.edges, x.edges, color=GREY, label="edges stored so far")
        ax.plot(x.edges, traffic, color=BLUE, marker="o", markersize=3.5, label="records exchanged between partitions and coordinator")
        ax.plot(x.edges, x.c_route_records, color=ORANGE, marker="o", markersize=3.5, label="records routed (the batch itself)")
        ax.set_yscale("log")
        ax.set_title(NAMES[d])
        ax.set_xlabel("edges seen")
        plain_log(ax, x=False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k"))
    axes[0].set_ylabel("records per batch")
    finish(fig, out / "communication.png", axes[0], ncol=3)


def fig_latency(res, out):
    df = pd.read_csv(res / "e3_latency.csv")
    df = df[~df.warmup]
    ds = datasets_of(df)
    fig, axes = panels(len(ds))
    for ax, d in zip(axes, ds):
        x = df[(df.dataset == d) & (df.tag == "inprocess")]
        g = x.groupby("batch_edges").agg(static=("t_static", "mean"), inc=("t_inc", "mean"), ds=("t_dspade", "mean"),
                                         par=("t_parallel_est", "mean")).reset_index()
        g = g[g.batch_edges.isin([100, 1000, 10000, 100000])]
        for colname, col, name in (("static", GREY, "static re-peeling"), ("inc", ORANGE, "incremental, one machine"),
                                   ("ds", BLUE, "DSpade, partitions in turn"), ("par", AQUA, "DSpade, partitions in parallel")):
            ax.plot(g.batch_edges, 1e3 * g[colname], marker="o", color=col, label=name)
        sp = df[(df.dataset == d) & (df.tag == "spark")]
        if len(sp):
            gs = sp.groupby("batch_edges").t_dspade.mean().reset_index()
            gs = gs[gs.batch_edges.isin([100, 1000, 10000, 100000])]
            ax.plot(gs.batch_edges, 1e3 * gs.t_dspade, marker="o", color=MAGENTA, label="DSpade on Spark (local mode)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(NAMES[d])
        ax.set_xlabel("edges per batch")
        plain_log(ax)
    axes[0].set_ylabel("time per batch (ms)")
    finish(fig, out / "latency.png", axes[0], ncol=3)


def fig_scalability(res, out):
    df = pd.read_csv(res / "e4_scalability.csv")
    a = df[df.kind == "size_k"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9))
    below = dict(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8.2)
    ax = axes[0]
    g = a[a.k == 4].sort_values("n_tx")
    ax.plot(g.n_tx, 1e3 * g.static_s, marker="o", color=GREY, label="static re-peeling")
    ax.plot(g.n_tx, 1e3 * g.inc_s, marker="o", color=ORANGE, label="incremental, one machine")
    ax.plot(g.n_tx, 1e3 * g.batch_s, marker="o", color=BLUE, label="DSpade k=4, partitions in turn")
    ax.plot(g.n_tx, 1e3 * g.parallel_est_s, marker="o", color=AQUA, label="DSpade k=4, partitions in parallel")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("edges in the graph")
    ax.set_ylabel("time per batch of 10,000 edges (ms)")
    ax.set_title("Graph size")
    plain_log(ax, x=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.1f}M"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(list(g.n_tx))
    ax.legend(**below)
    ax = axes[1]
    big = a[a.n_tx == a.n_tx.max()].sort_values("k")
    ax.plot(big.k, 1e3 * big.local_sum_s, marker="o", color=BLUE, label="local work, all partitions")
    ax.plot(big.k, 1e3 * big.local_max_s, marker="o", color=AQUA, label="slowest partition")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("partitions k")
    ax.set_ylabel("local update per batch (ms)")
    ax.set_title(f"Partitions, {int(big.n_tx.max()):,} edges")
    ax.set_ylim(bottom=0)
    ax.set_xticks(list(big.k))
    ax.set_xticklabels([str(int(v)) for v in big.k])
    ax.legend(**below)
    ax = axes[2]
    c = df[df.kind == "cores"].sort_values("cores")
    if len(c):
        bars = ax.bar([str(int(v)) for v in c.cores], c.batch_s, width=0.55, color=BLUE)
        for b, v in zip(bars, c.batch_s):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f} s", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xlabel("Spark cores (local mode), k = 4")
        ax.set_ylabel("time per batch (s)")
        ax.set_title(f"Spark backend, {int(c.n_tx.iloc[0]):,} edges")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "scalability.png")
    plt.close(fig)
    print(out / "scalability.png")


def fig_detection(res, out):
    df = pd.read_csv(res / "e2_detection.csv")
    ds = datasets_of(df)
    fig, axes = panels(len(ds), sharey=True)
    # exact peeling in grey; DSpade's budgets are ordered, so one hue from light to dark
    methods = (("exact", GREY, "exact peeling"), ("dspade_B512", "#a9cdf5", "DSpade, B = 512"), ("dspade_B2048", BLUE, "DSpade, B = 2,048"),
               ("dspade_B8192", "#0f4a94", "DSpade, B = 8,192"))
    methods = tuple(m for m in methods if m[0] in set(df.method))
    for ax, d in zip(axes, ds):
        x = df[df.dataset == d]
        best = x.groupby(["scheme", "method"]).f1.max().unstack()
        schemes = ["DG", "DW", "FD"]
        for j, (m, col, name) in enumerate(methods):
            vals = [best.loc[s, m] if s in best.index and m in best.columns else 0.0 for s in schemes]
            wd = 0.8 / len(methods)
            pos = np.arange(len(schemes)) + (j - (len(methods) - 1) / 2) * wd
            bars = ax.bar(pos, vals, width=wd - 0.02, color=col, label=name)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, color=INK)
        ax.set_xticks(np.arange(len(schemes)))
        ax.set_xticklabels(schemes)
        ax.set_title(NAMES[d])
        ax.set_xlabel("edge weighting scheme")
        ax.set_ylim(0, 1.1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("best F1 over top-m communities")
    finish(fig, out / "detection_f1.png", axes[0], ncol=4)


def fig_training(train, out):
    df = pd.read_csv(train / "train_summary.csv")
    pairs = [("upi", "xgboost", "degree", "degree+peel", "UPI-like, XGBoost\n(degree features)"),
             ("elliptic", "xgboost", "local", "local+peel", "Elliptic, XGBoost\n(93 local features)"),
             ("elliptic", "xgboost", "all", "all+peel", "Elliptic, XGBoost\n(165 features)"),
             ("elliptic", "mlp", "all", "all+peel", "Elliptic, MLP\n(165 features)"),
             ("elliptic", "graphsage", "all", "all+peel", "Elliptic, GraphSAGE\n(165 features)"),
             ("paysim", "xgboost", "tx", "tx+peel", "PaySim, XGBoost\n(transaction only)"),
             ("paysim", "xgboost", "tx+balance", "tx+balance+peel", "PaySim, XGBoost\n(with balances)")]
    rows = []
    for task, model, base, plus, name in pairs:
        a = df[(df.task == task) & (df.model == model) & (df.features == base)]
        b = df[(df.task == task) & (df.model == model) & (df.features == plus)]
        if len(a) and len(b):
            rows.append((name, a.iloc[0], b.iloc[0]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9.6, 0.62 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    for (name, a, b), yy in zip(rows, y):
        for r, off, col, lab in ((a, 0.17, GREY, "without peeling features"), (b, -0.17, BLUE, "with peeling features")):
            sd = 0.0 if np.isnan(r.f1_std) else r.f1_std
            ax.barh(yy + off, r.f1_mean, height=0.3, color=col, xerr=sd, error_kw=dict(ecolor=INK2, lw=1, capsize=2),
                    label=lab if yy == y[0] else None)
            ax.text(r.f1_mean + sd + 0.012, yy + off, f"{r.f1_mean:.3f}", va="center", fontsize=8.4, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("F1 of the fraud class on the test split (mean over seeds, bar = standard deviation)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "training_f1.png")
    plt.close(fig)
    print(out / "training_f1.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results/kaggle")
    ap.add_argument("--train", default=None)
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    res, out = Path(args.results), Path(args.out)
    train = Path(args.train) if args.train else res
    out.mkdir(parents=True, exist_ok=True)
    for name, fn, src in (("e1_reproduce.csv", fig_reproduce, res), ("e2_accuracy.csv", fig_accuracy, res),
                          ("e3_latency.csv", fig_latency, res), ("e4_scalability.csv", fig_scalability, res),
                          ("e2_detection.csv", fig_detection, res), ("train_summary.csv", fig_training, train)):
        if (src / name).exists():
            fn(src, out)
        else:
            print("missing", src / name)


if __name__ == "__main__":
    main()
