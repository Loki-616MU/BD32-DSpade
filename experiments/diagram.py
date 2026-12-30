#!/usr/bin/env python
"""Block diagram of DSpade (docs/figures/architecture.png)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, INK2, LINE = "#191919", "#666666", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TINT = {BLUE: "#eaf3fd", ORANGE: "#fef1ea", AQUA: "#e5f8f4", YELLOW: "#fef6e0", INK2: "#f4f4f4"}


def box(ax, x, y, w, h, title, lines=(), color=BLUE, title_size=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", linewidth=1.4,
                                edgecolor=color, facecolor=TINT[color], zorder=2))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=INK, zorder=3)
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.56 - 0.3 * i, line, ha="center", va="top", fontsize=8.6, color=INK2, zorder=3)


def arrow(ax, p, q, label=None, color=INK2, rad=0.0, lx=0.0, ly=0.0, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, linewidth=1.3, color=color,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1, shrinkA=2, shrinkB=2))
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, ha=ha, va="center", fontsize=8.2, color=INK2,
                zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.2))


def draw(path):
    fig, ax = plt.subplots(figsize=(11.8, 9.4), dpi=200)
    ax.set_xlim(0, 14.7)
    ax.set_ylim(0, 11.7)
    ax.axis("off")

    # ingestion
    box(ax, 0.3, 9.75, 3.7, 1.65, "Transaction sources", ["PaySim (mobile money)", "Elliptic (Bitcoin)", "synthetic UPI-like graph"], INK2)
    box(ax, 4.8, 9.75, 3.9, 1.65, "Spark Structured Streaming", ["file source, micro-batches", "foreachBatch, checkpoint", "batch counter: exactly once"], BLUE)
    box(ax, 9.5, 9.75, 3.8, 1.65, "Router (driver)", ["partition-aware placement", "internal, cut, report records", "edge weights DG, DW, FD"], BLUE)
    arrow(ax, (4.0, 10.57), (4.8, 10.57))
    arrow(ax, (8.7, 10.57), (9.5, 10.57))

    # round 1
    ax.add_patch(FancyBboxPatch((0.3, 5.9), 13.0, 3.0, boxstyle="round,pad=0,rounding_size=0.12", linewidth=1.1,
                                edgecolor=LINE, facecolor="#fbfbfb", zorder=0))
    ax.text(0.55, 8.72, "Round 1: local incremental update. One Spark task per partition, no traffic between partitions.",
            fontsize=9.2, color=INK, fontweight="bold", va="top")
    for i, name in enumerate(["Partition 1", "Partition 2", "Partition k"]):
        x = 0.6 + i * 4.35 - (0.0 if i < 2 else 0.0)
        box(ax, x, 6.15, 3.7, 2.05, name, ["incremental peeler, ghost graph", "vertex weight = own + cut", "state in memory-mapped files",
                                           "report list per vertex"], AQUA)
    ax.text(8.98, 7.1, "...", fontsize=16, color=INK2, ha="center")
    arrow(ax, (11.4, 9.75), (11.4, 8.9), "one payload per partition", lx=-1.75)

    # round 2 and coordinator
    box(ax, 0.3, 2.55, 8.2, 2.25, "Coordinator (driver): boundary round",
        ["candidate set C = union of the partitions' last B vertices;", "partitions return only the edges among candidates;",
         "exact peeling of the candidate graph H = G[C];", "answer = densest of H's set and the partitions' local sets"], ORANGE)
    box(ax, 9.1, 2.55, 4.2, 2.25, "Certificate, every batch",
        ["upper bound on the optimum:", "min( U, max( theta, U_H ) )", "certified ratio = density / bound",
         "covered: 1/2-approximation holds"], ORANGE)
    arrow(ax, (1.5, 5.9), (1.5, 4.8), "summaries", lx=0.72)
    arrow(ax, (4.3, 4.8), (4.3, 5.9), "candidate set C", lx=1.0)
    arrow(ax, (7.3, 5.9), (7.3, 4.8), "candidate edges", lx=1.02)
    arrow(ax, (8.5, 3.67), (9.1, 3.67))

    # outputs
    box(ax, 0.3, 0.3, 3.9, 1.5, "MongoDB alerts", ["one document per community,", "idempotent upserts"], YELLOW)
    box(ax, 4.6, 0.3, 3.9, 1.5, "Evaluation", ["error against exact peeling, F1,", "latency, scalability, traffic"], INK2)
    box(ax, 9.1, 0.3, 4.2, 1.5, "Supervised detectors (GPU)", ["peeling features + XGBoost,", "GraphSAGE, trained on Kaggle"], YELLOW)
    arrow(ax, (2.25, 2.55), (2.25, 1.8), "communities", lx=0.85)
    arrow(ax, (6.55, 2.55), (6.55, 1.8), "answer, bound", lx=0.95)
    ax.plot([13.3, 13.95, 13.95], [7.2, 7.2, 1.05], color=INK2, linewidth=1.3, zorder=1, solid_capstyle="round")
    arrow(ax, (13.95, 1.05), (13.3, 1.05))
    ax.text(14.2, 4.1, "peeling state read as features", rotation=90, fontsize=8.4, color=INK2, va="center", ha="center")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/architecture.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(out)
    print(out)
