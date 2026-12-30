#!/usr/bin/env python
"""Prose of the Word report (report/text.json for report/build_report.js).

    python report/make_text.py <results dir> <repo url> <commit> > report/text.json

The result paragraphs are written by hand in report/results_text.py from the tables of that
run; everything else is fixed text. Team members are left for the team to fill in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from results_text import RESULTS  # noqa: E402

res = Path(sys.argv[1])
repo = sys.argv[2] if len(sys.argv) > 2 else "(repository link)"
commit = sys.argv[3] if len(sys.argv) > 3 else "(commit)"
S = json.load(open(res / "summary.json"))
env = S.get("env") or {}
tenv = S.get("train_env") or {}
mongo = S.get("mongo") or {}

PAPER = "https://vldb.org/pvldb/vol17/p4253-jiang.pdf"
PAYSIM = "https://www.kaggle.com/datasets/ealaxi/paysim1"
ELLIPTIC = "https://www.kaggle.com/datasets/ellipticco/elliptic-data-set"

T = {}
T["title_block"] = [
    ["Problem ID", "BD-32"],
    ["Title", "Distributed Incremental Dense-Subgraph Maintenance"],
    ["Course unit", "Unit 4: Graph processing"],
    ["Team members", "[Name 1, Roll No.]   [Name 2, Roll No.]   [Name 3, Roll No.]   (to be filled in by the team)"],
    ["Repository", f"[{repo}]({repo})"],
]
T["problem_table"] = [
    ["Problem title", "Distributed Incremental Dense-Subgraph Maintenance"],
    ["Base paper", f"Jiang et al., *Spade: A Real-Time Fraud Detection Framework on Evolving Graphs*, PVLDB 16(3), 2023, and its "
                   f"demonstration paper in PVLDB 17(12), 2024 ([{PAPER}]({PAPER}))"],
    ["Limitation of the base paper", "Spade's incremental peeling keeps one peeling sequence in the memory of one machine."],
    ["Novelty asked for", "Partition-aware incremental peeling on Spark with bounded cross-partition communication, and a proved "
                          "approximation bound against exact peeling."],
    ["Objectives", "1) Reproduce Spade on samples. 2) Distributed design. 3) Error bound. 4) Evaluation."],
    ["Deliverables", "Library, study, report section."],
    ["Tools named in the brief", "Spark GraphFrames and Structured Streaming, MongoDB for alerts."],
    ["Metrics named in the brief", "Detection F1, per-batch latency; update latency, error against exact peeling, scalability."],
    ["Scope rule", "Evaluate incremental scores against exact peeling."],
]
T["problem"] = [
    "Fraud rings in payment networks show up as unusually dense groups of accounts. Spade finds them by *peeling*: it removes the "
    "least connected account again and again and keeps the densest set seen on the way, and it repairs the peeling order after "
    "every new transaction instead of starting again. That repair is fast, but the order lives on one machine, so the graph "
    "cannot be larger than that machine and the work cannot be shared.",
    "This project builds **DSpade**, a library that splits the peeling over the partitions of a Spark job. Each partition keeps "
    "its own incremental peeling order; per micro-batch the partitions talk to a coordinator in two rounds whose size does not "
    "depend on the size of the graph. We prove how far the answer can be from the optimum and from exact peeling, the system "
    "reports a certified ratio with every answer, and the study measures the error, the latency and the scalability on PaySim, "
    "Elliptic and synthetic UPI-like graphs.",
]
T["fig_architecture"] = "Block diagram of DSpade. Blue: ingestion and routing. Green: per-partition state. Orange: coordinator. Yellow: outputs."
T["method_model"] = [
    "**Model (the same as Spade).** Accounts are vertices and transactions are weighted edges; parallel transactions add their "
    "weights. Every vertex u has a weight a(u) ≥ 0 and every edge a weight c(u,v) > 0. For a set S of vertices:",
]
T["method_steps"] = [
    "g(S) is the density of S and w(u, S) is the *peeling weight* of u in S. Greedy peeling starts from all vertices, always "
    "removes the vertex with the smallest peeling weight and returns the densest set met on the way. Its density is at least half "
    "of the optimum g*. Three edge-weighting schemes of the Spade paper are supported: **DG** (every transaction counts 1), **DW** "
    "(the transaction's own weight, here log(1 + amount)) and **FD** (Fraudar: 1 / log(deg + 5) of the receiver, so that paying a "
    "popular merchant counts little; the weight is fixed when the edge arrives).",
    "**Step 1: reproduction on one machine.** `dspade.core` contains exact static peeling and Spade's incremental peeling. After "
    "a batch of insertions only the affected part of the peeling order is rescanned: vertices whose weight grew are postponed in "
    "a heap and re-inserted where they belong. The order is kept in flat arrays with compiled (numba) kernels; a slow pure-Python "
    "version serves as the test oracle.",
    "**Step 2: partition-aware placement.** The router gives every new account to a partition. With the *affinity* partitioner an "
    "account joins the partition of the account it first transacts with, under a capacity limit, so that dense groups tend to "
    "stay together; the *hash* partitioner is the baseline. An edge inside a partition is an internal edge. An edge between two "
    "partitions is a *cut* edge.",
    "**Step 3: ghost graphs.** A partition never sees the other end of a cut edge. Instead the weight of the cut edge is added to "
    "the vertex weight of its own endpoint. The partition therefore peels a *ghost graph*: its internal edges plus vertex weights "
    "a'(u) = a(u) + χ(u), where χ(u) is the total cut weight at u. A cut-edge insertion is a vertex-weight increase in two "
    "partitions, an internal insertion is an edge insertion in one, and both are handled by the same incremental repair.",
    "**Step 4: round 1, local update.** Each partition applies its part of the micro-batch and returns a summary of bounded size: "
    "its last B vertices in peeling order (the *candidates*, B is the budget), the largest removal weight among its "
    "non-candidates θ, the largest removal weight overall U, and its best local set with its true density.",
    "**Step 5: round 2, boundary round.** The coordinator broadcasts the union C of all candidates (at most k × B vertices for k "
    "partitions). Every partition returns only the edges that have both ends in C. So that a popular account's long neighbour "
    "list is never scanned, every edge is filed once, at its endpoint of lower degree.",
    "**Step 6: answer and certificate.** The coordinator peels the candidate graph H = G[C] exactly. The answer Ŝ is the densest "
    "of H's set and the partitions' local sets. Together with the answer it reports an upper bound on the optimum and the flag "
    "*covered*. Dense communities are split into connected groups and written to the alert store.",
]
T["method_bound"] = [
    "The full statements and proofs are in `docs/BOUND.md` of the repository. They were checked by an independent reviewer and by "
    "randomised tests that compare the system with the true optimum on small graphs (found by trying every subset). Notation: g* "
    "is the optimum density, S_ex the output of exact peeling on one machine, U_H the largest removal weight when H is peeled.",
]
T["method_impl"] = [
    "**Spark job.** Structured Streaming reads transaction files as micro-batches (`foreachBatch`, checkpointed). The driver "
    "routes the batch; round 1 and round 2 each run as one Spark task per partition. A partition's state lives in memory-mapped "
    "files, so a task attaches to it without loading or shipping the graph, and a per-partition batch counter makes a repeated "
    "micro-batch harmless. The same engine also runs without Spark (in one process), which is what the unit tests use.",
    "**Alert store.** Every dense community above the alert density becomes one MongoDB document (accounts, density, certified "
    "ratio, batch). Documents are written as upserts keyed by stream, batch and rank, so a micro-batch that Spark delivers twice "
    "does not create duplicates.",
    "**Baselines.** Exact peeling on one machine is the reference required by the scope rule. The static distributed algorithm "
    "of Bahmani et al. is implemented on GraphFrames (`aggregateMessages`) as the Spark-native alternative that recomputes from "
    "scratch.",
    "**Supervised detectors (Kaggle).** The peeling state is also read as features of an account: its removal weight, its "
    "weighted core number, its rank in the peeling order, the density of the set left when it is removed, and membership of the "
    "densest set. XGBoost and a two-layer GraphSAGE are trained with and without these features.",
]
T["tables"] = {
    "bound_statements": {
        "title": "Guarantees proved for DSpade (docs/BOUND.md)",
        "header": ["Result", "Statement", "Meaning"],
        "rows": [
            ["Theorem 1", "g(Ŝ) is the true density of a real set of accounts, and g(Ŝ) ≤ g*.", "The answer is never an over-estimate."],
            ["Theorem 2", "g* ≤ U, the largest local removal weight over all partitions.", "An upper bound without any communication."],
            ["Theorem 3", "Best local set ≥ g*/2 − χ̄, where χ̄ is the average cut weight of a partition's densest ghost set.",
             "Without round 2 the loss is governed by the cut."],
            ["Theorem 4", "Every set whose vertices all keep peeling weight > θ inside the set lies inside C. If g* > θ, the optimum lies inside C.",
             "The candidates cannot miss a sufficiently dense set."],
            ["Theorem 5", "g* ≤ Ū = min(U, max(θ, U_H)). If θ < g(Ŝ) ('covered') then g(Ŝ) ≥ g*/2. Always g(Ŝ) ≥ ½(g* − ℓ) and g(Ŝ) ≥ ½g* − χ̄, "
                          "where ℓ is the share of the optimum's weight outside C.",
             "Main result: the guarantee of exact peeling, with a certificate computed online."],
            ["Corollary 6", "½·g(S_ex) − min(χ̄, ½ℓ) ≤ g(Ŝ) ≤ 2·g(S_ex), and g(S_ex) − g(Ŝ) ≤ Ū − g(Ŝ).", "Error against exact peeling (the scope rule)."],
            ["Theorem 7", "Per batch: ≤ 4|ΔE| routing records, ≤ k·B candidate records per direction, ≤ 2·min(|E|, C(kB, 2)) candidate-pair records.",
             "Traffic does not depend on the number of vertices or on the stored graph."],
            ["Theorem 8", "Theorems 1 to 7 hold after every batch.", "The error does not build up over time."],
        ],
        "note": "",
    },
    "dataset_links": {
        "title": "Datasets and links",
        "header": ["Dataset", "Link", "Licence and source"],
        "rows": [
            ["PaySim", f"[{PAYSIM}]({PAYSIM})", "CC BY-SA 4.0. Synthetic mobile-money log (Lopez-Rojas et al., 2016)."],
            ["Elliptic Bitcoin", f"[{ELLIPTIC}]({ELLIPTIC})", "CC BY-NC-ND 4.0. Real Bitcoin transaction graph (Weber et al., 2019)."],
            ["Synthetic UPI-like", f"Generated by `dspade/data/upi.py` in the repository", "MIT (repository). Fully reproducible from a seed."],
        ],
        "note": "",
    },
}
T["data_intro"] = [
    "The brief names PaySim, Elliptic Bitcoin and synthetic UPI-like graphs. All three are read into one common structure, an "
    "*edge stream*: source, destination, weight, time step and labels, sorted by time. Table 3 lists the sizes as used in the "
    "study (after preprocessing).",
]
T["data_desc"] = [
    "**PaySim** is a simulated month of mobile-money transactions (6,362,620 rows, 744 hourly steps, 11 columns), calibrated on "
    "real logs. 8,213 transactions are labelled as fraud, all of type TRANSFER or CASH_OUT. Accounts are the vertices and "
    "transactions the edges. The graph is extremely sparse: most sending accounts appear once, so it contains almost no dense "
    "groups. It is the stress test for size and for a graph *without* the structure peeling looks for.",
    "**Elliptic** is a real Bitcoin graph: 203,769 transactions (vertices) and 234,355 payment flows (edges) over 49 time steps, "
    "with 165 anonymised features per transaction. 4,545 transactions are labelled illicit, 42,019 licit and the rest unknown. "
    "Edges only connect transactions of the same time step.",
    "**Synthetic UPI-like graphs** model consumer-to-merchant and person-to-person payments: log-normal user activity, Zipf "
    "merchant popularity, log-normal amounts and a daily rhythm. Fraud rings of 30 mule accounts are planted: within a few hours "
    "the members send each other several transfers, and also pay popular merchants as camouflage. The members of the rings are "
    "the ground truth. The generator scales to tens of millions of transactions and is the dataset on which graph size is varied.",
]
T["data_prep"] = [
    "- **Common steps.** Account or transaction identifiers are mapped to dense integers in order of first appearance; "
    "self-transfers are dropped; the stream is sorted by time step (stable). Parallel edges are kept and add their weights.",
    "- **PaySim.** The CSV is read in chunks. Edge weight for DW is log(1 + amount); rows with a non-positive amount are dropped. "
    "The edge label is `isFraud`; an account is labelled fraud if it takes part in a fraudulent transaction. For the supervised "
    "task the rows of type TRANSFER and CASH_OUT are classified, with a split by time (first 55 % of the hours for training, the "
    "next 15 % for validation, the rest for testing).",
    "- **Elliptic.** The class column is mapped to illicit = 1, licit = 0, unknown = −1 (unknown vertices stay in the graph but "
    "are not scored). An edge gets the later time step of its two ends. Edge weights are 1, because amounts are not published. "
    "Supervised split: time steps 1 to 29 for training, 30 to 34 for validation, 35 to 49 for testing.",
    "- **UPI-like.** Nothing to clean. The DW weight is log(1 + amount). Graphs of different sizes and seeds are generated on the "
    "fly; supervised models are trained on one graph and tested on another.",
    "- **Streaming.** For the Spark job the stream is written as 50 Parquet files in time order; each file is one micro-batch.",
]
T["setup_intro"] = [
    "The whole study runs from two scripts of the repository (`experiments/run_all.py`, `experiments/train_models.py`) on Kaggle; "
    "the unit tests and a small profile also run on a laptop. Table 4 gives the environment and the parameters.",
]
T["setup_metrics"] = [
    "**Metrics.** *Error against exact peeling*: the ratio g(DSpade) / g(exact peeling) after each micro-batch, its worst value, "
    "and the certified ratio g(DSpade) / Ū that the system reports itself. *Update latency*: wall-clock time of one micro-batch "
    "for static re-peeling, incremental peeling on one machine and DSpade. *Scalability*: latency against graph size, number of "
    "partitions and Spark cores. *Detection F1*: precision, recall and F1 of the accounts in the reported communities against "
    "the labelled fraud accounts. *Communication*: records exchanged per batch.",
    "**How DSpade's time is reported.** On one core the partitions are processed one after another ('in turn'), which is "
    "measured directly. With one core per partition the batch takes the routing time, plus the slowest partition of each round, "
    "plus the coordinator ('in parallel'); this is computed from the measured per-partition times. The Spark numbers are real "
    "end-to-end times in local mode and include Spark's task overhead.",
]
R = RESULTS(S)
T["tables"].update(R.pop("tables", {}))
T.update(R)
T["repo_table"] = [
    ["Repository", f"[{repo}]({repo})"],
    ["Committed version", commit],
    ["Branch", "main"],
    ["Licence", "MIT"],
]
T["repo"] = [
    "The repository contains the library (`dspade/`), the proofs (`docs/BOUND.md`), the tests (`tests/`), the experiment and "
    "training scripts (`experiments/`), the Kaggle kernel builder (`kaggle/build.py`), the result tables and figures of this "
    "report (`experiments/results/`, `docs/figures/`) and the script that builds this document (`report/`). The README explains "
    "how to install it and how to repeat every number.",
]
T["references"] = [
    "J. Jiang, Y. Li, B. He, B. Hooi, J. Chen, J. K. Z. Kang. Spade: A real-time fraud detection framework on evolving graphs. PVLDB 16(3):461-469, 2023.",
    f"J. Jiang, Z. Zhang, B. Luo, B. He, M. Chen, W. Wang, J. Chen. Spade: A real-time fraud detection framework (demonstration). PVLDB 17(12):4253-4256, 2024. {PAPER}",
    "M. Charikar. Greedy approximation algorithms for finding dense components in a graph. APPROX, 2000.",
    "B. Hooi, H. A. Song, A. Beutel, N. Shah, K. Shin, C. Faloutsos. FRAUDAR: Bounding graph fraud in the face of camouflage. KDD, 2016.",
    "B. Bahmani, R. Kumar, S. Vassilvitskii. Densest subgraph in streaming and MapReduce. PVLDB 5(5):454-465, 2012.",
    "E. A. Lopez-Rojas, A. Elmir, S. Axelsson. PaySim: A financial mobile money simulator for fraud detection. EMSS, 2016.",
    "M. Weber et al. Anti-money laundering in Bitcoin: experimenting with graph convolutional networks for financial forensics. KDD Workshop on Anomaly Detection in Finance, 2019. arXiv:1908.02591.",
    "A. Dave, A. Jindal, L. E. Li, R. Xin, J. Gonzalez, M. Zaharia. GraphFrames: an integrated API for mixing graph and relational queries. GRADES, 2016.",
    "M. Armbrust et al. Structured Streaming: a declarative API for real-time applications in Apache Spark. SIGMOD, 2018.",
    "W. Hamilton, R. Ying, J. Leskovec. Inductive representation learning on large graphs. NeurIPS, 2017.",
    "T. Chen, C. Guestrin. XGBoost: a scalable tree boosting system. KDD, 2016.",
]
json.dump(T, sys.stdout, indent=1, ensure_ascii=False)
