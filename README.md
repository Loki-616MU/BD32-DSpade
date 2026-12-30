# DSpade: distributed incremental dense-subgraph maintenance

Course project **BD-32** (Unit 4, graph processing). Base paper: Jiang et al., *Spade: A Real-Time
Fraud Detection Framework on Evolving Graphs*, PVLDB 17, 2024
([pdf](https://vldb.org/pvldb/vol17/p4253-jiang.pdf)).

Spade keeps a peeling sequence of a transaction graph up to date after every new edge, so the
densest subgraph (a candidate fraud community) is always available without peeling the graph
again. Its incremental peeling runs on **one machine**. DSpade removes that limit:

- the graph is split into `k` vertex partitions, and each partition keeps its own Spade peeling
  sequence, which it updates in parallel on Apache Spark;
- per batch, a partition sends at most `B` candidate vertices to the coordinator, so the
  communication is bounded by `B` and `k` and not by the size of the graph;
- every answer comes with a **certificate**: an upper bound on the optimum density computed from
  the same summaries, and a proof of when the answer is as good as exact peeling.

![Block diagram](docs/figures/architecture.png)

## What is in the repository

| Path | Content |
|---|---|
| `dspade/core` | Spade on one machine: exact peeling, incremental peeling (reference version and a Numba version), weighting schemes DG, DW, FD |
| `dspade/dist` | DSpade: router and partitioners, partition worker, coordinator, driver with the certificate |
| `dspade/spark` | Spark backend (one task per partition), Structured Streaming job, MongoDB and JSONL alert sinks, GraphFrames baseline |
| `dspade/data` | Loaders for PaySim and Elliptic, generator for UPI-like graphs |
| `dspade/eval` | Metrics, experiment helpers, peeling features for supervised models |
| `experiments` | The study (`run_all.py`), model training (`train_models.py`), tables and figures |
| `docs/BOUND.md` | The approximation bound: statements and proofs |
| `docs/DESIGN.md`, `docs/DATASETS.md`, `docs/FACTS.md` | Design contract, datasets and preprocessing, facts taken from the paper and the tools |
| `tests` | 61 tests: correctness of the incremental peeling, the bound on random graphs, Spark, MongoDB |
| `kaggle/build.py` | Builds the Kaggle kernels that produced the results below |
| `report` | Generator of the Word report and the report itself (`report/BD32_Report.docx`) |

## How it works

For a vertex set `S`, `f(S)` is the sum of the vertex weights and of the weights of the edges
inside `S`, and the density is `g(S) = f(S) / |S|`. Greedy peeling removes the vertex with the
smallest peeling weight again and again; the best suffix of the removal order has a density of at
least half of the optimum `g*`.

Per batch of new edges, DSpade does four things.

1. **Route.** The driver assigns new vertices to partitions (`hash`, or `affinity`: next to the
   neighbour seen first, with a balance limit) and sends each edge to the partition of each
   endpoint. An edge with endpoints in two partitions is a *cut* edge; each side stores its
   weight as extra vertex weight of its own endpoint (the *ghost graph*).
2. **Local update (round 1).** Each partition runs Spade's incremental reordering on its ghost
   graph and returns a summary: the last `B` vertices of its sequence (the candidates), a
   threshold `θ` (the largest peeling weight among the vertices it did not send), an upper bound
   and the density of its best local set.
3. **Boundary round (round 2).** The driver broadcasts the candidate set `C`; partitions return
   the edges between candidates. The coordinator peels the small graph `G[C]` exactly.
4. **Answer and certificate.** The answer `Ŝ` is the denser of the coordinator's set and the best
   local set. With `Ū = min(U, max(θ, U_H))`, the following always holds:
   `g(Ŝ) ≤ g* ≤ Ū`, so `g(Ŝ)/Ū` is a ratio that is known online. If `θ < g(Ŝ)` (the batch is
   *covered*), then `g(Ŝ) ≥ g*/2`, the same guarantee as exact peeling.

The proofs are in [docs/BOUND.md](docs/BOUND.md): soundness, the upper bound, the bound without
any communication (`½ g* − χ̄`), coverage, the main theorem, the comparison with exact peeling,
the communication bound and the absence of drift over time. The tests check every inequality on
random graphs and on every batch of the study.

## Install

Python 3.10 or newer. Spark needs Java 17 or 21.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[spark,eval,train,dev]"
```

Without Spark (`pip install -e ".[dev]"`) the library, the in-process backend and 56 of the tests
still work.

## Use

```python
from dspade import DSpade, edge_weights, make_upi

stream = make_upi(n_users=20_000, n_merchants=1_000, n_tx=200_000, n_rings=6, seed=7)
w = edge_weights(stream, "DW")                    # DG: 1, DW: log(1 + amount), FD: Fraudar
engine = DSpade(k=4, budget=512, partitioner="affinity", top_m=6, max_size=200)

r = engine.process_batch(stream.src[:20_000], stream.dst[:20_000], w[:20_000])
print(r.density, r.vertices, r.ratio, r.covered, r.communities)
```

`python examples/quickstart.py` runs this on the whole stream and compares the result with exact
peeling. On Spark, with alerts in MongoDB:

```python
from dspade.spark.session import make_session
from dspade.spark.backend import SparkBackend
from dspade.spark.streaming import run_stream, write_stream_files
from dspade.spark.alerts import MongoAlertSink

spark = make_session(master="local[4]")
engine = DSpade(k=4, budget=512, backend=SparkBackend(spark, 4, "/tmp/dspade/state"))
write_stream_files("/tmp/dspade/in", stream.src, stream.dst, w, stream.t, edges_per_file=5_000)
log = run_stream(spark, engine, "/tmp/dspade/in", "/tmp/dspade/checkpoint",
                 sink=MongoAlertSink("mongodb://localhost:27017"), stream_name="upi")
```

Alerts are written as upserts with the key `stream:batch:rank`, so a micro-batch that Spark
delivers twice does not create duplicate alerts. Without MongoDB, `JsonlAlertSink(path)` writes
the same documents to a file.

## Tests

```bash
pytest                                   # 60 tests, the MongoDB server test is skipped
MONGO_URI=mongodb://localhost:27017 pytest tests/test_spark.py   # includes a real MongoDB server
```

## Datasets

| Dataset | Link | Use |
|---|---|---|
| PaySim | https://www.kaggle.com/datasets/ealaxi/paysim1 | 6,362,620 simulated mobile-money transactions, 8,213 fraudulent |
| Elliptic Bitcoin | https://www.kaggle.com/datasets/ellipticco/elliptic-data-set | 203,769 transactions, 234,355 payment flows, 4,545 illicit |
| UPI-like (synthetic) | `dspade.data.upi.make_upi` | Person-to-merchant and person-to-person payments with planted fraud rings |

Description, licences and preprocessing: [docs/DATASETS.md](docs/DATASETS.md). The two public
datasets are not copied into this repository; put them in `data/raw/` or pass their paths.

<!-- RESULTS:BEGIN -->
## Results

The numbers below come from Kaggle sessions; all tables are in [experiments/results/kaggle/SUMMARY.md](experiments/results/kaggle/SUMMARY.md) and the raw measurements next to it. The report with the discussion is [report/BD32_Report.docx](report/BD32_Report.docx).

The project reproduced Spade's incremental peeling on one machine (66 to 6,715 times faster than re-peeling for single-edge updates, same densities) and extended it to DSpade, a partition-aware version for Spark in which each partition maintains its own peeling order and talks to a coordinator in two rounds of bounded size.

The approximation bound was proved and is reported online as a certificate. In 2,214 comparisons with exact peeling on PaySim, Elliptic and UPI-like graphs no proved inequality was violated. With four partitions the mean density ratio to exact peeling is at least 0.99 from B = 256, and from B = 4,096 the answer is within 1 % of exact peeling in every batch. The boundary round is what makes this possible: with local sets only, the ratio falls as Theorem 3 predicts.

A micro-batch is 9.5 to 65.1 times cheaper than re-peeling with one core per partition, the cost per batch grows much more slowly than the graph up to 10,051,828 edges, and the complete Structured Streaming job writes its alerts to MongoDB without duplicates. On the UPI-like graph its communities detect the planted rings as well as exact peeling once the budget is large enough (F1 0.894 against 0.857). Where fraud is not dense (PaySim, Elliptic), peeling alone does not detect it, and the peeling state helps a supervised model only when few other features are available. The natural next steps are deletions, a run on a real cluster, and moving accounts between partitions when the placement turns out badly.

**Error against exact peeling for different budgets (k = 4, affinity partitioner, FD weights)**

| Dataset | Budget B | Density ratio, mean | Density ratio, worst batch | Certified ratio, mean | Batches covered | Candidates | Records exchanged per batch |
|---|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 64 | 0.879 | 0.314 | 0.207 | 2 % | 256 | 3,739 |
| UPI-like (synthetic) | 512 | 1.017 | 0.836 | 0.514 | 20 % | 2,048 | 42,630 |
| UPI-like (synthetic) | 2,048 | 1.005 | 0.985 | 0.689 | 41 % | 8,192 | 157,541 |
| PaySim | 64 | 1.001 | 1.000 | 0.595 | 0 % | 256 | 1,433 |
| PaySim | 512 | 1.001 | 1.000 | 0.595 | 0 % | 2,048 | 11,267 |
| PaySim | 2,048 | 1.001 | 1.000 | 0.595 | 0 % | 8,192 | 44,984 |
| Elliptic | 64 | 0.892 | 0.706 | 0.463 | 10 % | 256 | 2,191 |
| Elliptic | 512 | 1.000 | 1.000 | 0.733 | 100 % | 2,048 | 16,132 |
| Elliptic | 2,048 | 1.000 | 1.000 | 0.733 | 100 % | 8,153 | 55,841 |

![Error against exact peeling](docs/figures/accuracy_budget.png)

**Update latency per micro-batch in milliseconds (k = 4, B = 512, FD weights)**

| Dataset | Batch (edges) | Static re-peel | Incremental, one machine | DSpade, partitions in turn | DSpade, partitions in parallel | DSpade on Spark (local) |
|---|---|---|---|---|---|---|
| UPI-like (synthetic) | 100 | 498 | 12.1 | 51.5 | 26.3 | 502 |
| UPI-like (synthetic) | 1,000 | 538 | 46.8 | 53.9 | 26.4 | 469 |
| UPI-like (synthetic) | 10,000 | 588 | 213 | 83.0 | 37.8 | 505 |
| UPI-like (synthetic) | 100,000 | 907 | 630 | 224 | 95.1 | 794 |
| PaySim | 100 | 3,918 | 179 | 301 | 60.2 | 902 |
| PaySim | 1,000 | 3,957 | 181 | 307 | 61.6 | 1,015 |
| PaySim | 10,000 | 4,177 | 197 | 331 | 68.1 | 1,317 |
| PaySim | 100,000 | 7,148 | 398 | 680 | 167 | 2,147 |
| Elliptic | 100 | 74.0 | 2.50 | 12.3 | 6.19 | 369 |
| Elliptic | 1,000 | 84.2 | 3.91 | 13.8 | 6.65 | 411 |
| Elliptic | 10,000 | 128 | 12.0 | 23.4 | 10.4 | 619 |

![Update latency](docs/figures/latency.png)

**Checks of the proved bounds on all measured batches**

| Check | Count | Expected |
|---|---|---|
| Rows with an exact-peeling reference | 2,214 |  |
| g(DSpade) > upper bound (Theorems 2 and 5.1) | 0 | must be 0 |
| g(exact peeling) > upper bound (Theorem 5.1) | 0 | must be 0 |
| covered, yet g(DSpade) < g(exact)/2 (Theorem 5.2, Corollary 6) | 0 | must be 0 |
| g(DSpade) > 2 g(exact peeling) (Corollary 6) | 0 | must be 0 |
| g(exact) - g(DSpade) > upper bound - g(DSpade) (Corollary 6) | 0 | must be 0 |
| g(DSpade) < g(exact)/2 - chi-bar, local sets only (Theorem 3) | 0 | must be 0 |
| candidates > k x B (Theorem 7) | 0 | must be 0 |
| candidate pair records > candidates x (candidates - 1) (Theorem 7) | 0 | must be 0 |
| routing records > 4 x batch edges (Theorem 7) | 0 | must be 0 |
| k = 1: density differs from exact peeling by more than 0.01 % | 0 | must be 0 |

![Certificate](docs/figures/certificate.png)

**Supervised detectors without and with peeling features (test split, fraud class)**

| Task | Model | Features | F1 (mean ± sd) | Precision | Recall | PR-AUC |
|---|---|---|---|---|---|---|
| UPI-like | xgboost | degree | 0.973 ± 0.003 | 0.991 | 0.956 | 0.985 |
| UPI-like | xgboost | degree+peel | 0.981 ± 0.010 | 0.986 | 0.975 | 0.992 |
| UPI-like | xgboost | peel_only | 0.974 ± 0.006 | 0.971 | 0.978 | 0.991 |
| Elliptic | xgboost | local | 0.760 ± 0.015 | 0.851 | 0.689 | 0.775 |
| Elliptic | xgboost | local+peel | 0.773 ± 0.018 | 0.886 | 0.688 | 0.777 |
| Elliptic | xgboost | all | 0.741 ± 0.020 | 0.747 | 0.736 | 0.789 |
| Elliptic | xgboost | all+peel | 0.727 ± 0.008 | 0.715 | 0.740 | 0.788 |
| Elliptic | xgboost | peel_only | 0.148 ± 0.011 | 0.089 | 0.535 | 0.102 |
| Elliptic | mlp | all | 0.524 ± 0.018 | 0.501 | 0.551 | 0.353 |
| Elliptic | mlp | all+peel | 0.522 ± 0.019 | 0.461 | 0.602 | 0.340 |
| Elliptic | graphsage | all | 0.555 ± 0.041 | 0.538 | 0.580 | 0.544 |
| Elliptic | graphsage | all+peel | 0.563 ± 0.026 | 0.536 | 0.593 | 0.567 |
| PaySim | xgboost | tx | 0.455 ± 0.010 | 0.741 | 0.329 | 0.462 |
| PaySim | xgboost | tx+peel | 0.524 ± 0.057 | 0.721 | 0.412 | 0.575 |
| PaySim | xgboost | tx+balance | 0.947 ± 0.000 | 0.937 | 0.957 | 0.991 |
| PaySim | xgboost | tx+balance+peel | 0.934 ± 0.001 | 0.939 | 0.930 | 0.987 |
<!-- RESULTS:END -->

## Reproduce the results

Locally (the quick profile takes about 12 minutes on a 12-core laptop):

```bash
python experiments/run_all.py --profile quick --datasets upi,paysim,elliptic \
    --paysim data/raw/paysim/PS_20174392719_1491204439457_log.csv \
    --elliptic data/raw/elliptic/elliptic_bitcoin_dataset --out experiments/results/local
python experiments/train_models.py --out experiments/results/local_train \
    --paysim data/raw/paysim/PS_20174392719_1491204439457_log.csv \
    --elliptic data/raw/elliptic/elliptic_bitcoin_dataset
python experiments/summarize.py --results experiments/results/local --train experiments/results/local_train
python experiments/make_figures.py --results experiments/results/local --train experiments/results/local_train --out docs/figures
```

On Kaggle (the results in this repository): `python kaggle/build.py <kaggle user>` writes two
script kernels into `kaggle/_pkg/`. They contain the source of this repository, attach the two
public datasets, start a MongoDB server for the alert sink, and run the test suite before the
study.

```bash
kaggle kernels push -p kaggle/_pkg/study
kaggle kernels push -p kaggle/_pkg/train --accelerator NvidiaTeslaT4
```

The Word report is built from the result tables:

```bash
(cd report && npm install)
python report/make_text.py experiments/results/kaggle <repository url> <commit> > report/text.json
node report/build_report.js experiments/results/kaggle docs/figures report/text.json report/BD32_Report.docx
```

<!-- LIMITATIONS:BEGIN -->
## Limitations

- **Insertions only.** Like the algorithm it extends, DSpade handles new transactions. Deleting or expiring edges (a sliding window) needs a decremental repair of the peeling order, which is not implemented.
- **The one-half guarantee is certified per batch, not always.** It holds whenever the batch is *covered*. Otherwise the answer is still certified against the upper bound Ū, but that ratio can be loose (PaySim: no batch covered).
- **The budget B has to be chosen,** and with hash placement on a graph without a compact dense core no practical B is enough (PaySim, Table 8). Reporting many communities needs a much larger budget than finding the densest one (Section 5.6). The affinity placement is greedy and never moves an account later, so a bad early decision stays.
- **Driver and coordinator are single processes.** The router keeps the partition of every account in memory, and the coordinator peels up to k × B candidates. Both are small compared with the graph, but they are not distributed.
- **One host, no cluster.** All measurements come from Kaggle sessions with 4 cores each and Spark in local mode. The 'in parallel' times are computed from measured per-partition times, there is no network, and partition state is kept in memory-mapped files on the local disk. On a real cluster the state needs storage that every executor can reach, and recovery of that state after a lost executor is not implemented beyond replay-safe batches.
- **Single-edge updates can be slow on flat graphs.** On PaySim one insertion scans more than half of the peeling order, because millions of accounts have equal or almost equal peeling weights (Section 5.1). Micro-batches spread this cost over many edges, they do not remove it.
- **Density is a weak fraud signal on two of the three datasets.** On PaySim and Elliptic neither exact peeling nor DSpade detects the labelled fraud. The UPI-like graphs are synthetic and contain rings by construction; they are not real UPI data.
- **Baselines and models are modest.** The GraphFrames baseline was run on graphs of up to about a million edges, the FD weights are fixed when an edge arrives, and the neural models are small and not tuned.
<!-- LIMITATIONS:END -->

## Licence

MIT, see [LICENSE](LICENSE). The datasets keep their own licences (PaySim: CC BY-SA 4.0,
Elliptic: CC BY-NC-ND 4.0).
