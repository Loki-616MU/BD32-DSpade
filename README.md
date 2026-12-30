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

<!-- RESULTS -->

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

<!-- LIMITATIONS -->

## Licence

MIT, see [LICENSE](LICENSE). The datasets keep their own licences (PaySim: CC BY-SA 4.0,
Elliptic: CC BY-NC-ND 4.0).
