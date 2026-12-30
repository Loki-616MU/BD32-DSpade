# BD-32 design: DSpade — partition-aware incremental dense-subgraph maintenance

Base paper: Jiang et al., *Spade: A Real-Time Fraud Detection Framework on Evolving Graphs* (PVLDB 16(3) 2023; demo PVLDB 17(12) 2024).
Limitation addressed: Spade's incremental peeling runs on one machine. DSpade partitions it, bounds the
communication between partitions, and states how far the answer can be from exact peeling.

## 1. Model (same as Spade)

- Graph `G = (V, E)`, undirected for density purposes. A transaction `src -> dst` with weight `c > 0` is an
  undirected weighted edge; parallel edges add their weights; a self-loop adds its weight to the vertex weight.
- Vertex weight `a_u >= 0`, edge weight `c_uv > 0`.
- `f(S) = sum_{u in S} a_u + sum_{(u,v) in E, u,v in S} c_uv`, density `g(S) = f(S) / |S|`.
- Peeling weight `w_u(S) = a_u + sum_{v in S, (u,v) in E} c_uv`.
- Greedy peeling: `S_0 = V`; step `i` removes `u_i = argmin_{u in S_{i-1}} w_u(S_{i-1})`, recording
  `delta_i = w_{u_i}(S_{i-1})`. Output: the suffix `S_i` with the largest `g(S_i)`. Known guarantee: `g >= g*/2`.
- A *valid peeling sequence* is any order in which every removed vertex has minimum peeling weight among
  the vertices still present (ties may be broken either way).

## 2. Packages

```
dspade/
  core/       single-machine Spade (objective 1)
    reference.py   pure-Python oracle: static peel, incremental insert, validity checker
    fast.py        numba kernels on flat arrays: IncPeeler, static_peel_fast
  data/       datasets -> common EdgeStream (PaySim, Elliptic, synthetic UPI)
  dist/       partitioner, partition worker, coordinator, in-process cluster (objective 2)
  spark/      Structured Streaming job, GraphFrames static baseline, MongoDB alert sink
  eval/       metrics (density error, Jaccard, F1, latency), experiment runners (objective 4)
docs/         DESIGN.md, BOUND.md (objective 3: theorems and proofs), FACTS.md
experiments/  runnable scripts, results (csv/json), figures
kaggle/       kernels run on Kaggle (Spark scalability on CPU, GPU-trained detectors)
report/       script that builds the Word report from results
tests/
```

## 3. Core API contract (`dspade.core`)

Vertices are dense ints `0..n-1`. All arrays are numpy (`int64` ids, `float64` weights).

```python
# reference.py  (clarity over speed; this is the oracle the fast code is tested against)
@dataclass
class PeelResult:
    order: np.ndarray      # int64[n], first-peeled first
    delta: np.ndarray      # float64[n], delta[i] = peeling weight of order[i] when removed
    best_start: int        # densest suffix is order[best_start:]
    best_density: float

def static_peel(n, src, dst, w, a=None) -> PeelResult
def is_valid_peeling(n, src, dst, w, a, order, delta=None, tol=1e-9) -> bool
def best_suffix(delta) -> tuple[int, float]      # argmax_i sum(delta[i:]) / (n - i); first max wins

class RefIncPeeler:        # dict-based incremental Spade, same public methods as IncPeeler below

# fast.py
def static_peel_fast(n, src, dst, w, a=None) -> PeelResult      # numba, CSR + heap

class IncPeeler:
    def __init__(self, store_dir: str | None = None, vertex_capacity=1024, edge_capacity=4096)
    @classmethod
    def open(cls, store_dir: str) -> "IncPeeler"    # re-attach to a stored state in O(1) (np.memmap)
    n: int                                          # vertices
    m: int                                          # stored edge records
    version: int                                    # number of apply() calls completed
    def apply(self, src, dst, w, n_new: int = 0, new_a=None, vw_idx=None, vw_val=None) -> dict
        # One batch. First appends n_new vertices (ids n..n+n_new-1, weights new_a or 0), then adds
        # vw_val[j] (>0) to the vertex weight of vw_idx[j], then inserts the edges. All endpoints must be < n.
        # Restores a valid peeling sequence by local reordering (Spade), not by re-peeling.
        # Returns stats: {"scanned": int, "moved": int, "seconds": float}
    def order(self) -> np.ndarray                   # copy, first-peeled first
    def delta(self) -> np.ndarray                   # aligned with order()
    def position(self) -> np.ndarray                # position[v] = index of v in order()
    def vertex_weight(self) -> np.ndarray           # a[v] (including added vertex weight)
    def densest(self) -> tuple[int, float]          # best_suffix(delta())
    def neighbors(self, v: int) -> tuple[np.ndarray, np.ndarray]   # (ids, weights), parallel edges may repeat
    def flush(self) -> None                         # persist metadata; arrays are already in place when store_dir is set
```

Requirements:
- After every `apply`, `is_valid_peeling(...)` holds for the graph accumulated so far.
- Deterministic: the same sequence of calls gives the same order.
- With `store_dir`, every array lives in an `np.memmap` file in that directory and is updated in place, so
  another process can `IncPeeler.open(dir)` and continue without loading or pickling the graph. Arrays grow
  by doubling.
- The cost of `apply` must depend on the affected region, not on `n` (apart from `densest()`, which is one
  vectorised pass).
- Insertions only. Deletions are out of scope (noted as a limitation).

## 4. Data contract (`dspade.data`)

```python
@dataclass
class EdgeStream:
    name: str
    n_nodes: int
    src: np.ndarray        # int64[m]  dense node ids
    dst: np.ndarray        # int64[m]
    w: np.ndarray          # float64[m] edge suspiciousness weight (> 0)
    t: np.ndarray          # int64[m]  time step, non-decreasing
    edge_label: np.ndarray # int8[m]   1 fraud, 0 legit, -1 unknown
    node_label: np.ndarray # int8[n]   1 fraud, 0 legit, -1 unknown
    node_x: np.ndarray | None   # float32[n, d] node features when the dataset has them
    meta: dict
    def batches(self, batch_size=None, by_time=False): ...   # yields index slices in stream order
    def save(path) / EdgeStream.load(path)                   # .npz

def load_paysim(csv_path, sample_frac=None, max_rows=None, weight="log_amount", seed=0) -> EdgeStream
def load_elliptic(dir_path, weight="unit") -> EdgeStream
def make_upi(n_users=..., n_merchants=..., n_tx=..., n_rings=..., ring_size=..., seed=0, ...) -> EdgeStream
```

## 5. Distributed algorithm (`dspade.dist`), summary

Vertex partitioning into `k` parts. Each partition `p` keeps one `IncPeeler` over its own vertices with
its internal edges; every cut edge `(u, v)` adds its weight to the *vertex weight* of `u` in `u`'s partition
and of `v` in `v`'s partition ("ghost weight"), and is remembered in a cut-edge list on both sides.

Per micro-batch:
1. **Route** (driver): assign new vertices to partitions (hash, or affinity/LDG to keep heavy edges
   inside one partition); split the batch into internal edges and cut edges.
2. **Local update** (one task per touched partition, no communication): `IncPeeler.apply(...)`.
   The task returns a summary of bounded size: the last `B` vertices of its peeling sequence
   (candidates), its best true-density suffix, and the certificate `UB_p = max_i delta_i`.
3. **Boundary round** (bounded communication): the driver broadcasts the candidate set `C`
   (at most `k*B` ids); each partition returns only the edges with both endpoints in `C`.
4. **Coordinate** (driver): exact peeling of the candidate graph `H = G[C]`; the answer is the densest of
   the local sets and the coordinator's set; the certified ratio is `g(answer) / max_p UB_p`.
   Dense communities above the alert threshold are written to MongoDB.

Guarantees are proved in `docs/BOUND.md`.
