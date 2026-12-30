# BD-32 (D-Spade) Research Facts

Compiled 2026-12-30 from local PDFs and live official endpoints. Every statement carries its source; unverified items are marked `not verified` and collected at the end.

---

## Part A — Base Papers

Short source keys used below:
- **A1**: `A1_Jiang_2022_Spade.pdf` — Jiang et al., PVLDB 16(3):461–469, 2022 (`doi:10.14778/3570690.3570696`).
- **A1-full**: Complete version cited as `[20]` in A1 (`https://arxiv.org/pdf/2211.06977`).
- **A2**: `A2_Jiang_2024_SpadeDemo.pdf` — Jiang et al., PVLDB 17(12):4253–4256, 2024 (`doi:10.14778/3685800.3685848`).
- **A8**: `A8_Bahmani_2012_DensestSubgraphMapReduce.pdf` — Bahmani, Kumar, Vassilvitskii, PVLDB 5(5):454–465, 2012.

### A.1 Exact Definitions & Peeling Guarantee (A1)

| Concept | Definition / Formula | Source |
|---|---|---|
| Graph $G$ | Directed weighted graph $G=(V,E)$, $E\subseteq V\times V$; induced subgraph $G[S]=(S,E[S])$ with $E[S]=\{(u,v)\in E \mid u,v\in S\}$ | A1, Sec. 2.1, p. 462 |
| Vertex suspiciousness | $a_i \ge 0$ for vertex $u_i \in V$ | A1, Sec. 2.1, p. 462 |
| Edge suspiciousness | $c_{ij} > 0$ (prose also says "nonnegative") for edge $(u_i,u_j) \in E$ | A1, Sec. 2.1, p. 462 |
| Total weight $f(S)$ | $f(S) = \sum_{u_i \in S} a_i + \sum_{u_i,u_j \in S \wedge (u_i,u_j)\in E} c_{ij}$ (Eq. 1) | A1, Sec. 2.1, p. 462 |
| Density metric $g(S)$ | $g(S) = f(S) / |S|$ (Property 3.1 writes $|f(S)|/|S|$; conditions: $a_i \ge 0$, $c_{ij} > 0$) | A1, Sec. 2.1, p. 462; Sec. 3.1, p. 464 |
| Peeling weight $w_{u_i}(S)$ | Decrease in $f$ when removing $u_i$ from $S$: $w_{u_i}(S) = a_i + \sum_{(u_j\in S)\wedge((u_i,u_j)\in E)} c_{ij} + \sum_{(u_j\in S)\wedge((u_j,u_i)\in E)} c_{ji}$ (Eq. 2) | A1, Sec. 2.2, p. 463 |
| Peeling sequence $O$ | Start $S_0=V$; step $i$ removes $u_i \in S_{i-1}$ maximizing $g(S_{i-1}\setminus\{u_i\})$ (Alg. 1, lines 1–5); $O=[u_1,\dots,u_{|V|}]$ with $\{u_i\}=S_{i-1}\setminus S_i$, $\Delta_i=w_{u_i}(S_i)$; returns $S^P=\arg\max_{S_i} g(S_i)$. Static complexity: $O(|E|\log|V|)$ using a Min-Heap. | A1, Alg. 1, p. 462; Sec. 2.2, p. 463 |
| Approximation guarantee | **Lemma 2.1**: Let $S^P$ be the vertex set returned by the peeling algorithms and $S^*$ be the optimal vertex set; then $g(S^P) \ge \frac{1}{2} g(S^*)$. | A1, Sec. 2.2, Lemma 2.1, p. 463 |

### A.2 The Three Evaluated Instantiations (DG, DW, FD)

A1 gives only FD inline and defers DG and DW to Appendix F of A1-full (`https://arxiv.org/pdf/2211.06977`, p. 14).

| Instance | Density metric $g(S)$ | `vsusp(u)` | `esusp(u_i, u_j)` | Source |
|---|---|---|---|---|
| **DG** (Dense Subgraph, Charikar 2000) | $\|E[S]\| / \|S\|$ | $0$ (not separately shown; omitted in App. F) | $1$ | A1-full, App. F, p. 14 |
| **DW** (Dense Weighted Subgraph, Gudapati et al. 2021) | $\sum_{(u_i,u_j)\in E[S]} c_{ij} / \|S\|$ | $0$ (not separately shown; omitted in App. F) | $c_{ij}$ (edge weight, e.g. transaction amount) | A1-full, App. F, p. 14 |
| **FD** (Fraudar, Hooi et al. 2016) | $(\sum_{u_i\in S} a_i + \sum_{u_i,u_j\in S \wedge (u_i,u_j)\in E} c_{ij}) / \|S\|$ (Eq. 3) | $a_i$ (`g.weight[v]`, constant prior) | $1 / \log(x + c)$, $x$ = degree of object vertex, $c > 0$; code listings use `1 / log(g.deg[e.src] + 5)` | A1, Sec. 3.1, p. 464; A2, Sec. 2.3 & Listing 1, p. 4254; A1-full, App. F & Listing 2, p. 14 |

**FD degree-dependent weight caveat (important):**
- Inserting a new edge changes the degree $x$ of its object/source vertex, which lowers `1 / log(x + c)` for **existing** edges incident to that vertex (A1, Sec. 3.1, p. 464; A2, Listing 1, p. 4254).
- Neither A1 (Sec. 4.1–4.2), A2 (Sec. 2.2–2.3), nor A1-full (App. A, D, F) specifies any procedure to recompute or decrease the weights of already-inserted edges when degrees grow; Sec. 4.1 only assigns weight $\Delta = c_{ij}$ to the newly inserted edge $(u_i, u_j)$ and assumes **Lemma 4.1** ($O'[1:i-1]=O[1:i-1]$), which holds for fixed edge weights (A1, Sec. 4.1, p. 464). How Spade's private C++ code handles FD weight drift is `not verified` (code is NDA-gated per `https://github.com/samjjx/Spade`).

### A.3 Incremental Algorithms, Data Structures, Affected Area & Edge Grouping (A1)

- **Problem scope:** Edge insertions only ($\Delta G=(\Delta V, \Delta E)$, $G\oplus\Delta G=(V\cup\Delta V, E\cup\Delta E)$); no deletions in A1/A2 (A1, Sec. 2.1, p. 462; A2, Sec. 2.1, p. 4254).
- **Data structures (Listing 1):** Graph `_g` (adjacency list), `vector<Vertex> _seq` (peeling sequence $O$), `vector<double> _weight` (peeling weights $\Delta_i$), `vector<Edge> _benign_edges` (buffer for edge grouping), and a min-priority pending queue $T$ ordered by peeling weight (A1, Sec. 3.1 & Listing 1, p. 463–464; Sec. 4.1, p. 464).
- **Affected area ($G_{\mathcal{T}}$):** $G_{\mathcal{T}} = (V_{\mathcal{T}}, E_{\mathcal{T}})$ denotes the subgraph actually inspected by incremental algorithm $\mathcal{T}$ (A1, Sec. 4.1, p. 464).
- **Single-edge insertion (unnumbered algorithm $\mathcal{T}$, Sec. 4.1):**
  - New vertex $u$: insert at head of $O$ with $\Delta_0=0$ (A1, Sec. 4.1, p. 464).
  - New edge $(u_i,u_j)$ with $i<j$ and weight $\Delta=c_{ij}$: by **Lemma 4.1**, $O'[1:i-1]=O[1:i-1]$. Push $u_i$ into $T$; repeatedly compare head $u_{\min}$ (weight $\Delta_{\min}$) of $T$ with $u_k=O[k]$ ($k>i$, weight $\Delta_k$):
    - Case 1 ($\Delta_{\min}<\Delta_k$): pop $u_{\min}$ to $O'$, update priorities of $N(u_{\min})$ in $T$ (**Lemma 4.2** guarantees $u_{\min}=\arg\min_{u\in T\cup S_k} w_u(T\cup S_k)$).
    - Case 2 ($\Delta_{\min}\ge\Delta_k$, neighbor in $T$): insert $u_k$ into $T$ with recovered peeling weight $w_{u_k}(T\cup S_k) = \Delta_k + \sum_{(u_T\in T)\wedge((u_T,u_k)\in E)} c_{Tk} + \sum_{(u_T\in T)\wedge((u_k,u_T)\in E)} c_{kT}$; $k\mathrel{+}=1$.
    - Case 3 ($\Delta_{\min}\ge\Delta_k$, no neighbor in $T$): append $u_k$ directly to $O'$; $k\mathrel{+}=1$.
  - Stated complexity: $O(|E_{\mathcal{T}}| + |E_{\mathcal{T}}|\log|V_{\mathcal{T}}|)$, bounded by $O(|E|\log|V|)$ (A1, Sec. 4.1, p. 464).
- **Batch insertion (**Algorithm 2**, Sec. 4.2):** Sorts $\Delta V$ by ascending index in $O$ and colors them **black** (pending/affected neighbors **gray**, unaffected **white**). Processes black vertices sequentially with the same pending queue $T$, recovering gray/black weights as $w_{u_j}(S_i) = \Delta_j + \sum_{(i\le k<j)\wedge((u_j,u_k)\in E)} c_{jk} + \sum_{(i\le k<j)\wedge((u_k,u_j)\in E)} c_{kj}$, and directly copying white gaps between black vertices into $O'$. Stated complexity: $O(|E_{\mathcal{T}}| + |E_{\mathcal{T}}|\log|V_{\mathcal{T}}|)$, bounded by $O(|E|\log|V|)$, avoiding the $O(|\Delta E|(|E_{\mathcal{T}}|\log|V_{\mathcal{T}}|))$ cost of one-by-one insertion (A1, Sec. 4.2 & Alg. 2, p. 465).
- **Edge grouping (**Algorithm 3**, Sec. 4.3):**
  - **Definition 4.1**: Edge $e=(u_i,u_j)$ with weight $c_{ij}$ is **urgent** if $w_{u_i}(S_0)+c_{ij} \ge g(S^P)$ or $w_{u_j}(S_0)+c_{ij} \ge g(S^P)$; otherwise **benign** (A1, Sec. 4.3, p. 466).
  - **Lemma 4.3**: After inserting a benign edge $(u_i,u_j)$, $u_i\notin S^*$ and $u_j\notin S^*$. **Lemma 4.4**: Either $u_i\notin S^{P'}$ and $u_j\notin S^{P'}$, or $g(S^{P'}) < g(S^P)$ (A1, Sec. 4.3, p. 466).
  - **Algorithm 3**: Buffers incoming edges in $\Delta G$; only triggers **Algorithm 2** and clears $\Delta G$ when an **urgent** edge arrives (A1, Alg. 3, p. 466). Note A2 Sec. 3(2) states the urgent/benign check takes $O(1)$ (A2, p. 4255).

### A.4 Datasets, Hardware, Baselines & Headline Numbers (A1)

- **Hardware & build:** Intel Xeon X5650 CPU, 16 GB RAM, memory-resident C++ compiled with `GCC-9.3.0 -O3` (A1, Sec. 5, p. 466).
- **Split protocol:** 90% of $E$ (with all $V$) as initial graph; remaining 10% as test increments (timestamp-ordered for Grab1–4; randomly sampled for Amazon, Wiki-vote, Epinion) (A1, Sec. 5, p. 466).
- **Baselines:** Static peeling from scratch per edge insertion: `DG`, `DW`, `FD`. Incremental: `IncDG`/`IncDW`/`IncFD`, batch `Inc*-x` ($x=|\Delta E|$), edge grouping `IncDGG`/`IncDWG`/`IncFDG` (A1, Sec. 5, p. 466).

| Dataset | $\|V\|$ | $\|E\|$ | Avg. degree | Increments | Type | Static DG / DW / FD (s) |
|---|---:|---:|---:|---:|---|---|
| Grab1 | 3.991M | 10M | 5.011 | 1M | Transaction | 12 / 14 / 12 |
| Grab2 | 4.805M | 15M | 6.243 | 1.5M | Transaction | 17 / 20 / 16 |
| Grab3 | 5.433M | 20M | 7.366 | 2M | Transaction | 23 / 27 / 22 |
| Grab4 | 6.023M | 25M | 8.302 | 2.5M | Transaction | 27 / 28 / 28 |
| Amazon | 28K | 28K | 2 | 2.8K | Review | 0.49 / 0.53 / 0.43 |
| Wiki-vote | 16K | 103K | 12.88 | 10.3K | Vote | 0.022 / 0.021 / 0.017 |
| Epinion | 264K | 841K | 6.37 | 84.1K | Who-trust-whom | 0.25 / 0.26 / 0.23 |

*(Sources: A1, Table 3, p. 466; Table 4 cols. 2–4, p. 467.)*

**Table 4 — Avg. incremental time per edge on Grab4 ($\mu$s; `-` means $<1\mu$s) (A1, p. 467):**

| Alg | $\|\Delta E\|=1$ | $\|\Delta E\|=10$ | $\|\Delta E\|=100$ | $\|\Delta E\|=1\text{K}$ | $\|\Delta E\|=100\text{K}$ |
|---|---:|---:|---:|---:|---:|
| IncDG | 6,562 | 4,108 | 878 | 206 | 10 |
| IncDW | 17,469 | 11,661 | 1,970 | 267 | 9 |
| IncFD | 14 | 12 | 13 | 12 | 3 |

*(Across Grab1–Grab4 at $|\Delta E|=1$: IncDG 6,517–6,716 $\mu$s, IncDW 17,469–18,862 $\mu$s, IncFD 6–14 $\mu$s; Table 4, p. 467.)*

**Table 5 — Edge grouping on Grab1–Grab4: avg. time $\mathcal{E}$ ($\mu$s) and normalized latency $\mathcal{L}$ (Eq. 4, relative to static) (A1, p. 467):**

| Dataset | IncDG-1K $\mathcal{E}$ / $\mathcal{L}$ | IncDW-1K $\mathcal{E}$ / $\mathcal{L}$ | IncFD-1K $\mathcal{E}$ / $\mathcal{L}$ | IncDGG $\mathcal{E}$ / $\mathcal{L}$ | IncDWG $\mathcal{E}$ / $\mathcal{L}$ | IncFDG $\mathcal{E}$ / $\mathcal{L}$ |
|---|---|---|---|---|---|---|
| Grab1 | 108 / 2.93 | 281 / 2.51 | 6 / 2.93 | 24 / 0.024 | 29 / 0.029 | 5 / 0.0042 |
| Grab2 | 138 / 1.37 | 249 / 1.21 | 8 / 1.43 | 28 / 0.028 | 32 / 0.032 | 7 / 0.0050 |
| Grab3 | 186 / 0.98 | 211 / 0.87 | 10 / 1.03 | 28 / 0.028 | 29 / 0.019 | 8 / 0.0066 |
| Grab4 | 206 / 0.76 | 211 / 0.74 | 10 / 0.76 | 29 / 0.029 | 33 / 0.024 | 10 / 0.0073 |

*(Note: Grab4 IncFD-1K is 12 $\mu$s in Table 4 and 10 $\mu$s in Table 5; Grab3/4 IncDW-1K is 211 $\mu$s in Table 5 vs 211/267 $\mu$s in Table 4.)*

**Headline numbers (verbatim from A1):**
- Single-edge speed-up vs static: `IncDG` up to $4.17\times 10^3\times$, `IncDW` up to $1.63\times 10^3\times$, `IncFD` up to $1.96\times 10^6\times$ (A1, Sec. 5.1, Fig. 10, p. 466–467).
- Average fraction of edges processed vs full static run: $3.5\times 10^{-4}$ (IncDG), $7.2\times 10^{-4}$ (IncDW), $2.5\times 10^{-7}$ (IncFD) (A1, Sec. 5.1, p. 467).
- Batching speed-up (`Inc*-100K` vs `Inc*-1`): up to `1211`$\times$ (DG), `3448`$\times$ (DW), `4.47`$\times$ (FD) (A1, Sec. 5.1, p. 467).
- Edge-grouping speed-up vs `Inc*-1K`: up to `7.1`$\times$ (IncDGG), `9.7`$\times$ (IncDWG), `1.25`$\times$ (IncFDG) (A1, Sec. 5.1, p. 467).
- Prevention ratio $\mathcal{R}$ (Fig. 9a, Sec. 5.2, p. 467–468): Abstract/Sec. 1/Conclusion say "up to 88.34%"; Sec. 5.2 reports `IncDGG` **88.34%**, `IncDWG` **86.53%**, `IncFDG` **92.47%**; excluding queueing time, `IncDG-1` **28.6%**, `IncDW-1` **41.18%**, `IncFD-1` **92.47%**.
- Latency note: 99.99% of batch latency (`IncDG`/`IncDW`/`IncFD` at $|\Delta E|=1\text{K}$) is queueing time (A1, Sec. 5.2, p. 467).
- Source code availability: `https://github.com/samjjx/Spade` README states code and data are released **only on request with signed NDA** (only README, LICENSE, `NDA_spade.pdf`, and `Spade-complete-version.pdf` are in the repo).

### A.5 What the 2024 Demo Adds (A2)

- **Architecture & GUI:** CoreUI frontend + AntV G6 graph visualization with 5-step interactive workflow (Plug-in, Play, Statistics, Inspection, Performance Comparison) and a C/C++ **code generation toolchain** that injects user `VSusp`/`ESusp` into the peeling engine (A2, Sec. 2.2 & Sec. 3, p. 4254–4256; Fig. 2–3, p. 4255).
- **Storage system:** Uses **RisingWave** (distributed streaming database) to store historical and incoming transactions and supply $\Delta G$ to Spade (A2, Sec. 2.2, p. 4254; Fig. 2, p. 4255).
- **What is vs is not distributed:** RisingWave (storage/stream ingestion) is distributed; **Spade's C++ incremental peeling engine is NOT distributed** — the prototype runs in-process on a single MacBook Air (Apple M2, 16 GB RAM) (A2, Sec. 2.2 & Sec. 3 Experimental Setup, p. 4254).
- **Added datasets (Table 1, p. 4255):** Prose says "eleven datasets" while Table 1 lists **12 rows**: adds `GFG` (3.38M/29M), `Slashdot0811` (77K/905K), `Slashdot0902` (82K/948K), `Youtube` (1.13M/2.99M), `DBLP` (317K/1.05M), and `NFT` (18K/34K, crawled wash-trading dataset) alongside Grab1–4, Amazon, Epinion (drops Wiki-vote).
- **Note on typo:** A2 p. 4256 repeats the A1 numbers but writes "IncDG (respectively, IncDG and IncFD) can prevent 88.34% (respectively, 86.53% and 92.47%)" (second "IncDG" means IncDW).

### A.6 Bahmani et al. 2012 — Streaming / MapReduce Peeling (A8)

| Variant | Per-round removal rule | Guarantee | Number of passes | Source |
|---|---|---|---|---|
| **Undirected** (Alg. 1) | $A(S) \leftarrow \{i\in S \mid \deg_S(i) \le 2(1+\epsilon)\rho(S)\}$; $S \leftarrow S\setminus A(S)$ ($\rho(S)=|E(S)|/|S|$; weighted: $\sum w_e / |S|$) | **Lemma 3**: $(2+2\epsilon)$-approximation ($\rho(\tilde S) \ge \rho^*(G)/(2+2\epsilon)$) | **Lemma 4**: $O(\log_{1+\epsilon} n)$ passes ($O(\frac{1}{\epsilon}\log n)$ for small $\epsilon$); each pass shrinks $|S|$ by factor $< \frac{1}{1+\epsilon}$ | A8, Def. 1, Alg. 1, Lem. 3–4, p. 456–457 |
| **Size $\ge k$** (Alg. 2) | $\tilde A(S) \leftarrow \{i\in S \mid \deg_S(i) \le 2(1+\epsilon)\rho(S)\}$; remove subset $A(S)\subseteq \tilde A(S)$ of size $\frac{\epsilon}{1+\epsilon}|S|$ | **Theorem 9**: $(3+3\epsilon)$-approx for $\rho^*_{\ge k}(G)$ (**Lemma 10**: $(2+2\epsilon)$ if $|S^*|>k$) | **Lemma 11**: $O(\log_{1+\epsilon} \frac{n}{k})$ passes | A8, Alg. 2, Thm. 9, Lem. 10–11, p. 458 |
| **Directed** (Alg. 3, given ratio $c$) | If $|S|/|T|\ge c$: remove $A(S)=\{i\in S \mid |E(i,T)| \le (1+\epsilon)|E(S,T)|/|S|\}$; else remove $B(T)=\{j\in T \mid |E(S,j)| \le (1+\epsilon)|E(S,T)|/|T|\}$ | **Lemma 12**: $(2+2\epsilon)$-approx ($\rho(S,T)=|E(S,T)|/\sqrt{|S||T|}$) | **Lemma 13**: $O(\log_{1+\epsilon} n)$ passes | A8, Def. 2, Alg. 3, Lem. 12–13, p. 456, 459 |

- **MapReduce realization (A8, Sec. 5.2, p. 460):** Computing density is a count of $|V|,|E|$; computing degrees takes 1 pass (emit $\langle u,v\rangle, \langle v,u\rangle$); removing marked vertices and incident edges takes **2 MapReduce passes** (filter on first endpoint, then second endpoint).

---

## Part B — Software & Dataset Facts (checked 2026-12-30)

### B.1 Apache Spark Releases & Runtime Support

| Track | Current release(s) | Java | Scala | Python | Source |
|---|---|---|---|---|---|
| **3.5.x** | `3.5.10` (PyPI upload `2026-11-22`) | Java **8 / 11 / 17** (8 `< 8u371` deprecated) | 2.12 / 2.13 | **3.8+** (PyPI classifiers: 3.8–3.11) | `https://spark.apache.org/downloads.html`; `https://spark.apache.org/docs/3.5.10/`; `https://pypi.org/pypi/pyspark/3.5.10/json` |
| **4.0.x** | `4.0.0` (baseline) | Java **17 / 21** | 2.13 only | **3.9+** | `https://spark.apache.org/docs/4.0.0/` |
| **4.x latest** | `4.3.0` (PyPI upload `2026-10-30`); also `4.2.1`, `4.1.4` | Java **17 / 21 / 25** (25 `< 25.0.3` deprecated) | 2.13 only | **3.11+** (`requires_python: >=3.11`) | `https://spark.apache.org/downloads.html`; `https://spark.apache.org/docs/4.3.0/`; `https://pypi.org/pypi/pyspark/4.3.0/json` |

### B.2 GraphFrames Coordinates & Python Package

- **Current release:** **`0.12.3`** (published `2026-10-05` on Maven Central, GitHub, and PyPI) (`https://api.github.com/repos/graphframes/graphframes/releases?per_page=5`; `https://pypi.org/pypi/graphframes-py/0.12.3/json`).
- **Maven Central (`io.graphframes`, recommended):**
  - Spark 3.x / Scala 2.12: `io.graphframes:graphframes-spark3_2.12:0.12.3` (`https://repo1.maven.org/maven2/io/graphframes/graphframes-spark3_2.12/maven-metadata.xml`)
  - Spark 3.x / Scala 2.13: `io.graphframes:graphframes-spark3_2.13:0.12.3` (`https://graphframes.io/02-quick-start/01-installation.html`)
  - Spark 4.x / Scala 2.13: `io.graphframes:graphframes-spark4_2.13:0.12.3` (`https://repo1.maven.org/maven2/io/graphframes/graphframes-spark4_2.13/maven-metadata.xml`)
  - *(Also published under `io.graphframes`: `graphframes-connect-spark{3,4}_{2.12,2.13}` and runtime dep `graphframes-graphx-spark{3,4}_{2.12,2.13}`, resolved automatically from Maven Central.)*
- **Legacy `repos.spark-packages.org`:** `graphframes:graphframes:0.8.4-spark3.5-s_2.12` (HTTP 200) and `0.8.4-spark3.5-s_2.13` (HTTP 200); `0.8.5` and `0.9.0` return HTTP 404 (`https://repos.spark-packages.org/graphframes/graphframes/0.8.4-spark3.5-s_2.12/graphframes-0.8.4-spark3.5-s_2.12.pom`).
- **PyPI package:** **`graphframes-py==0.12.3`** (`requires_python: >=3.10`). **Does NOT bundle the JVM jar** — README explicitly states: *"Python distribution does not include JVM-core. You need to add it to your cluster or Spark-Connect server!"* (`https://pypi.org/pypi/graphframes-py/json`). Old `graphframes` PyPI package is stuck at `0.6` (`https://pypi.org/pypi/graphframes/json`).
- **Minimal PySpark session snippet** (Spark 3.5 / Scala 2.12; swap coordinate to `graphframes-spark4_2.13:0.12.3` for Spark 4.x; source: `https://graphframes.io/02-quick-start/01-installation.html`):
  ```python
  from pyspark.sql import SparkSession
  from graphframes import GraphFrame
  spark = (
      SparkSession.builder.appName("bd32")
      .config("spark.jars.packages", "io.graphframes:graphframes-spark3_2.12:0.12.3")
      .getOrCreate()
  )
  ```

### B.3 PySpark 3.5 Structured Streaming Primitives

Source for all three rows: `https://spark.apache.org/docs/3.5.10/structured-streaming-programming-guide.html`.

| Feature | What it does | Key caveat for micro-batch graph jobs |
|---|---|---|
| `maxFilesPerTrigger` | Caps the maximum number of new files read per micro-batch trigger (default: no max). | Cannot be ignored/mixed carelessly with `maxFileAge` (if `latestFirst=true` and `maxFilesPerTrigger` is set, `maxFileAge` is ignored); default `maxFileAge` is 1 week (relative to latest file's timestamp). |
| `foreachBatch(fn)` | Calls `fn(batch_df, epoch_id)` on each micro-batch DataFrame, allowing arbitrary batch DataFrame APIs and multiple/custom sinks. | **At-least-once by default** (use `batch_id`/`epoch_id` to deduplicate for idempotency); call `.persist()`/`.unpersist()` if reading `batch_df` more than once; **unsupported in continuous processing mode**. |
| `trigger(availableNow=True)` | Processes **all currently available** data in multiple micro-batches (respecting `maxFilesPerTrigger`), then terminates automatically. | Still requires `checkpointLocation`; replaces deprecated `trigger(once=True)`; processes all uncommitted batches first and runs a no-data batch if the last batch advances a watermark. |

### B.4 MongoDB Spark Connector & `pymongo`

- **Maven Central coordinates for Spark 3.5:**
  - `org.mongodb.spark:mongo-spark-connector_2.12:10.7.0` (lastUpdated `2026-06-09`; built against `sparkVersion = "3.5.8"`, `mongodb-driver-sync [5.1.1,5.1.99)`)
  - `org.mongodb.spark:mongo-spark-connector_2.13:10.7.0` (same release line; docs `index.txt` states Spark **3.1–3.5**).
  - Sources: `https://repo1.maven.org/maven2/org/mongodb/spark/mongo-spark-connector_2.12/maven-metadata.xml`; `https://raw.githubusercontent.com/mongodb/mongo-spark/r10.7.0/build.gradle.kts`; `https://raw.githubusercontent.com/mongodb/docs-spark-connector/master/source/index.txt`.
- **Spark 4.x note:** `org.mongodb.spark:mongo-spark-connector_2.13:11.2.0` (lastUpdated `2026-12-08`) is built against `sparkVersion = "4.0.1"`, **Scala 2.13 only** (`https://raw.githubusercontent.com/mongodb/mongo-spark/r11.2.0/build.gradle.kts`; `https://repo1.maven.org/maven2/org/mongodb/spark/mongo-spark-connector_2.13/maven-metadata.xml`).
- **Writing from `foreachBatch` with `pymongo`:** Community/practitioner pattern uses `batch_df.rdd.foreachPartition(...)` creating a `MongoClient` *inside* the partition (never serialized from driver) and calling `insert_many` in chunks, guarding empty batches (`batch_df.rdd.isEmpty()`). Official MongoDB docs (`https://www.mongodb.com/docs/spark-connector/current/`) recommend the Spark Connector itself rather than explicitly endorsing `pymongo` — official endorsement is `not verified`.

### B.5 Kaggle Notebooks Environment

| Item | Value | Source / Verification |
|---|---|---|
| Base Docker image | `us-docker.pkg.dev/colab-images/public/runtime:release-colab-external-images_20261027-060057_RC00` (CPU: `cpu-runtime:...`) | `https://raw.githubusercontent.com/Kaggle/docker-python/main/Dockerfile.tmpl` |
| Python in image | **Python 3.13** (`/usr/local/lib/python3.13/dist-packages`) | `https://raw.githubusercontent.com/Kaggle/docker-python/main/Dockerfile.tmpl` |
| Java preinstalled | **Yes — OpenJDK 21** (`openjdk-21-jre-headless`, `openjdk-21-jdk-headless`, upgraded to `>= 21.0.13.1+2-1~24.04.1`) | `https://raw.githubusercontent.com/Kaggle/docker-python/main/Dockerfile.tmpl` |
| `pyspark` preinstalled | **No** (`pymongo` and `igraph` are in `kaggle_requirements.txt`, `pyspark` is not); pip-installing requires **Internet enabled** (or offline wheels attached as a Dataset) | `https://raw.githubusercontent.com/Kaggle/docker-python/main/kaggle_requirements.txt` |
| Session limits / RAM / disk / GPU | Reported via search summaries (docs page is JS-rendered): CPU 4 cores / 30 GB RAM; `GPU T4 x2` (2×16 GB VRAM, 4 CPU, 29 GB RAM; P100 retired); 20 GB persistent `/kaggle/working`; 12 h max runtime (20 min idle timeout); ~30 h/week GPU quota (phone-verified) | `not verified` directly from `https://www.kaggle.com/docs/notebooks` (HTTP 200, JS-rendered) |

### B.6 Elliptic Dataset (Weber et al., 2019)

Source: Weber et al., *"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics"*, KDD '19 Workshop on Anomaly Detection in Finance (`https://arxiv.org/pdf/1908.02591`).

- **Graph size (Sec. 2.1.1, p. 2):** 203,769 transaction nodes, 234,355 directed payment-flow edges; 4,545 illicit (`class 1`, ~2%), 42,019 licit (`class 2`, ~21%), remainder unlabeled; 166 features (94 local `LF`, 72 1-hop aggregated; `AF` = all 166).
- **Temporal structure (Sec. 2.1.3, p. 3):** 49 distinct time steps (~2 weeks apart); **no edges connect different time steps**.
- **Temporal split (Sec. 4, p. 4):** **70:30 temporal split** — time steps **1–34 train**, time steps **35–49 test** (dark market shutdown occurs at step 43, hurting all models thereafter).
- **Reported Illicit F1 (Tables 1 & 2, p. 5):**

| Model | Input | Precision | Recall | **Illicit F1** | Micro-Avg F1 | Ref. |
|---|---|---:|---:|---:|---:|---|
| Logistic Regr | `AF` / `AF+NE` | 0.404 / 0.537 | 0.593 / 0.528 | 0.481 / 0.533 | 0.931 / 0.945 | Table 1 |
| RandomForest | `LF` / `LF+NE` | 0.803 / 0.878 | 0.611 / 0.668 | 0.694 / 0.759 | 0.966 / 0.973 | Table 1 |
| **RandomForest** | **`AF`** | 0.956 | 0.670 | **0.788** | 0.977 | Table 1 |
| **RandomForest** | **`AF+NE`** | 0.971 | 0.675 | **0.796** | 0.978 | Table 1 |
| MLP | `AF` / `AF+NE` | 0.694 / 0.780 | 0.617 / 0.617 | 0.653 / 0.689 | 0.962 / 0.967 | Table 1 |
| GCN | Graph + `AF` | 0.812 | 0.512 | 0.628 | 0.961 | Table 1 |
| Skip-GCN | Graph + `AF` | 0.812 | 0.623 | **0.705** | 0.966 | Table 1 |
| EvolveGCN | Temporal | 0.850 | 0.624 | **0.720** | 0.968 | Table 2 |

*(Note: Table 2's left column is labeled "GCN" but repeats Skip-GCN's values 0.812 / 0.623 / 0.705 / 0.966 verbatim.)*

---

## Things That Could Not Be Verified

1. **How Spade's actual C++ implementation handles FD's degree-dependent edge weight drift** when new edges increase vertex degree (`github.com/samjjx/Spade` releases code only via signed NDA).
2. **DG and DW's exact `vsusp` formulas** (Appendix F of A1-full states only `esusp` for DG and DW; `vsusp = 0` is implied by the definitions).
3. **Table 4 vs Table 5 minor discrepancies in A1** (Grab4 IncFD-1K: `12` $\mu$s in Table 4 vs `10` $\mu$s in Table 5) and A1 Abstract/Conclusion claiming "88.34%" while Sec. 5.2 also reports `IncFDG` at 92.47%.
4. **Exact Kaggle hardware/GPU/quota numbers directly from `kaggle.com/docs/notebooks`** (the page returns HTTP 200 but is client-side JS-rendered; RAM/disk/GPU/quota values above come from secondary search summaries; only the Docker base image, Python 3.13, OpenJDK 21, and absence of `pyspark` were directly verified via `github.com/Kaggle/docker-python`).
5. **Exact official MongoDB endorsement of writing via `pymongo` inside `foreachBatch`** (official docs document the Spark Connector, not `pymongo` inside `foreachBatch`), and the exact URL of `v10.7` MongoDB docs (HTTP 404; `v10.5` and `v11.2` return HTTP 200).
6. **Spark 3.5.10 runtime compatibility on Kaggle's Python 3.13 + OpenJDK 21 image** (Spark 3.5.10 officially lists Java 8/11/17 and PyPI classifiers Python 3.8–3.11; Spark 4.x officially supports Java 17/21 and Python 3.11+).
7. **Exact release dates on `spark.apache.org/news/spark-*-released.html`** (only PyPI wheel upload dates were directly read from JSON API).
