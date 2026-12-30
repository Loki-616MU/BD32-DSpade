"""Result paragraphs of the report.

The sentences are written by hand for the run in ``experiments/results/kaggle``; every number in
them is looked up in the tables of ``summary.json`` (``experiments/summarize.py``), so the text
cannot drift from the tables. A new run needs the sentences to be read again.
"""
from __future__ import annotations

UPI, PAYSIM, ELLIPTIC = "UPI-like (synthetic)", "PaySim", "Elliptic"


def num(x) -> float:
    """'1,375.7' -> 1375.7, '48 %' -> 48.0, '0.875 ± 0.010' -> 0.875, '-' -> nan."""
    s = str(x).split("±")[0].replace(",", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return float("nan")


class Tables:
    def __init__(self, S):
        self.S = S

    def rows(self, name, **where):
        t = self.S["tables"].get(name)
        if not t:
            return []
        out = [dict(zip(t["header"], r)) for r in t["rows"]]
        return [r for r in out if all(str(r.get(k)) == str(v) for k, v in where.items())]

    def cell(self, name, col, **where):
        r = self.rows(name, **where)
        return r[0][col] if r else "n/a"

    def val(self, name, col, **where):
        return num(self.cell(name, col, **where))

    def col(self, name, col, **where):
        return [num(r[col]) for r in self.rows(name, **where)]


def rng(values, fmt="{:,.0f}") -> str:
    v = [x for x in values if x == x]
    if not v:
        return "n/a"
    lo, hi = fmt.format(min(v)), fmt.format(max(v))
    return lo if lo == hi else f"{lo} to {hi}"


def setup_table(S):
    env, tenv = S.get("env") or {}, S.get("train_env") or {}
    mongo = S.get("mongo") or {}
    gpu = tenv.get("gpu")
    train_hw = f"Kaggle GPU session, {gpu}" if gpu else f"Kaggle CPU session ({tenv.get('cpus', '?')} cores); no GPU session became free"
    gnn = f"hidden size {tenv.get('gnn_hidden', 256)}, {tenv.get('gnn_epochs', 300)} epochs, {tenv.get('gnn_seeds', 5)} seeds"
    rows = [
        ["Study platform", (f"{len({p['folder'][0] for p in S['parts']})} Kaggle CPU sessions run side by side, each" if S.get("parts") else "Kaggle CPU session:")
                           + f" {env.get('cpus', '?')} cores, {env.get('platform', '')}"],
        ["Software", f"Python {env.get('python', '?')}, Spark (PySpark) {env.get('pyspark', '?')} in local mode, GraphFrames 0.12.3, "
                     f"NumPy {env.get('numpy', '?')}, Numba {env.get('numba', '?')}, MongoDB {mongo.get('server', '7.0')}"],
        ["Training platform", f"{train_hw}; PyTorch {tenv.get('torch', '?')}, XGBoost {tenv.get('xgboost', '?')}"],
        ["Weighting schemes", "DG, DW and FD for the reproduction and for detection; FD for the error, latency and scalability runs"],
        ["Reproduction", "Batch sizes 1, 10, 100, 1,000, 10,000 and 100,000 edges; up to 200 batches after loading half of the stream"],
        ["Error against exact peeling", "40 micro-batches per dataset; exact peeling of the whole graph after every batch; partitions k = 1, 2, 4, 8, 16; "
                                        "budget B = 16 to 4,096; affinity and hash placement; with and without the boundary round"],
        ["Latency", "k = 4, B = 512; batches of 100, 1,000, 10,000 and 100,000 edges after loading half of the stream; 30 batches each"],
        ["Scalability", "UPI-like graphs of 1, 2, 5 and 10 million transactions; k = 1, 2, 4, 8; Spark with 1, 2 and 4 cores; "
                        "GraphFrames baseline (Bahmani et al., ε = 0.5 and 0.1)"],
        ["Detection", "Up to 25 communities of at most 200 accounts per method; k = 4, B = 512, 2,048 and 8,192; best number of communities per row"],
        ["Streaming job", "50 Parquet files per dataset, one file per trigger, checkpointed; k = 4, B = 4,096; alerts into MongoDB"],
        ["Supervised models", f"XGBoost (up to 800 trees, depth 6, early stopping, 5 seeds; 3 on PaySim) and MLP / two-layer GraphSAGE ({gnn}); "
                              "decision threshold chosen on the validation split"],
        ["Tests", "61 tests (pytest) passed on a Kaggle session of the same kind before the study"],
    ]
    return {"title": "Environment and parameters", "header": ["Item", "Value"], "rows": rows, "note": ""}


CAPTIONS = {
    "fig_reproduce": "Speed-up of incremental peeling over one static re-peeling, by batch size (log scales). Above the grey line the incremental update is faster.",
    "fig_accuracy_budget": "Error against exact peeling as the budget B grows (k = 4). Solid lines: mean over the micro-batches; dotted lines: worst batch. Blue: affinity placement; orange: hash placement.",
    "fig_accuracy_k": "Error against exact peeling by number of partitions, with the boundary round and with the partitions' local sets only (B = 512).",
    "fig_certificate": "The certificate by budget (k = 4): measured ratio to exact peeling, the certified ratio reported online, and the share of batches certified as covered.",
    "fig_communication": "Records per micro-batch over the stream (k = 4, B = 512, log scale): the exchange between partitions and coordinator stays far below the number of edges stored.",
    "fig_latency": "Update latency per micro-batch (log scale), k = 4, B = 512.",
    "fig_scalability": "Left: time per batch of 10,000 edges against graph size. Middle: local update work by number of partitions on the largest graph. Right: Spark backend by number of cores.",
    "fig_detection": "Detection F1 of the reported communities: exact peeling against DSpade with three budgets, by weighting scheme.",
    "fig_training": "F1 of the supervised detectors without and with peeling features (mean over seeds, bars: standard deviation).",
}


NAME = {UPI: "the UPI-like graph", PAYSIM: "PaySim", ELLIPTIC: "Elliptic"}


def join(items) -> str:
    items = [NAME.get(i, i) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def f3(x) -> str:
    return "n/a" if x != x else f"{x:.3f}"


def ms(x) -> str:
    if x != x:
        return "n/a"
    return f"{x:,.0f} ms" if x >= 100 else (f"{x:.1f} ms" if x >= 10 else f"{x:.2f} ms")


def sd(x) -> float:
    parts = str(x).split("±")
    return num(parts[1]) if len(parts) > 1 else 0.0


def change(a, b) -> str:
    """Words for the step from F1 a (without) to F1 b (with peeling features); a, b are table cells 'mean ± sd'."""
    va, vb, spread = num(a), num(b), sd(a) + sd(b)
    if va != va or vb != vb:
        return "could not be measured"
    d = vb - va
    if abs(d) <= max(spread, 0.005):
        return f"change F1 only within the spread of the seeds ({a} against {b})"
    return f"{'raise' if d > 0 else 'lower'} F1 from {va:.3f} to {vb:.3f}"


def RESULTS(S):
    T = Tables(S)
    out = dict(CAPTIONS)
    out["tables"] = {"setup": setup_table(S)}
    DS = [d for d in (UPI, PAYSIM, ELLIPTIC) if T.rows("accuracy_budget", Dataset=d)]
    n_ref = T.cell("checks", "Count", Check="Rows with an exact-peeling reference")
    viol = sum(num(r["Count"]) for r in T.rows("checks") if r["Expected"])

    # ---------------------------------------------------------------- 5.1 reproduction
    diff = max(T.col("reproduce", "Density difference to static") or [float("nan")])
    same = "the densities are identical in every run" if diff == 0 else \
        f"the largest relative difference in density over all runs is {diff:.0e}, which comes from ties that two valid orders break differently"
    s1, s100, s10k = (T.col("reproduce", c) for c in ("Speed-up, batch 1", "Speed-up, batch 100", "Speed-up, batch 10,000"))
    slow = sorted({r["Dataset"] for r in T.rows("reproduce") if num(r["Speed-up, batch 10,000"]) < 1})
    us = {d: T.col("reproduce", "Inc., batch 1 (us/edge)", Dataset=d) for d in DS}
    F = lambda d, key: ((S.get("facts") or {}).get(d) or {}).get(key, float("nan"))
    p_cross = (f"On {join(slow)} a batch of 10,000 edges is already cheaper to handle by peeling again: such a batch moves a "
               f"large part of the order." if slow else "Even batches of 10,000 edges are cheaper to apply incrementally than to peel again.")
    out["res_reproduce"] = [
        f"Objective 1 asks for a reproduction of Spade on samples. Table 5 compares, for every dataset and weighting scheme, one static "
        f"peeling of the whole graph with the incremental repair of the peeling order. Both always describe the same densest subgraph: {same}.",
        f"For single-edge updates the incremental peeling is {rng(s1)} times faster than peeling again. The advantage shrinks as the "
        f"batch grows, as reported in the Spade paper: {rng(s100)} times at 100 edges per batch and {rng(s10k, '{:,.1f}')} times at 10,000. "
        f"{p_cross}",
        f"One insertion costs {rng(us.get(UPI, []) + us.get(ELLIPTIC, []), '{:,.0f}')} µs on the UPI-like and Elliptic graphs, but "
        f"{rng([x / 1000 for x in us.get(PAYSIM, [])], '{:,.0f}')} ms on the full PaySim graph. PaySim has fewer transactions than "
        f"accounts ({F(PAYSIM, 'edges_per_node'):.2f} per account), so millions of accounts have one or two transactions and equal or almost "
        f"equal peeling weights. An account that receives one more edge has to be moved past most of them: one insertion scans "
        f"{100 * F(PAYSIM, 'scan_share_min'):.0f} to {100 * F(PAYSIM, 'scan_share_max'):.0f} % of the peeling order, against "
        f"{100 * F(UPI, 'scan_share_min'):.0f} to {100 * F(UPI, 'scan_share_max'):.0f} % on the UPI-like graph. With batches of 1,000 edges the cost per edge on PaySim falls to "
        f"{rng(T.col('reproduce', 'Inc., batch 1,000 (us/edge)', Dataset=PAYSIM), '{:,.0f}')} µs; micro-batches are the sensible mode "
        f"of operation there.",
    ]

    # ---------------------------------------------------------------- 5.2 error against exact peeling
    budgets = sorted({int(num(r["Budget B"])) for r in T.rows("accuracy_budget")})
    def ok_from(d, col, thr):
        good = None
        for b in reversed(budgets):
            v = T.val("accuracy_budget", col, Dataset=d, **{"Budget B": f"{b:,}"})
            if v == v and v >= thr:
                good = b
            else:
                break
        return good
    b_ok = {d: ok_from(d, "Density ratio, worst batch", 0.99) for d in DS}
    b_all = max([b for b in b_ok.values() if b] or [0])
    b_mean = {d: ok_from(d, "Density ratio, mean", 0.99) for d in DS}
    bm_all = max([b for b in b_mean.values() if b] or [0])
    w512 = {d: T.val("accuracy_budget", "Density ratio, worst batch", Dataset=d, **{"Budget B": "512"}) for d in DS}
    never = [d for d in DS if not b_ok[d]]
    low = min(((T.val("accuracy_budget", "Density ratio, mean", Dataset=d, **{"Budget B": "16"}), d) for d in DS), default=(float("nan"), ""))
    rec = {b: T.cell("accuracy_budget", "Records exchanged per batch", Dataset=UPI, **{"Budget B": b}) for b in ("512", "4,096")}
    out["res_accuracy"] = [
        f"The scope rule of the brief is to evaluate the incremental scores against exact peeling. After every micro-batch the whole "
        f"graph was therefore peeled exactly on one machine and compared with DSpade's answer ({n_ref} comparisons in total). Table 6 "
        f"gives the ratio g(DSpade) / g(exact peeling) for four partitions and growing budgets B.",
        (f"Averaged over the batches, the answer is as dense as exact peeling (mean ratio of at least 0.99) from B = {bm_all:,} on "
         f"{'all three datasets' if all(b_mean.values()) else join([d for d in DS if b_mean[d]])} "
         f"({', '.join(f'{NAME[d]}: from B = {b_mean[d]:,}' for d in DS if b_mean[d])}). The worst single batch needs a larger budget: at "
         f"B = 512 its ratio is " + ", ".join(f"{f3(w512[d])} on {NAME[d]}" for d in DS) + f", and it comes within 1 % of exact peeling "
         + (f"from B = {b_all:,} on {'all three datasets' if not never else join([d for d in DS if b_ok[d]])}"
            + (f" ({', '.join(f'{NAME[d]}: from B = {b_ok[d]:,}' for d in DS if b_ok[d])})" if len(set(b_ok.values())) > 1 else "")
            if b_all else "at none of the budgets tested")
         + f". With B = {b_all:,} and four partitions the candidate set holds at most {4 * b_all:,} vertices."),
        f"With a very small budget the candidates no longer contain the dense region and the ratio falls (B = 16: mean {f3(low[0])} "
        f"on {NAME.get(low[1], low[1])}). Ratios slightly above 1 are not an error: greedy peeling is itself an approximation, and the "
        f"coordinator, which peels the small candidate graph on its own, sometimes finds a denser set than exact peeling of the whole "
        f"graph.",
        f"The price of a larger budget is communication, which grows with B and not with the graph: on the UPI-like graph "
        f"{rec['512']} records are exchanged per batch at B = 512 and {rec['4,096']} at B = 4,096.",
    ]
    cut = {d: T.col("accuracy_k", "Cut edges", Dataset=d) for d in DS}
    with_b = [num(r["worst batch"]) for r in T.rows("accuracy_k") if r["k"] != "1"]
    # the table has two 'worst batch' columns; dict(zip) keeps the last one (local sets only), so read the rows by position
    tk = S["tables"]["accuracy_k"]
    hk = tk["header"]
    i_mean, i_worst, i_lmean, i_lworst = 3, 4, 5, 6
    rk = [r for r in tk["rows"] if r[1] != "1"]
    with_mean = [num(r[i_mean]) for r in rk]
    with_worst = [num(r[i_worst]) for r in rk]
    loc = {d: [num(r[i_lmean]) for r in rk if r[0] == d] for d in DS}
    cut_hi = {d: max(cut[d]) if cut[d] else float("nan") for d in DS}
    dense_cut = [d for d in DS if cut_hi[d] > 5]
    no_cut = [d for d in DS if cut_hi[d] <= 5]
    p_local = "; ".join(f"{NAME[d]}: {rng(loc[d], '{:.2f}')}" for d in dense_cut)
    p_nocut = (f" {join(no_cut)} is the exception: almost all of its accounts transact once or twice, the affinity placement "
               f"puts each next to its partner, {max(cut_hi[d] for d in no_cut):.1f} % of the edges are cut at most, and the local sets alone "
               f"are already as good as exact peeling." if no_cut else "")
    th = S["tables"]["accuracy_partitioner"]
    hp = {(r[0], r[1], r[2]): r for r in th["rows"]}
    def part(d, b, p, i):
        r = hp.get((d, b, p))
        return num(r[i]) if r else float("nan")
    bmax = max((r[1] for r in th["rows"]), key=num, default="2,048")
    hash_bad = [d for d in DS if part(d, bmax, "hash", 4) < 0.95]
    hash_ok = [d for d in DS if d not in hash_bad]
    p_hash = (f"With hash placement {join(hash_ok)} still reach{'es' if len(hash_ok) == 1 else ''} the quality of exact peeling at "
              f"B = {bmax} (mean ratio {rng([part(d, bmax, 'hash', 4) for d in hash_ok], '{:.3f}')}), because the boundary round repairs what "
              f"the cut destroys. " if hash_ok else "")
    if hash_bad:
        d = hash_bad[0]
        p_hash += (f"On {join(hash_bad)} it does not: hash placement cuts {part(d, bmax, 'hash', 3):.0f} % of the edges and the mean "
                   f"ratio is only {f3(part(d, bmax, 'hash', 4))} at B = {bmax}, against {f3(part(d, bmax, 'affinity', 4))} with affinity "
                   f"placement. {d} has no compact dense core: the densest set that exact peeling finds holds on average "
                   f"{100 * F(d, 'exact_size_share'):.0f} % of all accounts ({F(d, 'exact_size_mean'):,.0f}, against "
                   f"{F(UPI, 'exact_size_mean'):,.0f} on the UPI-like graph and {F(ELLIPTIC, 'exact_size_mean'):,.0f} on Elliptic). A set of this size "
                   f"cannot be among k × B candidates, so the answer has to come from a partition's own local set, and that is only as dense "
                   f"as the whole graph when the partition keeps its edges. This is the case in which partition-aware placement is necessary "
                   f"and not only helpful.")
    out["res_accuracy2"] = [
        f"Table 7 varies the number of partitions at B = 512. With the boundary round the mean ratio stays between "
        f"{f3(min(with_mean))} and {f3(max(with_mean))} for 2 to 16 partitions (worst single batch: {f3(min(with_worst))}), although up to "
        f"{max(cut_hi.values()):.0f} % of the edges are cut. Without the boundary round, when each partition only reports its best local "
        f"set, the ratio drops ({p_local}). This is the behaviour Theorem 3 predicts: without communication the loss is governed by "
        f"the cut weight.{p_nocut}",
        f"Table 8 compares the affinity placement with hash placement. {p_hash}",
    ]

    # ---------------------------------------------------------------- 5.3 the bound in practice
    cert = {d: T.val("accuracy_budget", "Certified ratio, mean", Dataset=d, **{"Budget B": "512"}) for d in DS}
    cov = {d: T.cell("accuracy_budget", "Batches covered", Dataset=d, **{"Budget B": "4,096"}) for d in DS}
    cov2 = {d: T.cell("accuracy_budget", "Batches covered", Dataset=d, **{"Budget B": "512"}) for d in DS}
    uncovered = [d for d in DS if num(cov[d]) < 50]
    p_unc = (f" On {join(uncovered)} the test {'never fires' if all(num(cov[d]) == 0 and num(cov2[d]) == 0 for d in uncovered) else 'rarely fires'} even though "
             f"the answer is as dense as exact peeling. A batch is covered only if every vertex whose peeling weight reaches the density of "
             f"the answer is a candidate. Without a compact dense core these are millions of accounts (Section 5.2), so the threshold θ "
             f"stays above the density of the answer (on average {F(uncovered[0], 'theta_mean'):.2f} against {F(uncovered[0], 'g_exact_mean'):.2f}). "
             f"There the certified ratio is the guarantee that remains." if uncovered else "")
    out["res_bound"] = [
        f"Objective 3 is the error bound. Besides the proofs, every inequality was checked on every measured batch (Table 9): "
        f"{'no violation occurred' if viol == 0 else f'{viol:.0f} violations occurred'} in {n_ref} comparisons with exact peeling. The same "
        f"inequalities are tested on random graphs against the true optimum in the test suite.",
        f"The certificate is what an operator sees online, without any exact computation. At k = 4 and B = 512 the certified ratio "
        f"g(DSpade) / Ū is on average " + ", ".join(f"{f3(cert[d])} on {NAME[d]}" for d in DS) + ". It is a lower bound on the ratio to the "
        f"*optimum*, not to exact peeling. Peeling itself guarantees only one half of the optimum, so certified values between 0.5 and "
        f"1 are what the certificate of a good answer looks like (Figure 5). The flag *covered*, which gives the full guarantee of "
        f"exact peeling, becomes more frequent with the budget: at B = 512 it holds in " + ", ".join(f"{cov2[d]} of the batches on {NAME[d]}" for d in DS)
        + " and at B = 4,096 in " + ", ".join(f"{cov[d]} on {NAME[d]}" for d in DS) + f".{p_unc}",
        f"Figure 6 shows the measured communication per batch next to the number of edges stored. The routed records are the batch "
        f"itself; the exchange between partitions and coordinator is limited by the candidates (Theorem 7) and falls further "
        f"and further behind the stored graph as the graph grows.",
    ]

    # ---------------------------------------------------------------- 5.4 latency
    L = {d: T.rows("latency", Dataset=d, **{"Batch (edges)": "1,000"}) for d in DS}
    def lat(d, col):
        return num(L[d][0][col]) if L[d] else float("nan")
    gain = T.col("latency", "Static / DSpade parallel")
    sp = T.col("latency", "DSpade on Spark (local)")
    lat_rows = T.rows("latency")
    par_wins = [r for r in lat_rows if num(r["DSpade, partitions in parallel"]) < num(r["Incremental, one machine"])]
    turn_wins = [r for r in lat_rows if num(r["DSpade, partitions in turn"]) < num(r["Incremental, one machine"])]
    def from_batch(rows, d):
        b = [num(r["Batch (edges)"]) for r in rows if r["Dataset"] == d]
        allb = [num(r["Batch (edges)"]) for r in lat_rows if r["Dataset"] == d]
        if not b:
            return None
        return "all batch sizes" if len(b) == len(allb) else f"batches of {min(b):,.0f} edges or more"
    wins = [f"{NAME[d]} ({from_batch(par_wins, d)})" for d in DS if from_batch(par_wins, d)]
    loses = [NAME[d] for d in DS if not from_batch(par_wins, d)]
    p_big = (f"Against Spade's incremental peeling on one machine, DSpade with one core per partition is faster in {len(par_wins)} of "
             f"the {len(lat_rows)} settings: " + join(wins) + ". The partitions share the repair work, and each works on a shorter "
             "order. " + (f"It is slower on {join(loses)}, a small graph on which the fixed cost of the two rounds, which depends on B "
                          f"and not on the batch, dominates. " if loses else "")
             + f"On a single core ('in turn') DSpade is faster than the single-machine version in {len(turn_wins)} of the "
             f"{len(lat_rows)} settings; what it buys there is that no process has to hold the whole graph.")
    out["res_latency"] = [
        "Table 10 gives the time for one micro-batch. For batches of 1,000 edges: " + "; ".join(
            f"{NAME[d]}: static re-peeling {ms(lat(d, 'Static re-peel'))}, incremental on one machine {ms(lat(d, 'Incremental, one machine'))}, "
            f"DSpade {ms(lat(d, 'DSpade, partitions in turn'))} in turn and {ms(lat(d, 'DSpade, partitions in parallel'))} in parallel"
            for d in DS) + ".",
        f"Against re-peeling, which is what a system without incremental maintenance has to do, DSpade with one core per partition is "
        f"{rng(gain, '{:,.1f}')} times faster over all datasets and batch sizes. {p_big}",
        f"On Spark in local mode a micro-batch takes {rng([x / 1000 for x in sp], '{:.2f}')} s. Most of this is fixed overhead of "
        f"launching tasks and Python workers twice per batch, on a single host where Spark cannot gain anything from distribution. "
        f"The Spark numbers therefore show that the job works end to end, not how fast a cluster would be.",
    ]

    # ---------------------------------------------------------------- 5.5 scalability
    sc = T.rows("scalability", k="4")
    sc1 = T.rows("scalability", k="1")
    e_lo, e_hi = (sc[0]["Edges"], sc[-1]["Edges"]) if sc else ("n/a", "n/a")
    def scv(r, col):
        return num(r[col])
    big_edges = sc[-1]["Edges"] if sc else None
    lw = {r["k"]: num(r["Local work, all partitions"]) for r in T.rows("scalability", Edges=big_edges)} if big_edges else {}
    slowest = {r["k"]: num(r["Slowest partition"]) for r in T.rows("scalability", Edges=big_edges)} if big_edges else {}
    kmax = max(lw, key=lambda k: int(k)) if lw else "8"
    bk = sorted({int(min(T.rows("scalability", Edges=e), key=lambda r: num(r["DSpade, in turn"]))["k"])
                 for e in {r["Edges"] for r in T.rows("scalability")}})
    best_k = " or ".join(str(k) for k in bk)
    out["res_scalability"] = [
        (f"Table 11 grows the UPI-like graph from {e_lo} to {e_hi} edges and applies batches of 10,000 edges. While the graph grows "
         f"{num(e_hi) / num(e_lo):.0f} times, static re-peeling goes from {ms(scv(sc[0], 'Static re-peel'))} to "
         f"{ms(scv(sc[-1], 'Static re-peel'))} ({scv(sc[-1], 'Static re-peel') / scv(sc[0], 'Static re-peel'):.1f} times), the incremental "
         f"peeling on one machine from {ms(scv(sc[0], 'Incremental, one machine'))} to {ms(scv(sc[-1], 'Incremental, one machine'))}, and "
         f"DSpade with four partitions from {ms(scv(sc[0], 'DSpade, in parallel'))} to {ms(scv(sc[-1], 'DSpade, in parallel'))} in parallel "
         f"({scv(sc[-1], 'DSpade, in parallel') / scv(sc[0], 'DSpade, in parallel'):.1f} times; {ms(scv(sc[0], 'DSpade, in turn'))} to "
         f"{ms(scv(sc[-1], 'DSpade, in turn'))} in turn). The cost of a batch follows the part of the order it touches and grows much "
         f"more slowly than the graph.") if sc else "The scalability runs did not complete.",
        (f"Partitioning also divides the repair work. On the largest graph the local updates of all partitions together take "
         f"{ms(lw.get('1', float('nan')))} with one partition and {ms(lw.get(kmax, float('nan')))} with {kmax}, and the slowest single "
         f"partition, which decides the wall-clock time on a cluster, takes {ms(slowest.get(kmax, float('nan')))}. A vertex whose weight "
         f"grows is only moved inside the order of its own partition, which is several times shorter. On one host the total time "
         f"('in turn') is lowest at k = {best_k}; with more partitions the boundary round has more candidates to peel.") if lw else "",
    ]
    cores = T.rows("cores")
    gfr = T.rows("graphframes")
    gf_big = gfr[-1]["Edges"] if gfr else None
    g = {r["Method"].split(",")[0] + ("|" + r["Method"].split("eps = ")[1] if "eps" in r["Method"] else ""): r
         for r in T.rows("graphframes", Edges=gf_big)} if gf_big else {}
    p_cores = (f"On the Spark backend (Table 12) the batch time goes from {cores[0]['Batch (s)']} s with one core to "
               f"{cores[-1]['Batch (s)']} s with {cores[-1]['Cores']} cores (speed-up {cores[-1]['Speed-up']}); the local updates of round 1 "
               f"alone go from {cores[0]['Round 1 wall time (s)']} s to {cores[-1]['Round 1 wall time (s)']} s. The session has "
               f"{(S.get('env') or {}).get('cpus', 4)} cores, so the scaling stops there.") if cores else ""
    gf_eps = [r for r in T.rows("graphframes", Edges=gf_big) if "GraphFrames" in r["Method"]] if gf_big else []
    ex_r = [r for r in T.rows("graphframes", Edges=gf_big) if r["Method"].startswith("Exact")] if gf_big else []
    ds_r = [r for r in T.rows("graphframes", Edges=gf_big) if r["Method"].startswith("DSpade")] if gf_big else []
    p_gf = (f"Table 13 puts this next to the Spark-native alternative, the static algorithm of Bahmani et al. on GraphFrames. On a graph "
            f"of {gf_big} edges one computation takes {rng([num(r['Seconds']) for r in gf_eps], '{:,.0f}')} s and reaches "
            f"{rng([num(r['Density / exact']) for r in gf_eps], '{:.2f}')} of the density of exact peeling, while exact peeling on one "
            f"machine takes {ex_r[0]['Seconds']} s and DSpade loads the whole graph as one batch in {ds_r[0]['Seconds']} s. Every "
            f"round of the GraphFrames algorithm is a Spark job with joins and shuffles; recomputing in this way after every micro-batch "
            f"is not an option, which is the reason to maintain the peeling order instead.") if gf_eps and ex_r and ds_r else ""
    out["res_scalability2"] = [p for p in (p_cores, p_gf) if p]

    # ---------------------------------------------------------------- 5.6 detection
    def best(d, method_prefix):
        r = [x for x in T.rows("detection", Dataset=d) if x["Method"].startswith(method_prefix)]
        return max(r, key=lambda x: num(x["F1"])) if r else None
    bu_e, bu_d = best(UPI, "Exact"), best(UPI, "DSpade")
    other = [num(x["F1"]) for d in (PAYSIM, ELLIPTIC) for x in T.rows("detection", Dataset=d)]
    out["res_detection"] = [
        (f"Detection F1 is measured on the accounts of the reported communities (Table 14). On the UPI-like graph, where fraud rings "
         f"are dense by construction, exact peeling reaches F1 {bu_e['F1']} (scheme {bu_e['Scheme']}, precision {bu_e['Precision']}, recall "
         f"{bu_e['Recall']}). DSpade with the same scheme reaches " + ", ".join(
             f"{T.cell('detection', 'F1', Dataset=UPI, Scheme=bu_e['Scheme'], Method='DSpade, B = ' + b)} at B = {b}" for b in ("512", "2,048", "8,192"))
         + f". Finding the one densest subgraph needs few candidates (Section 5.2), but reporting *all* rings needs every ring inside the "
         f"candidate set, and the rings are not the densest regions of the graph. At B = 8,192 the candidates are at most 32,768 of the "
         f"{T.cell('datasets', 'Nodes', Dataset=UPI)} accounts, and the detection quality of exact peeling is reached"
         + (f" (scheme DG: {T.cell('detection', 'F1', Dataset=UPI, Scheme='DG', Method='DSpade, B = 8,192')} against "
            f"{T.cell('detection', 'F1', Dataset=UPI, Scheme='DG', Method='Exact peeling')})" if bu_e['Scheme'] != 'DG' else "")
         + (f". With DW weights neither method finds the rings (exact peeling: F1 "
            f"{T.cell('detection', 'F1', Dataset=UPI, Scheme='DW', Method='Exact peeling')}, DSpade at most "
            f"{f3(max(num(x['F1']) for x in T.rows('detection', Dataset=UPI, Scheme='DW') if x['Method'].startswith('DSpade')))}): groups around merchants with large amounts are "
            f"denser than the rings, which is what the FD weighting is designed to discount."
            if T.val('detection', 'F1', Dataset=UPI, Scheme='DW', Method='Exact peeling') < 0.2 else ".")) if bu_e and bu_d else "",
        f"On PaySim and Elliptic the F1 of both methods is close to zero (at most {f3(max(other)) if other else 'n/a'}). This is not an "
        f"error of the distributed method, which returns what exact peeling returns, but a property of the data: PaySim's frauds are "
        f"single transfers followed by a cash-out, and Elliptic's illicit transactions sit in sparse, chain-like flows. Neither forms a "
        f"dense subgraph, so density alone cannot find them. Section 5.8 therefore uses the peeling state as input of a supervised model.",
    ]

    # ---------------------------------------------------------------- 5.7 streaming
    st = T.rows("streaming")
    mongo = S.get("mongo") or {}
    docs = sum(int(v.get("documents", 0)) for v in (mongo.get("collections") or {}).values())
    sink = st[0]["Sink"] if st else "n/a"
    p_mongo = (f"After the run the MongoDB server (version {mongo.get('server', '?')}) holds {docs:,} alert documents; because the "
               f"documents are upserted under the key stream, batch and rank, replaying a micro-batch does not add any."
               if mongo else "No MongoDB server was available in this run; the alerts were written to a JSONL file with the same documents.")
    out["res_streaming"] = [
        (f"The complete job (Structured Streaming file source, `foreachBatch`, DSpade on the Spark backend, alert sink {sink}) processed "
         + "; ".join(f"{NAME.get(r['Dataset'], r['Dataset'])}: {r['Micro-batches']} micro-batches of about {r['Edges per batch']} edges, {r['Batch, mean (s)']} s "
                     f"per batch on average (95th percentile {r['Batch, p95 (s)']} s), {r['Alerts written']} alerts" for r in st)
         + f" (Table 15). Writing the alerts takes {rng([num(r['Alert sink (ms)']) for r in st], '{:.0f}')} ms per batch. {p_mongo}") if st
        else "The streaming runs did not complete.",
    ]

    # ---------------------------------------------------------------- 5.8 supervised detectors
    tenv = S.get("train_env") or {}
    def f1(task, model, feats):
        return T.cell("training", "F1 (mean ± sd)", Task=task, Model=model, Features=feats)

    def tr(task, model, feats, col):
        return T.cell("training", col, Task=task, Model=model, Features=feats)
    dev = f"on a Kaggle GPU ({tenv.get('gpu')})" if tenv.get("gpu") else "on a Kaggle CPU session, because no GPU session became free"
    p_tr = [f"The models were trained {dev}. Table 16 gives the test scores of the fraud class, averaged over the seeds."]
    if T.rows("training", Task="UPI-like"):
        p_tr.append(f"**UPI-like (train on one graph, test on another).** With degree features only, XGBoost reaches F1 "
                    f"{f1('UPI-like', 'xgboost', 'degree')}; the peeling features {change(f1('UPI-like', 'xgboost', 'degree'), f1('UPI-like', 'xgboost', 'degree+peel'))}, "
                    f"and on their own they reach {f1('UPI-like', 'xgboost', 'peel_only')}, as much as the degree features.")
    if T.rows("training", Task="Elliptic"):
        nl = T.cell('training', 'Number of features', Task='Elliptic', Model='xgboost', Features='local')
        na = T.cell('training', 'Number of features', Task='Elliptic', Model='xgboost', Features='all')
        pairs = [(f"XGBoost on the {nl} local features", f1('Elliptic', 'xgboost', 'local'), f1('Elliptic', 'xgboost', 'local+peel')),
                 (f"XGBoost on all {na} features", f1('Elliptic', 'xgboost', 'all'), f1('Elliptic', 'xgboost', 'all+peel')),
                 ("GraphSAGE", f1('Elliptic', 'graphsage', 'all'), f1('Elliptic', 'graphsage', 'all+peel')),
                 ("the MLP", f1('Elliptic', 'mlp', 'all'), f1('Elliptic', 'mlp', 'all+peel'))]
        noise = [x for x in pairs if abs(num(x[2]) - num(x[1])) <= max(sd(x[1]) + sd(x[2]), 0.005)]
        clear = [x for x in pairs if x not in noise]
        txt = "**Elliptic (temporal split).** "
        if noise:
            txt += (("Every difference" if not clear else "Most differences") + " between a model without and with peeling features "
                    "stays within the spread of the seeds: " + "; ".join(f"{n} {a} without and {b} with" for n, a, b in noise) + ". ")
        for n, a, b in clear:
            txt += f"For {n} the peeling features {change(a, b)}. "
        txt += (f"On their own the peeling features reach only {f1('Elliptic', 'xgboost', 'peel_only')}, in line with Section 5.6. The "
                f"boosted trees are clearly ahead of the neural models on this dataset, as in the original Elliptic study.")
        p_tr.append(txt)
    if T.rows("training", Task="PaySim"):
        p_tr.append(f"**PaySim (temporal split, TRANSFER and CASH_OUT rows).** With the transaction fields only, the peeling features of the "
                    f"two accounts {change(f1('PaySim', 'xgboost', 'tx'), f1('PaySim', 'xgboost', 'tx+peel'))} (PR-AUC from "
                    f"{tr('PaySim', 'xgboost', 'tx', 'PR-AUC')} to {tr('PaySim', 'xgboost', 'tx+peel', 'PR-AUC')}). With the balance columns, which "
                    f"almost reveal the label in this simulator, they {change(f1('PaySim', 'xgboost', 'tx+balance'), f1('PaySim', 'xgboost', 'tx+balance+peel'))}.")
    out["res_training"] = p_tr
    out["res_training2"] = [
        "Taken together, the gain from peeling features is clear in one case only: PaySim without the balance columns, where little "
        "else is known about an account. On the UPI-like graph they are as informative as the degree features but add nothing "
        "measurable on top of them, and on Elliptic all differences stay within the spread of the seeds. Where rich features exist "
        "(PaySim balances) they do not help. The peeling state is a by-product of maintaining the order, so a detector can read it in "
        "real time without extra graph computation, but it is a supplement to transaction features and not a replacement for them.",
    ]

    # ---------------------------------------------------------------- limitations, conclusion, objectives
    out["limitations"] = [
        "- **Insertions only.** Like the algorithm it extends, DSpade handles new transactions. Deleting or expiring edges (a sliding "
        "window) needs a decremental repair of the peeling order, which is not implemented.",
        "- **The one-half guarantee is certified per batch, not always.** It holds whenever the batch is *covered*. Otherwise the "
        "answer is still certified against the upper bound Ū, but that ratio can be loose"
        + (f" ({join(uncovered)}: {'no batch' if all(num(cov[d]) == 0 and num(cov2[d]) == 0 for d in uncovered) else 'few batches'} covered)." if uncovered else "."),
        "- **The budget B has to be chosen,** and with hash placement on a graph without a compact dense core no "
        "practical B is enough" + (f" ({hash_bad[0]}, Table 8)." if hash_bad else ".") + " Reporting many communities needs a much larger budget than "
        "finding the densest one (Section 5.6). The affinity placement is greedy and never moves an account later, so a bad early "
        "decision stays.",
        "- **Driver and coordinator are single processes.** The router keeps the partition of every account in memory, and the "
        "coordinator peels up to k × B candidates. Both are small compared with the graph, but they are not distributed.",
        f"- **One host, no cluster.** All measurements come from Kaggle sessions with {(S.get('env') or {}).get('cpus', 4)} cores "
        "each and Spark in local mode. The 'in parallel' times are computed from measured per-partition times, there is no network, and "
        "partition state is kept in memory-mapped files on the local disk. On a real cluster the state needs storage that every "
        "executor can reach, and recovery of that state after a lost executor is not implemented beyond replay-safe batches.",
        "- **Single-edge updates can be slow on flat graphs.** On PaySim one insertion scans more than half of the peeling order, "
        "because millions of accounts have equal or almost equal peeling weights (Section 5.1). Micro-batches spread this cost over many "
        "edges, they do not remove it.",
        "- **Density is a weak fraud signal on two of the three datasets.** On PaySim and Elliptic neither exact peeling nor DSpade "
        "detects the labelled fraud. The UPI-like graphs are synthetic and contain rings by construction; they are not real UPI data.",
        "- **Baselines and models are modest.** The GraphFrames baseline was run on graphs of up to about a million edges, the FD "
        "weights are fixed when an edge arrives, and the neural models are small and not tuned.",
    ]
    b512 = {d: T.val("accuracy_budget", "Density ratio, worst batch", Dataset=d, **{"Budget B": "512"}) for d in DS}
    out["conclusion"] = [
        f"The project reproduced Spade's incremental peeling on one machine ({rng(s1)} times faster than re-peeling for single-edge "
        f"updates, same densities) and extended it to DSpade, a partition-aware version for Spark in which each partition maintains "
        f"its own peeling order and talks to a coordinator in two rounds of bounded size.",
        f"The approximation bound was proved and is reported online as a certificate. In {n_ref} comparisons with exact peeling on "
        f"PaySim, Elliptic and UPI-like graphs no proved inequality was violated. With four partitions the mean density ratio to exact "
        f"peeling is at least 0.99 from B = {bm_all:,}, and from B = {b_all:,} the answer is within 1 % of exact peeling in every batch"
        + (f" on {join([d for d in DS if b_ok[d]])}" if never else "") + ". The boundary round is what makes this possible: with "
        f"local sets only, the ratio falls as Theorem 3 predicts.",
        f"A micro-batch is {rng(gain, '{:,.1f}')} times cheaper than re-peeling with one core per partition, the cost per batch grows "
        f"much more slowly than the graph up to {e_hi} edges, and the complete Structured Streaming job writes its alerts to MongoDB without "
        f"duplicates. On the UPI-like graph its communities detect the planted rings as well as exact peeling once the budget is large "
        f"enough (F1 {bu_d['F1'] if bu_d else 'n/a'} against {bu_e['F1'] if bu_e else 'n/a'}). Where fraud is not dense (PaySim, "
        f"Elliptic), peeling alone does not detect it, and the peeling state helps a supervised model only when few other features "
        f"are available. The natural next steps are deletions, a run on a real cluster, and moving accounts "
        f"between partitions when the placement turns out badly.",
    ]
    out["tables"]["objectives"] = {
        "title": "Objectives of the brief and what was done", "header": ["Objective", "Outcome"], "note": "",
        "rows": [
            ["1. Reproduce Spade on samples", f"`dspade.core`: exact and incremental peeling with DG, DW and FD on samples of all three datasets; "
                                              f"same densities as static peeling, {rng(s1)} times faster for single-edge updates (Section 5.1)."],
            ["2. Distributed design", "Partition-aware incremental peeling with ghost graphs, two rounds per micro-batch and at most k × B "
                                      "candidates; Spark backend, Structured Streaming job, MongoDB alert store (Sections 2 and 5.7)."],
            ["3. Error bound", f"Theorems 1 to 8 with proofs (`docs/BOUND.md`), a certificate computed online, {viol:.0f} violations in {n_ref} "
                               f"measured comparisons (Sections 2.3 and 5.3)."],
            ["4. Evaluation", "Update latency, error against exact peeling, scalability with graph size, partitions and cores, detection F1, "
                              "communication, and supervised detectors trained on Kaggle (Sections 5.2 to 5.8)."],
            ["Deliverables", "Library (`dspade`, 61 tests), study (`experiments/`, Kaggle kernels, result tables) and this report."],
        ],
    }
    return out
