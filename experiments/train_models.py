#!/usr/bin/env python
"""Supervised fraud detection with and without peeling features.

The incremental peeler is used as an online feature service: before the model scores an
account or a transaction, it reads the peeling state built from the edges seen so far
(removal weight, weighted core number, rank, density of the remaining set, membership of the
densest set). Every model is trained twice, without and with these features, on the same split.

Tasks
  elliptic   node classification (illicit / licit), temporal split, XGBoost, MLP and GraphSAGE
  paysim     transaction classification, temporal split, XGBoost
  upi        node classification on synthetic UPI-like graphs, trained on one graph and tested
             on another, XGBoost

Uses the GPU when one is present (XGBoost ``device=cuda``, PyTorch CUDA); runs on CPU otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dspade.core import IncPeeler  # noqa: E402
from dspade.data import make_upi  # noqa: E402
from dspade.eval.features import FEATURE_NAMES, peel_features  # noqa: E402
from dspade.eval.runner import first_appearance  # noqa: E402
from dspade.eval.weights import _fraudar_frozen, edge_weights  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------ metrics
def best_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))]) if thr.size else 0.5


def score(y, p, thr):
    from sklearn.metrics import average_precision_score, roc_auc_score
    pred = p >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    pr = tp / max(1, tp + fp)
    rc = tp / max(1, tp + fn)
    return dict(f1=2 * pr * rc / max(1e-12, pr + rc), precision=pr, recall=rc,
                pr_auc=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)), threshold=thr)


# ------------------------------------------------------------------------------ models
def fit_xgb(Xtr, ytr, Xva, yva, Xte, seed, device, names=None):
    import xgboost as xgb
    spw = float(np.sum(ytr == 0)) / max(1.0, float(np.sum(ytr == 1)))
    m = xgb.XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=1.0, tree_method="hist", device=device, scale_pos_weight=min(spw, 30.0),
                          eval_metric="aucpr", early_stopping_rounds=60, random_state=seed, n_jobs=os.cpu_count())
    t0 = time.perf_counter()
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    fit_s = time.perf_counter() - t0
    m.set_params(device="cpu")                     # predictions from numpy arrays
    imp = None
    if names is not None:
        gain = m.get_booster().get_score(importance_type="total_gain")
        tot = sum(gain.values()) or 1.0
        imp = {names[int(k[1:])]: v / tot for k, v in gain.items()}
    return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1], fit_s, imp


GNN = {"hidden": 256, "epochs": 300, "seeds": None}     # set from the command line


def fit_gnn(X, y, edges, idx_tr, idx_va, idx_te, seed, device, use_graph=True, hidden=None, epochs=None, lr=3e-3):
    """Two-layer GraphSAGE with a mean aggregator, full batch. ``use_graph=False`` gives an MLP."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    hidden, epochs = hidden or GNN["hidden"], epochs or GNN["epochs"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    if not use_graph:                               # an MLP scores rows independently: keep the labelled rows only
        keep = np.concatenate([idx_tr, idx_va, idx_te])
        X, y = np.ascontiguousarray(X[keep]), y[keep]
        idx_tr = np.arange(idx_tr.size)
        idx_va = idx_tr.size + np.arange(idx_va.size)
        idx_te = idx_tr.size + idx_va.size + np.arange(idx_te.size)
    n = X.shape[0]
    dev = torch.device(device)
    x = torch.from_numpy(X).to(dev)
    yt = torch.from_numpy(y.astype(np.float32)).to(dev)
    A = None
    if use_graph:
        s = np.concatenate([edges[0], edges[1]])
        d = np.concatenate([edges[1], edges[0]])
        deg = np.bincount(s, minlength=n).astype(np.float32)
        val = 1.0 / deg[s]
        A = torch.sparse_coo_tensor(torch.from_numpy(np.stack([s, d])), torch.from_numpy(val), (n, n)).coalesce().to(dev)
        if dev.type == "cpu":
            A = A.to_sparse_csr()                   # faster products on CPU
        AX = torch.sparse.mm(A, x)                  # mean of the neighbours' inputs: constant, computed once

    class Net(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.s1, self.s2 = nn.Linear(d_in, hidden), nn.Linear(hidden, hidden)
            self.n1, self.n2 = nn.Linear(d_in, hidden, bias=False), nn.Linear(hidden, hidden, bias=False)
            self.out = nn.Linear(hidden, 1)

        def forward(self, h):
            for i, (ls, ln) in enumerate(((self.s1, self.n1), (self.s2, self.n2))):
                z = ls(h)
                if A is not None:
                    z = z + ln(AX if i == 0 else torch.sparse.mm(A, h))
                h = F.dropout(F.relu(z), 0.3, self.training)
            return self.out(h).squeeze(-1)

    net = Net(X.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=5e-4)
    itr, iva, ite = (torch.from_numpy(i).to(dev) for i in (idx_tr, idx_va, idx_te))
    pos_w = torch.tensor(min(30.0, float(np.sum(y[idx_tr] == 0)) / max(1.0, float(np.sum(y[idx_tr] == 1)))), device=dev)
    from sklearn.metrics import average_precision_score
    best, best_p = -1.0, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(net(x)[itr], yt[itr], pos_weight=pos_w)
        loss.backward()
        opt.step()
        if ep % 5 == 4 or ep == epochs - 1:
            net.eval()
            with torch.no_grad():
                p = torch.sigmoid(net(x))
            ap = average_precision_score(y[idx_va], p[iva].cpu().numpy())
            if ap > best:
                best, best_p = ap, (p[iva].cpu().numpy(), p[ite].cpu().numpy())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return best_p[0], best_p[1], time.perf_counter() - t0, None


# ------------------------------------------------------------------------------ features
def standardise(F, idx_fit):
    mu = F[idx_fit].mean(0)
    sd = F[idx_fit].std(0)
    sd[sd < 1e-9] = 1.0
    return ((F - mu) / sd).astype(np.float32)


def elliptic_features(st):
    """Causal peeling features: a node is described by the state after its own time step only."""
    node_time = np.asarray(st.meta["node_time"])
    n = st.n_nodes
    perm = np.argsort(node_time, kind="stable")
    new_id = np.empty(n, dtype=np.int64)
    new_id[perm] = np.arange(n)
    s, d, t = new_id[st.src], new_id[st.dst], np.asarray(st.t)
    counts = np.bincount(node_time, minlength=int(node_time.max()) + 1)
    weights = {"DG": np.ones(s.size), "FD": _fraudar_frozen(d, n, 5.0)}
    blocks, names = [], []
    t0 = time.perf_counter()
    for scheme, w in weights.items():
        p = IncPeeler()
        F = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
        lo = 0
        for step in range(1, counts.size):
            hi = lo + int(counts[step])
            m = t == step
            p.apply(s[m], d[m], w[m], n_new=hi - lo)
            F[lo:hi] = peel_features(p)[lo:hi]
            lo = hi
        blocks.append(F)
        names += [f"peel_{scheme}_{f}" for f in FEATURE_NAMES]
    deg_out = np.bincount(s, minlength=n).astype(np.float32)
    deg_in = np.bincount(d, minlength=n).astype(np.float32)
    blocks.append(np.log1p(np.stack([deg_out, deg_in], 1)))
    names += ["deg_out", "deg_in"]
    F = np.concatenate(blocks, 1)[new_id]          # back to the original node ids
    return F, names, time.perf_counter() - t0


def task_elliptic(path, seeds, device, rows, imps):
    from dspade.data import load_elliptic
    st = load_elliptic(path)
    X = np.asarray(st.node_x, dtype=np.float32)
    y = np.asarray(st.node_label)
    tm = np.asarray(st.meta["node_time"])
    P, pnames, feat_s = elliptic_features(st)
    log("elliptic", X.shape, "labelled", int((y >= 0).sum()), "illicit", int((y == 1).sum()), f"peel features {feat_s:.1f}s")
    lab = y >= 0
    idx_tr = np.flatnonzero(lab & (tm <= 29))
    idx_va = np.flatnonzero(lab & (tm >= 30) & (tm <= 34))
    idx_te = np.flatnonzero(lab & (tm >= 35))
    Ps = standardise(P, idx_tr)
    n_local = 93
    sets = {"local": X[:, :n_local], "local+peel": np.concatenate([X[:, :n_local], Ps], 1),
            "all": X, "all+peel": np.concatenate([X, Ps], 1), "peel_only": Ps}
    names = {"local": [f"local_{i}" for i in range(n_local)], "all": [f"x_{i}" for i in range(X.shape[1])]}
    names["local+peel"] = names["local"] + pnames
    names["all+peel"] = names["all"] + pnames
    names["peel_only"] = pnames
    yb = (y == 1).astype(np.int8)
    for fs, Xs in sets.items():
        for seed in range(seeds):
            pv, pt, fit_s, imp = fit_xgb(Xs[idx_tr], yb[idx_tr], Xs[idx_va], yb[idx_va], Xs[idx_te], seed, device, names[fs])
            thr = best_threshold(yb[idx_va], pv)
            rows.append(dict(task="elliptic", model="xgboost", features=fs, seed=seed, fit_s=fit_s, n_features=Xs.shape[1],
                             **score(yb[idx_te], pt, thr)))
            if seed == 0 and "peel" in fs:
                imps.append(dict(task="elliptic", features=fs, peel_gain_share=sum(v for k, v in imp.items() if k in pnames),
                                 top=json.dumps(sorted(imp.items(), key=lambda kv: -kv[1])[:8])))
        log("elliptic xgboost", fs, f"F1 {np.mean([r['f1'] for r in rows[-seeds:]]):.4f}")
    edges = (np.asarray(st.src), np.asarray(st.dst))
    for model, use_graph in (("mlp", False), ("graphsage", True)):
        for fs in ("all", "all+peel"):
            n_seeds = min(seeds, GNN["seeds"] or seeds)
            for seed in range(n_seeds):
                pv, pt, fit_s, _ = fit_gnn(np.ascontiguousarray(sets[fs]), yb, edges, idx_tr, idx_va, idx_te, seed, device, use_graph)
                thr = best_threshold(yb[idx_va], pv)
                rows.append(dict(task="elliptic", model=model, features=fs, seed=seed, fit_s=fit_s,
                                 n_features=sets[fs].shape[1], **score(yb[idx_te], pt, thr)))
            log("elliptic", model, fs, f"F1 {np.mean([r['f1'] for r in rows[-n_seeds:]]):.4f}")
    return dict(nodes=int(st.n_nodes), edges=int(st.n_edges), train=int(idx_tr.size), val=int(idx_va.size),
                test=int(idx_te.size), illicit_test=int(yb[idx_te].sum()), peel_feature_s=feat_s)


def paysim_features(df, schemes=("DW", "FD")):
    """Per transaction, the peeling state of its two accounts *before* its hour is inserted."""
    cust = df.nameDest.str.startswith("C").to_numpy()
    g = df[cust]
    codes, _ = pd.factorize(np.stack([g.nameOrig.to_numpy(), g.nameDest.to_numpy()], 1).ravel())
    codes = codes.reshape(-1, 2).astype(np.int64)
    n = int(codes.max()) + 1
    src, dst, step = codes[:, 0], codes[:, 1], g.step.to_numpy()
    weights = {"DW": np.log1p(g.amount.to_numpy()), "FD": _fraudar_frozen(dst, n, 5.0)}
    bounds = np.flatnonzero(np.diff(step)) + 1
    bounds = np.concatenate([[0], bounds, [step.size]])
    k = len(FEATURE_NAMES)
    out = np.zeros((step.size, 2 * (2 + k * len(schemes))), dtype=np.float32)
    names = [f"{e}_{f}" for e in ("src", "dst") for f in
             ["seen", "degree"] + [f"peel_{s}_{x}" for s in schemes for x in FEATURE_NAMES]]
    deg = np.zeros(n, dtype=np.float32)
    peelers = {s: IncPeeler(vertex_capacity=n, edge_capacity=step.size) for s in schemes}
    n_seen = 0
    t0 = time.perf_counter()
    width = out.shape[1] // 2
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        for e, ids in enumerate((src[lo:hi], dst[lo:hi])):
            old = ids < n_seen
            col = e * width
            out[lo:hi, col] = old
            out[lo:hi, col + 1] = np.log1p(deg[ids])
        if n_seen:
            for j, s in enumerate(schemes):
                F = peel_features(peelers[s])
                for e, ids in enumerate((src[lo:hi], dst[lo:hi])):
                    old = ids < n_seen
                    c0 = e * width + 2 + j * k
                    out[lo:hi, c0:c0 + k][old] = F[ids[old]]
        n_now = int(max(src[lo:hi].max(), dst[lo:hi].max())) + 1
        n_now = max(n_now, n_seen)
        for s in schemes:
            peelers[s].apply(src[lo:hi], dst[lo:hi], weights[s][lo:hi], n_new=n_now - n_seen)
        np.add.at(deg, src[lo:hi], 1.0)
        np.add.at(deg, dst[lo:hi], 1.0)
        n_seen = n_now
    full = np.zeros((len(df), out.shape[1]), dtype=np.float32)
    full[cust] = out
    return full, names, time.perf_counter() - t0, dict(graph_nodes=n, graph_edges=int(step.size))


def task_paysim(path, seeds, device, rows, imps, max_rows=None):
    cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest", "isFraud"]
    df = pd.read_csv(path, usecols=cols, nrows=max_rows)
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    G, gnames, feat_s, ginfo = paysim_features(df)
    log("paysim", len(df), "rows, graph", ginfo, f"peel features {feat_s:.1f}s")
    keep = df.type.isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    d = df[keep]
    G = G[keep]
    y = d.isFraud.to_numpy().astype(np.int8)
    step = d.step.to_numpy()
    last = int(step.max())
    a, b = int(0.55 * last), int(0.70 * last)
    tr, va, te = step <= a, (step > a) & (step <= b), step > b
    tx = np.stack([(d.type == "TRANSFER").to_numpy(), d.amount.to_numpy(), np.log1p(d.amount.to_numpy()), step % 24], 1)
    bal = d[["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]].to_numpy()
    tnames = ["is_transfer", "amount", "log_amount", "hour"]
    bnames = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    sets = {"tx": (tx, tnames), "tx+peel": (np.concatenate([tx, G], 1), tnames + gnames),
            "tx+balance": (np.concatenate([tx, bal], 1), tnames + bnames),
            "tx+balance+peel": (np.concatenate([tx, bal, G], 1), tnames + bnames + gnames)}
    for fs, (Xs, nm) in sets.items():
        Xs = Xs.astype(np.float32)
        for seed in range(seeds):
            pv, pt, fit_s, imp = fit_xgb(Xs[tr], y[tr], Xs[va], y[va], Xs[te], seed, device, nm)
            thr = best_threshold(y[va], pv)
            rows.append(dict(task="paysim", model="xgboost", features=fs, seed=seed, fit_s=fit_s, n_features=Xs.shape[1],
                             **score(y[te], pt, thr)))
            if seed == 0 and "peel" in fs:
                imps.append(dict(task="paysim", features=fs, peel_gain_share=sum(v for k, v in imp.items() if k in gnames),
                                 top=json.dumps(sorted(imp.items(), key=lambda kv: -kv[1])[:8])))
        log("paysim xgboost", fs, f"F1 {np.mean([r['f1'] for r in rows[-seeds:]]):.4f}")
    return dict(rows=int(len(df)), classified=int(keep.sum()), train=int(tr.sum()), val=int(va.sum()), test=int(te.sum()),
                fraud_train=int(y[tr].sum()), fraud_test=int(y[te].sum()), split_steps=[a, b], peel_feature_s=feat_s, **ginfo)


def upi_node_table(seed, n_tx):
    st = make_upi(n_users=n_tx // 10, n_merchants=n_tx // 200, n_tx=n_tx, n_rings=max(4, n_tx // 100_000), seed=seed)
    src, dst, n, lab, _ = first_appearance(st.src, st.dst, st.n_nodes, st.node_label)
    w = np.asarray(st.w, dtype=np.float64)
    base = np.stack([np.bincount(src, minlength=n), np.bincount(dst, minlength=n),
                     np.bincount(src, weights=w, minlength=n), np.bincount(dst, weights=w, minlength=n)], 1)
    base = np.log1p(base).astype(np.float32)
    blocks, names = [], []
    for scheme in ("DG", "DW", "FD"):
        p = IncPeeler(vertex_capacity=n, edge_capacity=src.size)
        p.apply(src, dst, edge_weights(st, scheme), n_new=n)
        blocks.append(peel_features(p))
        names += [f"peel_{scheme}_{f}" for f in FEATURE_NAMES]
    return base, np.concatenate(blocks, 1), (lab == 1).astype(np.int8), names


def task_upi(seeds, device, rows, imps, n_tx):
    tabs = [upi_node_table(s, n_tx) for s in (11, 12, 13)]
    bnames = ["out_degree", "in_degree", "out_weight", "in_weight"]
    pnames = tabs[0][3]
    for fs in ("degree", "degree+peel", "peel_only"):
        def build(t):
            return {"degree": t[0], "degree+peel": np.concatenate([t[0], t[1]], 1), "peel_only": t[1]}[fs]
        nm = {"degree": bnames, "degree+peel": bnames + pnames, "peel_only": pnames}[fs]
        Xtr, Xva, Xte = (build(t) for t in tabs)
        for seed in range(seeds):
            pv, pt, fit_s, imp = fit_xgb(Xtr, tabs[0][2], Xva, tabs[1][2], Xte, seed, device, nm)
            thr = best_threshold(tabs[1][2], pv)
            rows.append(dict(task="upi", model="xgboost", features=fs, seed=seed, fit_s=fit_s, n_features=Xtr.shape[1],
                             **score(tabs[2][2], pt, thr)))
            if seed == 0 and "peel" in fs:
                imps.append(dict(task="upi", features=fs, peel_gain_share=sum(v for k, v in imp.items() if k in pnames),
                                 top=json.dumps(sorted(imp.items(), key=lambda kv: -kv[1])[:8])))
        log("upi xgboost", fs, f"F1 {np.mean([r['f1'] for r in rows[-seeds:]]):.4f}")
    return dict(graphs=3, nodes=[int(t[0].shape[0]) for t in tabs], fraud_nodes=[int(t[2].sum()) for t in tabs], n_tx=n_tx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="upi,elliptic,paysim")
    ap.add_argument("--paysim", default=os.environ.get("PAYSIM_CSV", ""))
    ap.add_argument("--elliptic", default=os.environ.get("ELLIPTIC_DIR", ""))
    ap.add_argument("--out", default="experiments/results/train")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--paysim-rows", type=int, default=None)
    ap.add_argument("--upi-tx", type=int, default=1_000_000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--gnn-hidden", type=int, default=256)
    ap.add_argument("--gnn-epochs", type=int, default=300)
    ap.add_argument("--gnn-seeds", type=int, default=None, help="fewer seeds for the neural models (CPU sessions)")
    args = ap.parse_args()
    GNN.update(hidden=args.gnn_hidden, epochs=args.gnn_epochs, seeds=args.gnn_seeds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count()}
    device = args.device
    try:
        import torch
        env["torch"] = torch.__version__
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_count"] = torch.cuda.device_count()
    except ImportError:
        device = "cpu" if device == "auto" else device
    import xgboost
    env.update(xgboost=xgboost.__version__, device=device, gnn_hidden=args.gnn_hidden, gnn_epochs=args.gnn_epochs,
               gnn_seeds=args.gnn_seeds or args.seeds)
    log("environment", env)
    rows, imps, info = [], [], {}
    tasks = [t for t in args.tasks.split(",") if t]

    def save():
        df = pd.DataFrame(rows)
        if len(df):
            df["device"] = device
            df.to_csv(out / "train_results.csv", index=False)
            agg = df.groupby(["task", "model", "features"], sort=False).agg(
                f1_mean=("f1", "mean"), f1_std=("f1", "std"), precision=("precision", "mean"), recall=("recall", "mean"),
                pr_auc=("pr_auc", "mean"), roc_auc=("roc_auc", "mean"), fit_s=("fit_s", "mean"), seeds=("seed", "count"),
                n_features=("n_features", "first")).reset_index()
            agg.to_csv(out / "train_summary.csv", index=False)
        pd.DataFrame(imps).to_csv(out / "train_importance.csv", index=False)
        json.dump({"env": env, "tasks": info}, open(out / "train_info.json", "w"), indent=1, default=str)

    for t in tasks:
        t0 = time.perf_counter()
        try:
            if t == "upi":
                info[t] = task_upi(args.seeds, device, rows, imps, args.upi_tx)
            elif t == "elliptic":
                info[t] = task_elliptic(args.elliptic, args.seeds, device, rows, imps)
            elif t == "paysim":
                info[t] = task_paysim(args.paysim, min(args.seeds, 3), device, rows, imps, args.paysim_rows)
            info[t]["seconds"] = time.perf_counter() - t0
        except Exception as exc:  # keep the finished tasks
            import traceback
            traceback.print_exc()
            info[t] = {"error": repr(exc)}
        save()
    log("done")
    if (out / "train_summary.csv").exists():
        print(pd.read_csv(out / "train_summary.csv").round(4).to_string())


if __name__ == "__main__":
    main()
