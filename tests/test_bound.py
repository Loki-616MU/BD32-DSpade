"""Numerical checks of every theorem in docs/BOUND.md on small graphs with brute-force optima."""
import itertools

import numpy as np
import pytest

from dspade.dist import DSpade, exact_peel
from dspade.eval.metrics import set_density


def brute_force_opt(n, src, dst, w):
    """g* by enumerating all non-empty subsets (n <= 14)."""
    best = 0.0
    masks = np.arange(1, 1 << n, dtype=np.int64)
    inside = ((masks[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
    f = np.zeros(masks.size)
    for s, d, x in zip(src, dst, w):
        f += x * (inside[:, s] & inside[:, d])
    best = float((f / inside.sum(axis=1)).max())
    return best


def random_stream(rng, n, m, weighted=True, self_loops=False):
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    if not self_loops:
        dst = np.where(dst == src, (dst + 1) % n, dst)
    w = rng.uniform(0.2, 3.0, m) if weighted else np.ones(m)
    # dense ids in order of first appearance, as the data layer guarantees
    seen, ids = {}, []
    for x in np.stack([src, dst], 1).ravel():
        if x not in seen:
            seen[x] = len(seen)
        ids.append(seen[x])
    ids = np.array(ids).reshape(-1, 2)
    return len(seen), ids[:, 0].astype(np.int64), ids[:, 1].astype(np.int64), w


@pytest.mark.parametrize("partitioner", ["hash", "affinity"])
@pytest.mark.parametrize("k,budget", [(1, 3), (2, 2), (3, 3), (4, 2), (3, 100)])
def test_theorems_on_small_graphs(partitioner, k, budget):
    rng = np.random.default_rng(1000 * k + budget + (partitioner == "hash"))
    for trial in range(25):
        n, src, dst, w = random_stream(rng, int(rng.integers(4, 12)), int(rng.integers(5, 40)),
                                       weighted=bool(trial % 2), self_loops=trial % 5 == 0)
        eng = DSpade(k=k, budget=budget, partitioner=partitioner, seed=trial)
        bs = int(rng.integers(1, 8))
        for lo in range(0, len(src), bs):
            end = min(lo + bs, len(src))
            res = eng.process_batch(src[lo:end], dst[lo:end], w[lo:end])
            s, d, x = src[:end], dst[:end], w[:end]
            n_seen = int(max(s.max(), d.max())) + 1
            g_star = brute_force_opt(n_seen, s, d, x)
            tol = 1e-9 * max(1.0, g_star)
            # Theorem 1: the reported density is the true density of the reported set
            assert res.size > 0
            assert abs(res.density - set_density(res.vertices, s, d, x)) <= tol
            assert res.density <= g_star + tol
            # Theorems 2 and 5.1: certified upper bounds
            assert res.U >= g_star - tol
            assert res.ub >= g_star - tol
            assert res.ratio <= res.density / g_star + 1e-9
            # Theorem 3: communication-free bound
            assert res.local_best >= 0.5 * g_star - res.chi_bar - tol
            # Theorem 5.2: covered batches have the guarantee of exact peeling
            if res.covered:
                assert res.density >= 0.5 * g_star - tol
            # Corollary 6: against exact peeling
            ex = exact_peel(n_seen, s, d, x)
            assert res.density <= 2 * ex["density"] + tol
            assert ex["density"] - res.density <= res.ub - res.density + tol
            # Theorem 7: bounded communication
            assert res.comm["summary_records"] <= k * (budget + 8)
            assert res.n_candidates <= k * budget
            assert res.comm["edge_records"] <= res.n_candidates * (res.n_candidates - 1)   # <= 2 per pair
            if k == 1 or budget >= n_seen:
                # one partition, or every vertex is a candidate: nothing is lost
                assert res.density >= 0.5 * g_star - tol
            if budget >= n_seen:
                assert res.covered and res.theta == 0.0


def test_split_clique_is_recovered_by_boundary_round():
    """The tightness example of BOUND.md: a clique spread over all partitions by hashing."""
    rng = np.random.default_rng(7)
    m_clique, n_noise = 24, 400
    pairs = np.array(list(itertools.combinations(range(m_clique), 2)))
    noise = rng.integers(m_clique, m_clique + n_noise, size=(600, 2))
    noise = noise[noise[:, 0] != noise[:, 1]]
    edges = np.concatenate([pairs, noise])
    edges = edges[rng.permutation(len(edges))]
    seen, flat = {}, []
    for x in edges.ravel():
        seen.setdefault(int(x), len(seen))
        flat.append(seen[int(x)])
    ids = np.array(flat).reshape(-1, 2)
    src, dst, w = ids[:, 0], ids[:, 1], np.ones(len(ids))
    clique = np.sort([seen[i] for i in range(m_clique)])
    g_clique = (m_clique - 1) / 2

    with_round = DSpade(k=4, budget=16, partitioner="hash")
    without = DSpade(k=4, budget=16, partitioner="hash", boundary_round=False)
    for lo in range(0, len(src), 100):
        r1 = with_round.process_batch(src[lo:lo + 100], dst[lo:lo + 100], w[lo:lo + 100])
        r0 = without.process_batch(src[lo:lo + 100], dst[lo:lo + 100], w[lo:lo + 100])
    assert r1.density >= g_clique - 1e-9
    assert set(clique).issubset(set(r1.vertices.tolist()))
    assert r1.covered and r1.ratio >= 0.5
    assert r0.density < 0.6 * g_clique          # local fragments only: degrades with k
    assert r0.ub >= g_clique


def test_disk_state_matches_memory(tmp_path):
    rng = np.random.default_rng(3)
    n, src, dst, w = random_stream(rng, 300, 3000)
    a = DSpade(k=3, budget=20, partitioner="affinity")
    b = DSpade(k=3, budget=20, partitioner="affinity", store_root=str(tmp_path / "state"))
    for lo in range(0, len(src), 250):
        ra = a.process_batch(src[lo:lo + 250], dst[lo:lo + 250], w[lo:lo + 250])
        rb = b.process_batch(src[lo:lo + 250], dst[lo:lo + 250], w[lo:lo + 250])
        assert ra.density == pytest.approx(rb.density, rel=1e-12)
        assert np.array_equal(ra.vertices, rb.vertices)
        assert ra.ub == pytest.approx(rb.ub, rel=1e-12)


def test_affinity_cuts_less_than_hash():
    """Communities that are active in bursts (as payment groups are) stay inside one partition."""
    rng = np.random.default_rng(5)
    parts = []
    for b in range(60):                       # 60 groups of 50 accounts, active one after another
        blk = rng.integers(b * 50, b * 50 + 50, size=(400, 2))
        noise = rng.integers(0, (b + 1) * 50, size=(40, 2))     # payments among accounts seen so far
        mix = np.concatenate([blk, noise])
        parts.append(mix[rng.permutation(len(mix))])
    edges = np.concatenate(parts)
    edges = edges[edges[:, 0] != edges[:, 1]]
    seen, flat = {}, []
    for x in edges.ravel():
        seen.setdefault(int(x), len(seen))
        flat.append(seen[int(x)])
    ids = np.array(flat).reshape(-1, 2)
    w = np.ones(len(ids))
    cut = {}
    for mode in ("hash", "affinity"):
        eng = DSpade(k=4, budget=32, partitioner=mode)
        for lo in range(0, len(ids), 200):
            eng.process_batch(ids[lo:lo + 200, 0], ids[lo:lo + 200, 1], w[lo:lo + 200])
        cut[mode] = eng.router.cut_fraction
        sizes = eng.router.sizes
        assert sizes.max() <= 1.6 * sizes.sum() / 4 + 40          # balanced
    assert cut["hash"] > 0.6
    assert cut["affinity"] < 0.5 * cut["hash"]


# ---------------------------------------------------------------- cases found by the independent review
def _true_density(vertices, src, dst, w):
    inside = np.isin(src, vertices) & np.isin(dst, vertices)
    return float(np.sum(np.asarray(w)[inside])) / max(1, len(vertices))


def test_reported_density_is_exact_with_huge_cut_weights():
    """Ghost weight minus cut weight loses digits; the answer's density must not."""
    s = np.array([0, 0, 0, 1, 1, 1, 0])
    d = np.array([2, 2, 2, 2, 2, 2, 1])
    w = np.array([1e15, 0.1, 0.1, 1e15, 0.1, 0.1, 0.2])
    for budget in (0, 2):
        eng = DSpade(k=2, budget=budget, partitioner="hash", seed=0)
        for i in range(len(s)):
            res = eng.process_batch(s[i:i + 1], d[i:i + 1], w[i:i + 1])
            if res.size:
                true = _true_density(res.vertices, s[:i + 1], d[:i + 1], w[:i + 1])
                assert abs(res.density - true) <= 1e-9 * max(1.0, true)


def test_answer_is_never_empty_on_a_graph_with_edges():
    eng = DSpade(k=4, budget=2, partitioner="hash", seed=0, alert_density=4.306244138982549)
    res = eng.process_batch(np.array([0, 0, 1, 3, 2, 5]), np.array([1, 1, 2, 4, 0, 3]), np.ones(6))
    assert res.size > 0
    eng = DSpade(k=4, budget=2, partitioner="hash", seed=0, boundary_round=False)
    res = eng.process_batch(np.array([0, 0, 1, 3, 2, 5]), np.array([1, 1, 2, 4, 0, 3]), np.ones(6))
    assert res.size > 0


def test_routing_sends_at_most_four_records_per_edge():
    rng = np.random.default_rng(3)
    eng = DSpade(k=3, budget=8, partitioner="hash")
    nxt = 0
    for _ in range(20):
        m = int(rng.integers(1, 12))
        hi = nxt + 2 * m
        s = rng.integers(0, hi, m)
        d = rng.integers(0, hi, m)
        # first-appearance labelling: relabel so that ids appear in order
        ids = {}
        for x in np.stack([s, d], 1).ravel():
            ids.setdefault(int(x) if int(x) < nxt else ("new", int(x)), None)
        mp = {}
        for key in ids:
            if isinstance(key, tuple):
                mp[key[1]] = nxt
                nxt += 1
        s = np.array([mp.get(int(x), int(x)) for x in s])
        d = np.array([mp.get(int(x), int(x)) for x in d])
        res = eng.process_batch(s, d, rng.random(m) + 0.1)
        assert res.comm["route_records"] <= 4 * m


def test_rejects_weights_that_break_the_model():
    eng = DSpade(k=2, budget=4)
    with pytest.raises(ValueError):
        eng.process_batch(np.array([0]), np.array([1]), np.array([0.0]))
    with pytest.raises(ValueError):
        eng.process_batch(np.array([0]), np.array([1]), np.array([np.nan]))
