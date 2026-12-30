"""The single-machine core: static peeling, incremental peeling, persistent state."""
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from dspade.core import IncPeeler, RefIncPeeler, best_suffix, is_valid_peeling, static_peel, static_peel_fast


def gen_graph(rng, n, m, weights="float", loops=0.05):
    src = rng.integers(0, n, m)
    dst = rng.integers(0, n, m)
    same = src == dst
    keep_loop = rng.random(m) < loops
    dst = np.where(same & ~keep_loop, (dst + 1) % n, dst)
    w = rng.uniform(0.1, 5.0, m) if weights == "float" else np.ones(m)
    return src.astype(np.int64), dst.astype(np.int64), w


@pytest.mark.parametrize("weights", ["float", "unit"])
def test_static_peel_is_valid_and_matches_fast(weights):
    rng = np.random.default_rng(0)
    for _ in range(40):
        n = int(rng.integers(1, 60))
        m = int(rng.integers(0, 250))
        src, dst, w = gen_graph(rng, n, m, weights)
        a = rng.uniform(0, 2, n) if rng.random() < 0.5 else None
        ref = static_peel(n, src, dst, w, a)
        fast = static_peel_fast(n, src, dst, w, a)
        assert is_valid_peeling(n, src, dst, w, a, ref.order, ref.delta)
        assert is_valid_peeling(n, src, dst, w, a, fast.order, fast.delta)
        if weights == "float":
            assert fast.best_density == pytest.approx(ref.best_density, rel=1e-9)
        assert fast.best_density == pytest.approx(best_suffix(fast.delta)[1])


def test_validity_checker_rejects_wrong_sequences():
    src = np.array([0, 0, 1, 2]); dst = np.array([1, 2, 2, 3]); w = np.ones(4)
    good = static_peel(4, src, dst, w)
    assert is_valid_peeling(4, src, dst, w, None, good.order, good.delta)
    assert not is_valid_peeling(4, src, dst, w, None, np.array([0, 1, 2, 3]))        # 3 has weight 1 < 2
    assert not is_valid_peeling(4, src, dst, w, None, np.array([3, 3, 1, 0]))        # not a permutation
    assert not is_valid_peeling(4, src, dst, w, None, good.order, good.delta + 0.5)  # wrong weights


def replay(make, rng, n_final, m, weights, batch, loops=0.05, vw=True):
    """Feed a random stream to a peeler; vertices appear over time. Yields after every batch."""
    src, dst, w = gen_graph(rng, n_final, m, weights, loops)
    # relabel in order of first appearance so that new vertices are always n..n+n_new-1
    seen, flat = {}, []
    for x in np.stack([src, dst], 1).ravel():
        seen.setdefault(int(x), len(seen))
        flat.append(seen[int(x)])
    ids = np.array(flat, dtype=np.int64).reshape(-1, 2)
    src, dst = ids[:, 0], ids[:, 1]
    p = make()
    a = np.zeros(len(seen))
    n_seen = 0
    for lo in range(0, m, batch):
        hi = min(m, lo + batch)
        n_now = int(max(src[lo:hi].max(), dst[lo:hi].max())) + 1 if hi > lo else n_seen
        n_now = max(n_now, n_seen)
        n_new = n_now - n_seen
        new_a = rng.uniform(0, 1.5, n_new) * (rng.random(n_new) < 0.3) if vw and n_new else None
        if new_a is not None:
            a[n_seen:n_now] += new_a
        vw_idx = vw_val = None
        if vw and n_now and rng.random() < 0.5:
            vw_idx = rng.integers(0, n_now, int(rng.integers(1, 4)))
            vw_val = rng.uniform(0.1, 2.0, vw_idx.size)
            np.add.at(a, vw_idx, vw_val)
        stats = p.apply(src[lo:hi], dst[lo:hi], w[lo:hi], n_new=n_new, new_a=new_a, vw_idx=vw_idx, vw_val=vw_val)
        n_seen = n_now
        yield p, n_seen, src[:hi], dst[:hi], w[:hi], a[:n_seen].copy(), stats


@pytest.mark.parametrize("cls", [RefIncPeeler, IncPeeler])
@pytest.mark.parametrize("weights", ["float", "unit"])
def test_incremental_sequence_stays_valid(cls, weights):
    rng = np.random.default_rng(11)
    for trial in range(30):
        n = int(rng.integers(2, 70))
        m = int(rng.integers(1, 300))
        batch = int(rng.integers(1, 40))
        for p, n_seen, s, d, w, a, _ in replay(cls, rng, n, m, weights, batch):
            assert p.n == n_seen
            order, delta = p.order(), p.delta()
            assert is_valid_peeling(n_seen, s, d, w, a, order, delta)
            assert np.array_equal(p.position()[order], np.arange(n_seen))
            assert np.allclose(p.vertex_weight(), a + np.bincount(s[s == d], weights=w[s == d], minlength=n_seen))
            if weights == "float":
                # tie-free weights: every valid sequence gives the density of a fresh static peel
                assert p.densest()[1] == pytest.approx(static_peel(n_seen, s, d, w, a).best_density, rel=1e-9)


def test_fast_and_reference_agree_on_random_streams():
    rng = np.random.default_rng(5)
    for trial in range(15):
        seed = int(rng.integers(1 << 30))
        runs = []
        for cls in (RefIncPeeler, IncPeeler):
            r = np.random.default_rng(seed)
            runs.append([(p.order().copy(), p.delta().copy()) for p, *_ in replay(cls, r, 50, 250, "float", 17)])
        for (o1, d1), (o2, d2) in zip(*runs):
            # the two implementations may order tied vertices differently (the last two vertices
            # of a sequence often tie), so compare the removal weights and where the orders differ
            assert np.allclose(d1, d2, rtol=1e-9, atol=1e-12)
            diff = o1 != o2
            assert np.allclose(d1[diff], d2[diff], rtol=1e-9, atol=1e-12)
            assert sorted(o1[diff].tolist()) == sorted(o2[diff].tolist())


@pytest.mark.parametrize("shape", ["star", "clique_in_noise", "path", "isolated"])
def test_special_shapes(shape):
    rng = np.random.default_rng(2)
    if shape == "star":
        src = np.zeros(300, dtype=np.int64); dst = np.arange(1, 301); n = 301
    elif shape == "clique_in_noise":
        cl = np.array([(i, j) for i in range(15) for j in range(i + 1, 15)])
        noise = rng.integers(15, 400, size=(500, 2))
        e = np.concatenate([noise[noise[:, 0] != noise[:, 1]], cl]); e = e[rng.permutation(len(e))]
        src, dst, n = e[:, 0], e[:, 1], 400
    elif shape == "path":
        src = np.arange(0, 200); dst = np.arange(1, 201); n = 201
    else:
        src = np.array([5, 7], dtype=np.int64); dst = np.array([6, 8], dtype=np.int64); n = 30
    w = np.ones(len(src))
    for cls in (RefIncPeeler, IncPeeler):
        p = cls()
        p.apply(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), n_new=n)
        for lo in range(0, len(src), 37):
            p.apply(src[lo:lo + 37], dst[lo:lo + 37], w[lo:lo + 37])
            hi = min(len(src), lo + 37)
            assert is_valid_peeling(n, src[:hi], dst[:hi], w[:hi], None, p.order(), p.delta())
        p.apply(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))          # empty batch
        assert is_valid_peeling(n, src, dst, w, None, p.order(), p.delta())
        if shape == "clique_in_noise":
            start, dens = p.densest()
            assert dens == pytest.approx(7.0)
            assert set(p.order()[start:].tolist()) == set(range(15))


@settings(max_examples=60, deadline=None)
@given(st.integers(2, 12), st.lists(st.tuples(st.integers(0, 11), st.integers(0, 11), st.sampled_from([1.0, 2.0, 0.5])),
                                    min_size=1, max_size=60), st.integers(1, 9))
def test_incremental_validity_property(n, edges, batch):
    e = np.array([(s % n, d % n) for s, d, _ in edges], dtype=np.int64)
    w = np.array([x for _, _, x in edges])
    for cls in (RefIncPeeler, IncPeeler):
        p = cls()
        p.apply(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), n_new=n)
        for lo in range(0, len(e), batch):
            p.apply(e[lo:lo + batch, 0], e[lo:lo + batch, 1], w[lo:lo + batch])
            hi = min(len(e), lo + batch)
            assert is_valid_peeling(n, e[:hi, 0], e[:hi, 1], w[:hi], None, p.order(), p.delta())


def test_persistent_state_can_be_reopened(tmp_path):
    rng = np.random.default_rng(9)
    src, dst, w = gen_graph(rng, 500, 4000, "float", loops=0.0)
    mem = IncPeeler()
    disk = IncPeeler(store_dir=str(tmp_path / "s"), vertex_capacity=8, edge_capacity=8)   # forces growth
    for p in (mem, disk):
        p.apply(np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), n_new=500)
    for lo in range(0, 2000, 250):
        for p in (mem, disk):
            p.apply(src[lo:lo + 250], dst[lo:lo + 250], w[lo:lo + 250])
    disk.flush()
    del disk
    again = IncPeeler.open(str(tmp_path / "s"))
    assert again.n == 500 and again.m == 2000 and again.version == mem.version
    assert np.array_equal(again.order(), mem.order())
    for lo in range(2000, 3000, 250):
        for p in (mem, again):
            p.apply(src[lo:lo + 250], dst[lo:lo + 250], w[lo:lo + 250])
    again.flush()
    # a different process continues from the files
    code = (
        "import numpy as np, sys\n"
        "from dspade.core import IncPeeler\n"
        "p = IncPeeler.open(sys.argv[1])\n"
        "d = np.load(sys.argv[2])\n"
        "p.apply(d['s'], d['d'], d['w']); p.flush()\n"
    )
    np.savez(tmp_path / "rest.npz", s=src[3000:], d=dst[3000:], w=w[3000:])
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "s"), str(tmp_path / "rest.npz")], check=True)
    mem.apply(src[3000:], dst[3000:], w[3000:])
    final = IncPeeler.open(str(tmp_path / "s"))
    assert np.array_equal(final.order(), mem.order())
    assert np.allclose(final.delta(), mem.delta())
    assert is_valid_peeling(500, src, dst, w, None, final.order(), final.delta())
    with pytest.raises(FileExistsError):
        IncPeeler(store_dir=str(tmp_path / "s"))


def test_update_is_local():
    """On a payment-like graph one new transaction touches a small part of the sequence, and the
    untouched part is not visited at all (the work is not proportional to the graph)."""
    from dspade.data import make_upi
    st_ = make_upi(n_users=40_000, n_merchants=2_000, n_tx=400_000, n_rings=4, seed=1)
    n = st_.n_nodes
    p = IncPeeler()
    p.apply(st_.src, st_.dst, st_.w, n_new=n)
    rng = np.random.default_rng(4)
    scanned = []
    for _ in range(200):
        u, v = int(rng.integers(0, 40_000)), int(rng.integers(40_000, n))      # a user pays a merchant
        scanned.append(p.apply(np.array([u]), np.array([v]), np.array([float(rng.uniform(1, 9))]))["scanned"])
    assert np.median(scanned) < n // 10
    assert min(scanned) < n // 100
    assert is_valid_peeling(n, *_accumulated(p), None, p.order(), p.delta())


def _accumulated(p):
    """Edge list stored in a peeler (each undirected edge once)."""
    src, dst, w = [], [], []
    for v in range(p.n):
        ids, ws = p.neighbors(v)
        keep = ids > v
        src.append(np.full(int(keep.sum()), v)); dst.append(ids[keep]); w.append(ws[keep])
    return np.concatenate(src), np.concatenate(dst), np.concatenate(w)


def test_neighbors_and_errors():
    p = IncPeeler()
    p.apply(np.array([0, 0, 1]), np.array([1, 2, 2]), np.array([1.0, 2.0, 3.0]), n_new=3)
    ids, ws = p.neighbors(0)
    assert sorted(zip(ids.tolist(), ws.tolist())) == [(1, 1.0), (2, 2.0)]
    with pytest.raises(IndexError):
        p.apply(np.array([0]), np.array([9]), np.array([1.0]))
    with pytest.raises(IndexError):
        p.neighbors(7)
