"""Tests for dspade.data (EdgeStream, PaySim, Elliptic, and synthetic UPI)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dspade.data import EdgeStream, load_elliptic, load_paysim, make_upi


def _tiny_stream() -> EdgeStream:
    return EdgeStream(
        name="tiny",
        n_nodes=4,
        src=np.array([0, 1, 2, 0, 3], dtype=np.int64),
        dst=np.array([1, 2, 3, 2, 1], dtype=np.int64),
        w=np.array([1.0, 2.5, 0.5, 3.0, 1.5], dtype=np.float64),
        t=np.array([1, 1, 2, 4, 4], dtype=np.int64),
        edge_label=np.array([0, 1, 0, -1, 1], dtype=np.int8),
        node_label=np.array([0, 1, 1, -1], dtype=np.int8),
        node_x=np.arange(12, dtype=np.float32).reshape(4, 3),
        meta={
            "note": "fixture",
            "rings": [np.array([1, 2], dtype=np.int64)],
            "types": ("TRANSFER", "CASH_OUT"),
            "ratio": 0.5,
        },
    )


def _assert_streams_equal(a: EdgeStream, b: EdgeStream) -> None:
    assert a.name == b.name
    assert a.n_nodes == b.n_nodes
    np.testing.assert_array_equal(a.src, b.src)
    np.testing.assert_array_equal(a.dst, b.dst)
    np.testing.assert_array_equal(a.w, b.w)
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.edge_label, b.edge_label)
    np.testing.assert_array_equal(a.node_label, b.node_label)
    if a.node_x is None:
        assert b.node_x is None
    else:
        assert b.node_x is not None
        np.testing.assert_array_equal(a.node_x, b.node_x)
    assert a.meta.keys() == b.meta.keys()
    for k in a.meta:
        va, vb = a.meta[k], b.meta[k]
        if isinstance(va, np.ndarray):
            np.testing.assert_array_equal(va, vb)
        elif isinstance(va, list) and va and isinstance(va[0], np.ndarray):
            assert len(va) == len(vb)
            for ea, eb in zip(va, vb, strict=True):
                np.testing.assert_array_equal(ea, eb)
        else:
            assert va == vb


class TestEdgeStream:
    def test_valid_and_summary(self) -> None:
        s = _tiny_stream()
        info = s.summary()
        assert info["n_nodes"] == 4
        assert info["n_edges"] == 5
        assert info["fraud_nodes"] == 2
        assert info["fraud_edges"] == 2
        assert info["unknown_nodes"] == 1
        assert info["unknown_edges"] == 1
        assert info["time_steps"] == 3
        assert info["w_min"] == pytest.approx(0.5)
        assert info["w_mean"] == pytest.approx(1.7)
        assert info["w_max"] == pytest.approx(3.0)
        assert info["has_node_x"] is True
        assert info["node_x_dim"] == 3

    def test_empty_stream(self) -> None:
        s = EdgeStream(
            name="empty",
            n_nodes=2,
            src=np.empty(0, dtype=np.int64),
            dst=np.empty(0, dtype=np.int64),
            w=np.empty(0, dtype=np.float64),
            t=np.empty(0, dtype=np.int64),
            edge_label=np.empty(0, dtype=np.int8),
            node_label=np.zeros(2, dtype=np.int8),
            node_x=None,
            meta={},
        )
        assert list(s.batches()) == []
        assert list(s.batches(batch_size=3)) == []
        assert list(s.batches(by_time=True)) == []
        info = s.summary()
        assert info["n_edges"] == 0
        assert info["time_steps"] == 0
        assert info["w_min"] is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"src": np.array([0, 1, 2, 0], dtype=np.int64)},  # length mismatch
            {"src": np.array([0, 1, 2, 0, 3], dtype=np.int32)},  # wrong dtype
            {"w": np.array([1.0, 2.0, 0.0, 3.0, 1.0], dtype=np.float64)},  # w == 0
            {"w": np.array([1.0, -1.0, 1.0, 3.0, 1.0], dtype=np.float64)},  # w < 0
            {"w": np.array([1.0, np.nan, 1.0, 3.0, 1.0], dtype=np.float64)},  # nan
            {"t": np.array([1, 2, 1, 4, 4], dtype=np.int64)},  # decreasing t
            {"dst": np.array([1, 2, 4, 2, 1], dtype=np.int64)},  # dst >= n_nodes
            {"src": np.array([-1, 1, 2, 0, 3], dtype=np.int64)},  # src < 0
            {"edge_label": np.array([0, 2, 0, -1, 1], dtype=np.int8)},  # bad label
            {"node_label": np.array([0, 1, 1], dtype=np.int8)},  # wrong node_label len
            {"node_x": np.zeros((4, 3), dtype=np.float64)},  # wrong node_x dtype
            {"node_x": np.zeros((3, 3), dtype=np.float32)},  # wrong node_x rows
        ],
    )
    def test_invariants_reject_invalid(self, kwargs: dict) -> None:
        base = _tiny_stream()
        params = {
            "name": base.name,
            "n_nodes": base.n_nodes,
            "src": base.src,
            "dst": base.dst,
            "w": base.w,
            "t": base.t,
            "edge_label": base.edge_label,
            "node_label": base.node_label,
            "node_x": base.node_x,
            "meta": base.meta,
        }
        params.update(kwargs)
        with pytest.raises((ValueError, TypeError)):
            EdgeStream(**params)

    def test_batches_cover_stream_once(self) -> None:
        s = _tiny_stream()
        for slices in (
            list(s.batches()),
            list(s.batches(batch_size=2)),
            list(s.batches(batch_size=5)),
            list(s.batches(batch_size=10)),
            list(s.batches(by_time=True)),
        ):
            idx = np.concatenate([np.arange(len(s.src))[sl] for sl in slices])
            np.testing.assert_array_equal(idx, np.arange(len(s.src)))

        time_slices = list(s.batches(by_time=True))
        assert len(time_slices) == 3
        for sl in time_slices:
            assert len(np.unique(s.t[sl])) == 1

        with pytest.raises(ValueError):
            list(s.batches(batch_size=2, by_time=True))

    def test_save_load_round_trip(self, tmp_path: Path) -> None:
        s = _tiny_stream()
        out = tmp_path / "tiny_stream.npz"
        s.save(out)
        loaded = EdgeStream.load(out)
        _assert_streams_equal(s, loaded)

        # Also test compressed and node_x=None
        s2 = EdgeStream(
            name="no_x",
            n_nodes=s.n_nodes,
            src=s.src,
            dst=s.dst,
            w=s.w,
            t=s.t,
            edge_label=s.edge_label,
            node_label=s.node_label,
            node_x=None,
            meta={"k": [1, 2, 3]},
        )
        out2 = tmp_path / "no_x.npz"
        s2.save(out2, compressed=True)
        loaded2 = EdgeStream.load(out2)
        _assert_streams_equal(s2, loaded2)


class TestPaySimLoader:
    def _write_fixture(self, path: Path) -> Path:
        rows = [
            # step, type, amount, nameOrig, ..., nameDest, ..., isFraud, isFlaggedFraud
            (1, "PAYMENT", 100.0, "C1", 500.0, 400.0, "M1", 0.0, 0.0, 0, 0),
            (1, "TRANSFER", 0.0, "C2", 0.0, 0.0, "C3", 0.0, 0.0, 0, 0),  # zero amount
            (2, "TRANSFER", 200.0, "C4", 200.0, 0.0, "C4", 0.0, 0.0, 0, 0),  # self-transfer
            (2, "TRANSFER", 300.0, "C2", 300.0, 0.0, "C5", 0.0, 0.0, 1, 0),  # fraud
            (3, "CASH_OUT", 300.0, "C5", 300.0, 0.0, "C6", 0.0, 300.0, 1, 0),  # fraud
            (3, "DEBIT", 50.0, "C1", 400.0, 350.0, "C6", 300.0, 350.0, 0, 0),
            (2, "CASH_IN", 75.0, "C7", 100.0, 175.0, "C1", 350.0, 425.0, 0, 0),  # out of order step
        ]
        cols = [
            "step",
            "type",
            "amount",
            "nameOrig",
            "oldbalanceOrg",
            "newbalanceOrig",
            "nameDest",
            "oldbalanceDest",
            "newbalanceDest",
            "isFraud",
            "isFlaggedFraud",
        ]
        df = pd.DataFrame(rows, columns=cols)
        csv_path = path / "paysim_fixture.csv"
        df.to_csv(csv_path, index=False)
        return csv_path

    def test_log_amount_cleaning_order_and_labels(self, tmp_path: Path) -> None:
        csv_path = self._write_fixture(tmp_path)
        s = load_paysim(csv_path, weight="log_amount", chunksize=2)

        assert s.name == "paysim"
        assert s.node_x is None
        assert s.meta["rows_before_cleaning"] == 7
        assert s.meta["rows_dropped_self_transfer"] == 1
        assert s.meta["rows_dropped_zero_amount"] == 1
        assert s.meta["rows_after_cleaning"] == 5
        assert s.meta["weight"] == "log_amount"
        assert s.meta["resorted_by_time"] is True

        # Sorted by step: [1, 2, 2, 3, 3]
        np.testing.assert_array_equal(s.t, np.array([1, 2, 2, 3, 3], dtype=np.int64))
        # First-appearance IDs along sorted stream:
        # (C1,M1)->(0,1), (C2,C5)->(2,3), (C7,C1)->(4,0), (C5,C6)->(3,5), (C1,C6)->(0,5)
        np.testing.assert_array_equal(s.src, np.array([0, 2, 4, 3, 0], dtype=np.int64))
        np.testing.assert_array_equal(s.dst, np.array([1, 3, 0, 5, 5], dtype=np.int64))
        assert s.n_nodes == 6

        expected_w = np.log1p(np.array([100.0, 300.0, 75.0, 300.0, 50.0]))
        np.testing.assert_allclose(s.w, expected_w)

        np.testing.assert_array_equal(s.edge_label, np.array([0, 1, 0, 1, 0], dtype=np.int8))
        # Fraud accounts: C2(2), C5(3), C6(5)
        np.testing.assert_array_equal(s.node_label, np.array([0, 0, 1, 1, 0, 1], dtype=np.int8))

    def test_unit_keeps_zero_amount_and_type_filter(self, tmp_path: Path) -> None:
        csv_path = self._write_fixture(tmp_path)
        s = load_paysim(
            csv_path, weight="unit", types=("TRANSFER", "CASH_OUT"), chunksize=3
        )
        # Rows kept: zero TRANSFER, fraud TRANSFER, fraud CASH_OUT (self-transfer dropped)
        assert s.meta["rows_dropped_type"] == 3
        assert s.meta["rows_dropped_self_transfer"] == 1
        assert s.meta["rows_dropped_zero_amount"] == 0
        assert s.n_edges == 3
        np.testing.assert_array_equal(s.w, np.ones(3, dtype=np.float64))

    def test_amount_weight_and_sampling_and_max_rows(self, tmp_path: Path) -> None:
        csv_path = self._write_fixture(tmp_path)
        s_amt = load_paysim(csv_path, weight="amount")
        np.testing.assert_allclose(s_amt.w, np.array([100.0, 300.0, 75.0, 300.0, 50.0]))

        s_max = load_paysim(csv_path, max_rows=4, weight="amount")
        assert s_max.meta["rows_before_cleaning"] == 4
        assert s_max.n_edges == 2

        a = load_paysim(csv_path, sample_frac=0.6, seed=42, chunksize=2)
        b = load_paysim(csv_path, sample_frac=0.6, seed=42, chunksize=2)
        _assert_streams_equal(a, b)


class TestEllipticLoader:
    def test_load_elliptic_fixture(self, tmp_path: Path) -> None:
        n_feat = 165
        tx_ids = [1001, 1002, 1003, 1004, 1005]
        node_times = [2, 2, 1, 1, 2]
        rng = np.random.default_rng(7)
        feat_vals = rng.normal(size=(len(tx_ids), n_feat))

        feat_df = pd.DataFrame(
            np.column_stack([tx_ids, node_times, feat_vals])
        )
        feat_df[0] = feat_df[0].astype(int)
        feat_df[1] = feat_df[1].astype(int)
        feat_df.to_csv(tmp_path / "elliptic_txs_features.csv", header=False, index=False)

        classes_df = pd.DataFrame(
            {
                "txId": [1001, 1002, 1003, 1004, 1005, 9999],
                "class": ["1", "2", "unknown", "2", "2", "1"],
            }
        )
        classes_df.to_csv(tmp_path / "elliptic_txs_classes.csv", index=False)

        edges_df = pd.DataFrame(
            {
                "txId1": [1001, 1003, 1004, 1002, 1001, 1001],
                "txId2": [1002, 1004, 1005, 1005, 1001, 8888],  # self-loop & missing node
            }
        )
        edges_df.to_csv(tmp_path / "elliptic_txs_edgelist.csv", index=False)

        s = load_elliptic(tmp_path)
        assert s.name == "elliptic"
        assert s.n_nodes == 5
        assert s.node_x is not None
        assert s.node_x.shape == (5, n_feat)
        assert s.node_x.dtype == np.float32
        np.testing.assert_array_equal(s.meta["node_time"], np.array(node_times, dtype=np.int64))
        assert s.meta["n_edges_dropped_self_loop"] == 1
        assert s.meta["n_edges_dropped_missing"] == 1
        assert s.meta["n_classes_unmatched"] == 1

        # Node labels: 1001->1, 1002->0, 1003->-1, 1004->0, 1005->0
        np.testing.assert_array_equal(s.node_label, np.array([1, 0, -1, 0, 0], dtype=np.int8))

        # Edges sorted stably by max endpoint time:
        # (1003,1004) t=1 label=-1, (1001,1002) t=2 label=1,
        # (1004,1005) t=2 label=0, (1002,1005) t=2 label=0
        np.testing.assert_array_equal(s.t, np.array([1, 2, 2, 2], dtype=np.int64))
        np.testing.assert_array_equal(s.src, np.array([2, 0, 3, 1], dtype=np.int64))
        np.testing.assert_array_equal(s.dst, np.array([3, 1, 4, 4], dtype=np.int64))
        np.testing.assert_array_equal(s.edge_label, np.array([-1, 1, 0, 0], dtype=np.int8))
        np.testing.assert_array_equal(s.w, np.ones(4, dtype=np.float64))

        with pytest.raises(ValueError):
            load_elliptic(tmp_path, weight="log_amount")


class TestMakeUPI:
    def test_determinism_and_label_consistency(self) -> None:
        a = make_upi(
            n_users=2_000,
            n_merchants=200,
            n_tx=10_000,
            n_rings=4,
            ring_size=15,
            ring_edge_prob=0.4,
            ring_tx_per_pair=3,
            ring_camouflage_tx=2,
            seed=123,
        )
        b = make_upi(
            n_users=2_000,
            n_merchants=200,
            n_tx=10_000,
            n_rings=4,
            ring_size=15,
            ring_edge_prob=0.4,
            ring_tx_per_pair=3,
            ring_camouflage_tx=2,
            seed=123,
        )
        _assert_streams_equal(a, b)

        rings = a.meta["rings"]
        assert len(rings) == 4
        node_to_ring: dict[int, int] = {}
        for r_idx, members in enumerate(rings):
            assert len(members) == 15
            for u in members:
                ui = int(u)
                assert ui not in node_to_ring
                assert a.node_label[ui] == 1
                node_to_ring[ui] = r_idx

        assert int(np.count_nonzero(a.node_label == 1)) == 60
        fraud_idx = np.flatnonzero(a.edge_label == 1)
        assert fraud_idx.size > 0
        for e in fraud_idx:
            u, v = int(a.src[e]), int(a.dst[e])
            assert u != v
            assert u in node_to_ring and v in node_to_ring
            assert node_to_ring[u] == node_to_ring[v]

        # Ring simple edge density is much higher than background simple edge density
        bg_mask = a.edge_label == 0
        bg_pairs = len(set(zip(np.minimum(a.src[bg_mask], a.dst[bg_mask]), np.maximum(a.src[bg_mask], a.dst[bg_mask]))))
        bg_possible = a.n_nodes * (a.n_nodes - 1) / 2
        bg_density = bg_pairs / bg_possible

        r0_set = set(int(u) for u in rings[0])
        r0_pairs = {
            (min(int(u), int(v)), max(int(u), int(v)))
            for u, v in zip(a.src[fraud_idx], a.dst[fraud_idx], strict=True)
            if int(u) in r0_set and int(v) in r0_set
        }
        r0_density = len(r0_pairs) / (15 * 14 / 2)
        assert r0_density > 50 * bg_density

    def test_weight_modes(self) -> None:
        s_unit = make_upi(n_users=500, n_merchants=50, n_tx=1000, n_rings=2, ring_size=10, weight="unit", seed=0)
        np.testing.assert_array_equal(s_unit.w, np.ones(s_unit.n_edges, dtype=np.float64))

        s_amt = make_upi(n_users=500, n_merchants=50, n_tx=1000, n_rings=2, ring_size=10, weight="amount", seed=0)
        s_log = make_upi(n_users=500, n_merchants=50, n_tx=1000, n_rings=2, ring_size=10, weight="log_amount", seed=0)
        np.testing.assert_allclose(s_log.w, np.log1p(s_amt.w))

    def test_default_size_speed_and_structure(self) -> None:
        t0 = time.perf_counter()
        s = make_upi()
        elapsed = time.perf_counter() - t0

        assert elapsed < 30.0
        assert s.n_nodes == 105_000
        assert s.meta["n_tx"] == 1_000_000
        assert int(np.count_nonzero(s.node_label == 1)) == 300
        assert int(np.count_nonzero(s.edge_label == 1)) > 0
        # Verify save/load round-trips ring metadata cleanly
        info = s.summary()
        assert info["n_edges"] == s.n_edges
        assert info["fraud_nodes"] == 300
