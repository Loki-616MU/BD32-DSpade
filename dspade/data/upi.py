"""Synthetic UPI-like payment stream generator with injected fraud rings."""

from __future__ import annotations

from typing import Any

import numpy as np

from dspade.data.stream import EdgeStream, compute_weights


def _build_cdf(weights: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(weights, dtype=np.float64)
    total = cdf[-1]
    if total <= 0.0 or not np.isfinite(total):
        raise ValueError("Sampling weights must sum to a finite positive number")
    cdf /= total
    cdf[-1] = 1.0
    return cdf


def _diurnal_cdf(n_days: int, steps_per_day: int) -> np.ndarray:
    """Smooth diurnal activity distribution peaking in the afternoon/evening."""
    total_steps = n_days * steps_per_day
    steps = np.arange(total_steps, dtype=np.float64)
    hour_of_day = (steps % steps_per_day) * (24.0 / steps_per_day)
    # Trough near 03:00 (0.25), peak near 15:00 (1.0)
    wave = 0.5 * (1.0 - np.cos(2.0 * np.pi * (hour_of_day - 3.0) / 24.0))
    activity = 0.25 + 0.75 * np.power(wave, 1.5)
    return _build_cdf(activity)


def make_upi(
    n_users: int = 100_000,
    n_merchants: int = 5_000,
    n_tx: int = 1_000_000,
    n_rings: int = 10,
    ring_size: int = 30,
    p2m_frac: float = 0.65,
    n_days: int = 7,
    steps_per_day: int = 24,
    user_activity_sigma: float = 1.1,
    merchant_zipf_a: float = 1.2,
    p2m_amount_mu: float = 5.4,
    p2m_amount_sigma: float = 1.1,
    p2p_amount_mu: float = 6.9,
    p2p_amount_sigma: float = 1.2,
    ring_edge_prob: float = 0.35,
    ring_tx_per_pair: int = 3,
    ring_window: int = 6,
    ring_start: int | None = None,
    ring_amount_mu: float = 9.2,
    ring_amount_sigma: float = 0.6,
    ring_camouflage_tx: int = 2,
    weight: str = "log_amount",
    seed: int = 0,
) -> EdgeStream:
    """Generate a synthetic UPI-like payment stream with injected fraud rings.

    Nodes are partitioned into users ``[0, n_users)`` and merchants
    ``[n_users, n_users + n_merchants)``. Background traffic mixes person-to-merchant
    (P2M) and person-to-person (P2P) payments with heavy-tailed user activity,
    Zipf-distributed merchant popularity, lognormal rupee-scale amounts, and a
    diurnal activity curve. Fraud rings are disjoint groups of user (mule) accounts
    that transact densely among themselves inside a short time window, optionally
    sending camouflage payments to popular merchants.

    Parameters
    ----------
    n_users : int
        Number of user accounts (default 100,000).
    n_merchants : int
        Number of merchant accounts (default 5,000).
    n_tx : int
        Number of background (legitimate) transactions (default 1,000,000).
    n_rings : int
        Number of disjoint fraud rings to inject (default 10).
    ring_size : int
        Number of mule accounts per fraud ring (default 30).
    p2m_frac : float
        Fraction of background transactions that are user-to-merchant (P2M);
        the remainder are user-to-user (P2P).
    n_days : int
        Number of simulated days.
    steps_per_day : int
        Integer time steps per day (e.g. 24 for hourly, 1440 for per-minute).
    user_activity_sigma : float
        Log-normal sigma controlling skew in user transaction activity.
    merchant_zipf_a : float
        Zipf exponent ``a > 0`` controlling merchant popularity skew
        (weight proportional to ``rank ** (-a)``).
    p2m_amount_mu, p2m_amount_sigma : float
        Log-normal parameters for P2M rupee amounts
        (defaults: median ``exp(5.4) ~ 221`` INR).
    p2p_amount_mu, p2p_amount_sigma : float
        Log-normal parameters for P2P rupee amounts
        (defaults: median ``exp(6.9) ~ 992`` INR).
    ring_edge_prob : float
        Probability that an unordered pair of members inside a ring interacts.
    ring_tx_per_pair : int
        Number of transactions generated per active ring pair.
    ring_window : int
        Length (in time steps) of each ring's burst window.
    ring_start : int or None
        Fixed start time step for all rings. If ``None``, each ring starts at a
        uniformly sampled step in ``[0, max(0, total_steps - ring_window)]``.
    ring_amount_mu, ring_amount_sigma : float
        Log-normal parameters for ring-internal rupee amounts
        (defaults: median ``exp(9.2) ~ 9,897`` INR).
    ring_camouflage_tx : int
        Number of camouflage payments each ring member sends to popular merchants
        (labeled ``0``).
    weight : {"unit", "amount", "log_amount"}
        Edge weight transformation rule (matches ``load_paysim``).
    seed : int
        Random seed for full reproducibility.

    Notes
    -----
    All ring accounts receive ``node_label = 1``; all other accounts receive ``0``.
    Only ring-internal injected transactions receive ``edge_label = 1``; background
    and camouflage transactions receive ``edge_label = 0``. Thus every
    ``edge_label == 1`` edge is guaranteed to connect two members of the same ring.
    """
    if n_users < 0 or n_merchants < 0 or n_tx < 0:
        raise ValueError("n_users, n_merchants, and n_tx must be >= 0")
    if n_rings < 0 or ring_size < 0:
        raise ValueError("n_rings and ring_size must be >= 0")
    if n_rings * ring_size > n_users:
        raise ValueError(
            f"Cannot place {n_rings} disjoint rings of size {ring_size} "
            f"in {n_users} users"
        )
    if not (0.0 <= p2m_frac <= 1.0):
        raise ValueError(f"p2m_frac must be in [0, 1], got {p2m_frac}")
    if p2m_frac > 0.0 and n_tx > 0 and n_merchants == 0:
        raise ValueError("p2m_frac > 0 requires n_merchants > 0")
    if p2m_frac < 1.0 and n_tx > 0 and n_users < 2:
        raise ValueError("P2P background transactions require n_users >= 2")
    if n_days < 1 or steps_per_day < 1:
        raise ValueError("n_days and steps_per_day must be >= 1")
    if not (0.0 <= ring_edge_prob <= 1.0):
        raise ValueError(f"ring_edge_prob must be in [0, 1], got {ring_edge_prob}")
    if ring_tx_per_pair < 0 or ring_camouflage_tx < 0:
        raise ValueError("ring_tx_per_pair and ring_camouflage_tx must be >= 0")
    if ring_window < 1:
        raise ValueError(f"ring_window must be >= 1, got {ring_window}")
    if weight not in ("unit", "amount", "log_amount"):
        raise ValueError(
            f"Unsupported weight mode {weight!r}; expected 'unit', 'amount', or 'log_amount'"
        )

    total_steps = n_days * steps_per_day
    if ring_start is not None and not (0 <= ring_start < total_steps):
        raise ValueError(
            f"ring_start must be in [0, {total_steps}), got {ring_start}"
        )

    rng = np.random.default_rng(seed)
    n_nodes = n_users + n_merchants

    # Heavy-tailed user activity and Zipf merchant popularity
    user_cdf = (
        _build_cdf(rng.lognormal(0.0, user_activity_sigma, size=n_users))
        if n_users > 0
        else None
    )
    merchant_cdf = (
        _build_cdf(
            1.0
            / np.power(
                np.arange(1, n_merchants + 1, dtype=np.float64), merchant_zipf_a
            )
        )
        if n_merchants > 0
        else None
    )
    time_cdf = _diurnal_cdf(n_days, steps_per_day)

    src_parts: list[np.ndarray] = []
    dst_parts: list[np.ndarray] = []
    amt_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    # 1. Background traffic (fully vectorized)
    n_p2m = int(rng.binomial(n_tx, p2m_frac)) if n_tx > 0 else 0
    n_p2p = n_tx - n_p2m

    if n_p2m > 0:
        assert user_cdf is not None and merchant_cdf is not None
        p2m_src = np.searchsorted(user_cdf, rng.random(n_p2m)).astype(np.int64)
        p2m_dst = (
            n_users + np.searchsorted(merchant_cdf, rng.random(n_p2m)).astype(np.int64)
        )
        p2m_amt = np.maximum(
            rng.lognormal(p2m_amount_mu, p2m_amount_sigma, size=n_p2m), 1.0
        )
        p2m_t = np.searchsorted(time_cdf, rng.random(n_p2m)).astype(np.int64)
        src_parts.append(p2m_src)
        dst_parts.append(p2m_dst)
        amt_parts.append(p2m_amt)
        t_parts.append(p2m_t)
        y_parts.append(np.zeros(n_p2m, dtype=np.int8))

    if n_p2p > 0:
        assert user_cdf is not None
        p2p_src = np.searchsorted(user_cdf, rng.random(n_p2p)).astype(np.int64)
        p2p_dst = np.searchsorted(user_cdf, rng.random(n_p2p)).astype(np.int64)
        self_mask = p2p_dst == p2p_src
        if np.any(self_mask):
            n_self = int(np.count_nonzero(self_mask))
            shifts = rng.integers(1, n_users, size=n_self, dtype=np.int64)
            p2p_dst[self_mask] = (p2p_src[self_mask] + shifts) % n_users
        p2p_amt = np.maximum(
            rng.lognormal(p2p_amount_mu, p2p_amount_sigma, size=n_p2p), 1.0
        )
        p2p_t = np.searchsorted(time_cdf, rng.random(n_p2p)).astype(np.int64)
        src_parts.append(p2p_src)
        dst_parts.append(p2p_dst)
        amt_parts.append(p2p_amt)
        t_parts.append(p2p_t)
        y_parts.append(np.zeros(n_p2p, dtype=np.int8))

    # 2. Fraud rings + optional merchant camouflage
    node_label = np.zeros(n_nodes, dtype=np.int8)
    rings: list[np.ndarray] = []
    ring_windows: list[tuple[int, int]] = []
    n_ring_tx = 0
    n_camo_tx = 0

    if n_rings > 0 and ring_size > 0:
        selected = rng.choice(n_users, size=n_rings * ring_size, replace=False).astype(
            np.int64
        )
        node_label[selected] = 1
        max_start = max(0, total_steps - ring_window)
        ii, jj = np.triu_indices(ring_size, k=1)

        for r in range(n_rings):
            members = np.sort(selected[r * ring_size : (r + 1) * ring_size])
            rings.append(members)
            start = (
                int(ring_start)
                if ring_start is not None
                else int(rng.integers(0, max_start + 1))
            )
            end = min(start + ring_window, total_steps)
            ring_windows.append((start, end))

            if ring_size >= 2 and ring_edge_prob > 0.0 and ring_tx_per_pair > 0:
                active = rng.random(len(ii)) < ring_edge_prob
                if np.any(active):
                    u_pair = np.repeat(members[ii[active]], ring_tx_per_pair)
                    v_pair = np.repeat(members[jj[active]], ring_tx_per_pair)
                    flip = rng.random(u_pair.size) < 0.5
                    r_src = np.where(flip, v_pair, u_pair).astype(np.int64)
                    r_dst = np.where(flip, u_pair, v_pair).astype(np.int64)
                    r_t = rng.integers(start, end, size=r_src.size, dtype=np.int64)
                    r_amt = np.maximum(
                        rng.lognormal(
                            ring_amount_mu, ring_amount_sigma, size=r_src.size
                        ),
                        1.0,
                    )
                    src_parts.append(r_src)
                    dst_parts.append(r_dst)
                    amt_parts.append(r_amt)
                    t_parts.append(r_t)
                    y_parts.append(np.ones(r_src.size, dtype=np.int8))
                    n_ring_tx += int(r_src.size)

            if ring_camouflage_tx > 0 and merchant_cdf is not None:
                c_src = np.repeat(members, ring_camouflage_tx).astype(np.int64)
                c_dst = n_users + np.searchsorted(
                    merchant_cdf, rng.random(c_src.size)
                ).astype(np.int64)
                c_t = rng.integers(start, end, size=c_src.size, dtype=np.int64)
                c_amt = np.maximum(
                    rng.lognormal(p2m_amount_mu, p2m_amount_sigma, size=c_src.size),
                    1.0,
                )
                src_parts.append(c_src)
                dst_parts.append(c_dst)
                amt_parts.append(c_amt)
                t_parts.append(c_t)
                y_parts.append(np.zeros(c_src.size, dtype=np.int8))
                n_camo_tx += int(c_src.size)

    if src_parts:
        src = np.concatenate(src_parts)
        dst = np.concatenate(dst_parts)
        amount = np.concatenate(amt_parts)
        t = np.concatenate(t_parts)
        edge_label = np.concatenate(y_parts)

        order = np.argsort(t, kind="stable")
        src = src[order]
        dst = dst[order]
        amount = amount[order]
        t = t[order]
        edge_label = edge_label[order]
        w, keep = compute_weights(amount, weight)
        if not np.all(keep):
            src = src[keep]
            dst = dst[keep]
            t = t[keep]
            edge_label = edge_label[keep]
    else:
        src = np.empty(0, dtype=np.int64)
        dst = np.empty(0, dtype=np.int64)
        w = np.empty(0, dtype=np.float64)
        t = np.empty(0, dtype=np.int64)
        edge_label = np.empty(0, dtype=np.int8)

    meta: dict[str, Any] = {
        "n_users": int(n_users),
        "n_merchants": int(n_merchants),
        "n_tx": int(n_tx),
        "n_p2m": int(n_p2m),
        "n_p2p": int(n_p2p),
        "n_rings": int(n_rings),
        "ring_size": int(ring_size),
        "p2m_frac": float(p2m_frac),
        "n_days": int(n_days),
        "steps_per_day": int(steps_per_day),
        "user_activity_sigma": float(user_activity_sigma),
        "merchant_zipf_a": float(merchant_zipf_a),
        "p2m_amount_mu": float(p2m_amount_mu),
        "p2m_amount_sigma": float(p2m_amount_sigma),
        "p2p_amount_mu": float(p2p_amount_mu),
        "p2p_amount_sigma": float(p2p_amount_sigma),
        "ring_edge_prob": float(ring_edge_prob),
        "ring_tx_per_pair": int(ring_tx_per_pair),
        "ring_window": int(ring_window),
        "ring_start": ring_start,
        "ring_amount_mu": float(ring_amount_mu),
        "ring_amount_sigma": float(ring_amount_sigma),
        "ring_camouflage_tx": int(ring_camouflage_tx),
        "weight": weight,
        "seed": int(seed),
        "n_ring_tx": int(n_ring_tx),
        "n_camouflage_tx": int(n_camo_tx),
        "rings": rings,
        "ring_windows": ring_windows,
    }

    return EdgeStream(
        name="upi",
        n_nodes=n_nodes,
        src=src,
        dst=dst,
        w=w,
        t=t,
        edge_label=edge_label,
        node_label=node_label,
        node_x=None,
        meta=meta,
    )
