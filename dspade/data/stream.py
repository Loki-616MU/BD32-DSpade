"""Common EdgeStream representation, batching, serialization, and summary."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_VALID_LABELS = (-1, 0, 1)
_VALID_WEIGHT_MODES = ("unit", "amount", "log_amount")
_ARRAY_KEYS = ("src", "dst", "w", "t", "edge_label", "node_label")


def compute_weights(amount: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw transaction amounts into positive float64 edge weights.

    Returns ``(weights, keep_mask)``. For ``"amount"`` and ``"log_amount"``,
    non-positive, non-finite, or underflowing rows are masked out.
    """
    if mode not in _VALID_WEIGHT_MODES:
        raise ValueError(
            f"Unsupported weight mode {mode!r}; expected one of {_VALID_WEIGHT_MODES}"
        )
    amt = np.asarray(amount, dtype=np.float64)
    if mode == "unit":
        keep = np.ones(len(amt), dtype=bool)
        w = np.ones(len(amt), dtype=np.float64)
        return w, keep

    keep = np.isfinite(amt) & (amt > 0.0)
    if mode == "amount":
        w = amt[keep].astype(np.float64, copy=False)
    else:  # "log_amount"
        w = np.log1p(amt[keep]).astype(np.float64, copy=False)
        positive = np.isfinite(w) & (w > 0.0)
        if not np.all(positive):
            kept_idx = np.flatnonzero(keep)
            keep[kept_idx[~positive]] = False
            w = w[positive]
    return w, keep


def _encode_meta(meta: dict[str, Any]) -> tuple[str, dict[str, np.ndarray]]:
    """Serialize arbitrary JSON-compatible meta plus numpy arrays for .npz storage."""
    arrays: dict[str, np.ndarray] = {}
    counter = 0

    def _enc(obj: Any) -> Any:
        nonlocal counter
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            key = f"__meta_arr_{counter}"
            counter += 1
            arrays[key] = obj
            return {"__dspade_ndarray__": key}
        if isinstance(obj, Path):
            return {"__dspade_path__": str(obj)}
        if isinstance(obj, tuple):
            return {"__dspade_tuple__": [_enc(v) for v in obj]}
        if isinstance(obj, list):
            return [_enc(v) for v in obj]
        if isinstance(obj, dict):
            return {str(k): _enc(v) for k, v in obj.items()}
        raise TypeError(f"Unsupported value type in EdgeStream.meta: {type(obj).__name__}")

    encoded = _enc(meta)
    return json.dumps(encoded), arrays


def _decode_meta(meta_json: str, archive: Any) -> dict[str, Any]:
    """Reconstruct EdgeStream.meta saved by ``_encode_meta``."""

    def _dec(obj: Any) -> Any:
        if isinstance(obj, dict):
            if "__dspade_ndarray__" in obj and len(obj) == 1:
                return np.array(archive[obj["__dspade_ndarray__"]], copy=True)
            if "__dspade_path__" in obj and len(obj) == 1:
                return obj["__dspade_path__"]
            if "__dspade_tuple__" in obj and len(obj) == 1:
                return tuple(_dec(v) for v in obj["__dspade_tuple__"])
            return {k: _dec(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_dec(v) for v in obj]
        return obj

    result = _dec(json.loads(meta_json))
    if not isinstance(result, dict):
        raise ValueError("Decoded meta is not a dict")
    return result


def _check_labels(arr: np.ndarray, name: str) -> None:
    if arr.size == 0:
        return
    if not np.all((arr == -1) | (arr == 0) | (arr == 1)):
        bad = np.unique(arr[~((arr == -1) | (arr == 0) | (arr == 1))])
        raise ValueError(
            f"{name} values must be in {_VALID_LABELS}; found {bad.tolist()}"
        )


@dataclass
class EdgeStream:
    """Time-ordered stream of weighted directed transactions over dense node ids.

    Contract from ``docs/DESIGN.md`` Section 4.
    """

    name: str
    n_nodes: int
    src: np.ndarray
    dst: np.ndarray
    w: np.ndarray
    t: np.ndarray
    edge_label: np.ndarray
    node_label: np.ndarray
    node_x: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be str, got {type(self.name).__name__}")
        if isinstance(self.n_nodes, bool) or not isinstance(
            self.n_nodes, (int, np.integer)
        ):
            raise TypeError(
                f"n_nodes must be an integer, got {type(self.n_nodes).__name__}"
            )
        self.n_nodes = int(self.n_nodes)
        if self.n_nodes < 0:
            raise ValueError(f"n_nodes must be >= 0, got {self.n_nodes}")

        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")

        expected_dtypes: dict[str, np.dtype] = {
            "src": np.dtype(np.int64),
            "dst": np.dtype(np.int64),
            "w": np.dtype(np.float64),
            "t": np.dtype(np.int64),
            "edge_label": np.dtype(np.int8),
            "node_label": np.dtype(np.int8),
        }
        for attr, expected in expected_dtypes.items():
            arr = getattr(self, attr)
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"{attr} must be a numpy.ndarray, got {type(arr).__name__}"
                )
            if arr.ndim != 1:
                raise ValueError(f"{attr} must be 1D, got shape {arr.shape}")
            if arr.dtype != expected:
                raise TypeError(
                    f"{attr} must have dtype {expected}, got {arr.dtype}"
                )

        m = int(self.src.shape[0])
        for attr in ("dst", "w", "t", "edge_label"):
            length = int(getattr(self, attr).shape[0])
            if length != m:
                raise ValueError(
                    f"Edge array length mismatch: src has {m}, {attr} has {length}"
                )

        if int(self.node_label.shape[0]) != self.n_nodes:
            raise ValueError(
                f"node_label length ({self.node_label.shape[0]}) must equal "
                f"n_nodes ({self.n_nodes})"
            )

        if self.node_x is not None:
            if not isinstance(self.node_x, np.ndarray):
                raise TypeError(
                    f"node_x must be a numpy.ndarray or None, got {type(self.node_x).__name__}"
                )
            if self.node_x.ndim != 2:
                raise ValueError(f"node_x must be 2D, got shape {self.node_x.shape}")
            if self.node_x.dtype != np.dtype(np.float32):
                raise TypeError(
                    f"node_x must have dtype float32, got {self.node_x.dtype}"
                )
            if int(self.node_x.shape[0]) != self.n_nodes:
                raise ValueError(
                    f"node_x row count ({self.node_x.shape[0]}) must equal "
                    f"n_nodes ({self.n_nodes})"
                )

        if m > 0:
            if self.src.min() < 0 or self.src.max() >= self.n_nodes:
                raise ValueError(
                    f"src ids out of bounds [0, {self.n_nodes}): "
                    f"min={int(self.src.min())}, max={int(self.src.max())}"
                )
            if self.dst.min() < 0 or self.dst.max() >= self.n_nodes:
                raise ValueError(
                    f"dst ids out of bounds [0, {self.n_nodes}): "
                    f"min={int(self.dst.min())}, max={int(self.dst.max())}"
                )
            if not np.all(np.isfinite(self.w)):
                raise ValueError("w must contain only finite values")
            if self.w.min() <= 0.0:
                raise ValueError(f"w must be strictly > 0, got min={float(self.w.min())}")
            if m > 1 and np.any(self.t[1:] < self.t[:-1]):
                raise ValueError("t must be non-decreasing")

        _check_labels(self.edge_label, "edge_label")
        _check_labels(self.node_label, "node_label")

    @property
    def n_edges(self) -> int:
        return int(self.src.shape[0])

    def batches(
        self, batch_size: int | None = None, by_time: bool = False
    ) -> Iterator[slice]:
        """Yield contiguous index slices covering the stream exactly once in order.

        If ``by_time=True``, yields one slice per distinct time step ``t``.
        Otherwise splits into fixed-size slices of ``batch_size`` (or one slice
        for the whole stream if ``batch_size is None``).
        """
        if by_time and batch_size is not None:
            raise ValueError("Specify at most one of batch_size or by_time")

        m = self.n_edges
        if m == 0:
            return

        if by_time:
            boundaries = np.flatnonzero(self.t[1:] != self.t[:-1]) + 1
            start = 0
            for end in boundaries:
                end_i = int(end)
                yield slice(start, end_i)
                start = end_i
            yield slice(start, m)
            return

        if batch_size is None:
            yield slice(0, m)
            return

        if isinstance(batch_size, bool) or not isinstance(
            batch_size, (int, np.integer)
        ):
            raise TypeError(
                f"batch_size must be an integer, got {type(batch_size).__name__}"
            )
        step = int(batch_size)
        if step < 1:
            raise ValueError(f"batch_size must be >= 1, got {step}")

        for start in range(0, m, step):
            yield slice(start, min(start + step, m))

    def save(self, path: str | os.PathLike[str], compressed: bool = False) -> Path:
        """Save this stream as a ``.npz`` archive (pickle-free)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta_json, meta_arrays = _encode_meta(self.meta)

        payload: dict[str, Any] = {
            "__name__": np.asarray(self.name),
            "__n_nodes__": np.asarray(self.n_nodes, dtype=np.int64),
            "__meta_json__": np.asarray(meta_json),
            "src": self.src,
            "dst": self.dst,
            "w": self.w,
            "t": self.t,
            "edge_label": self.edge_label,
            "node_label": self.node_label,
        }
        if self.node_x is not None:
            payload["node_x"] = self.node_x
        payload.update(meta_arrays)

        saver = np.savez_compressed if compressed else np.savez
        with open(out_path, "wb") as fh:
            saver(fh, **payload)
        return out_path

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "EdgeStream":
        """Load an ``EdgeStream`` saved by :meth:`save`."""
        in_path = Path(path)
        with np.load(in_path, allow_pickle=False) as archive:
            name = str(archive["__name__"].item())
            n_nodes = int(archive["__n_nodes__"].item())
            meta = _decode_meta(str(archive["__meta_json__"].item()), archive)
            arrays = {k: np.array(archive[k], copy=True) for k in _ARRAY_KEYS}
            node_x = (
                np.array(archive["node_x"], copy=True)
                if "node_x" in archive.files
                else None
            )
        return cls(
            name=name,
            n_nodes=n_nodes,
            src=arrays["src"],
            dst=arrays["dst"],
            w=arrays["w"],
            t=arrays["t"],
            edge_label=arrays["edge_label"],
            node_label=arrays["node_label"],
            node_x=node_x,
            meta=meta,
        )

    def summary(self) -> dict[str, Any]:
        """Return a concise summary dict of graph size, labels, time, and weights."""
        m = self.n_edges
        if m == 0:
            time_steps = 0
            w_min = w_mean = w_max = None
        else:
            time_steps = int(np.count_nonzero(self.t[1:] != self.t[:-1]) + 1)
            w_min = float(self.w.min())
            w_mean = float(self.w.mean())
            w_max = float(self.w.max())

        return {
            "name": self.name,
            "n_nodes": int(self.n_nodes),
            "n_edges": m,
            "fraud_nodes": int(np.count_nonzero(self.node_label == 1)),
            "fraud_edges": int(np.count_nonzero(self.edge_label == 1)),
            "unknown_nodes": int(np.count_nonzero(self.node_label == -1)),
            "unknown_edges": int(np.count_nonzero(self.edge_label == -1)),
            "time_steps": time_steps,
            "w_min": w_min,
            "w_mean": w_mean,
            "w_max": w_max,
            "has_node_x": self.node_x is not None,
            "node_x_dim": int(self.node_x.shape[1]) if self.node_x is not None else 0,
        }
