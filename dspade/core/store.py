"""Growable named numpy arrays that live either in RAM or in ``np.memmap`` files.

The incremental peeler and the partition workers keep their state here.
With a directory, the arrays are updated in place on disk, so a Spark task in another Python
process can re-attach to the state without loading or pickling it.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


class ArrayStore:
    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path is not None else None
        self._arrs: dict[str, np.ndarray] = {}
        self._spec: dict[str, dict] = {}
        self.meta: dict = {}
        if self.path is not None:
            self.path.mkdir(parents=True, exist_ok=True)
            mf = self.path / "meta.json"
            if mf.exists():
                saved = json.loads(mf.read_text())
                self.meta = saved.get("meta", {})
                self._spec = saved.get("arrays", {})

    def exists(self) -> bool:
        return bool(self._spec) or bool(self.meta)

    def _file(self, name: str, gen: int) -> Path:
        return self.path / f"{name}.{gen}.bin"

    def _attach(self, name: str) -> np.ndarray:
        spec = self._spec[name]
        arr = np.memmap(self._file(name, spec["gen"]), dtype=spec["dtype"], mode="r+", shape=(spec["capacity"],))
        self._arrs[name] = arr
        return arr

    def array(self, name: str, dtype, min_capacity: int = 0, fill=0) -> np.ndarray:
        """Return array ``name`` with capacity >= ``min_capacity`` (grown by doubling, content kept)."""
        dtype = np.dtype(dtype)
        arr = self._arrs.get(name)
        if arr is None and name in self._spec:
            arr = self._attach(name)
        cap = 0 if arr is None else arr.shape[0]
        if arr is not None and cap >= min_capacity:
            return arr
        new_cap = max(64, cap)
        while new_cap < min_capacity:
            new_cap *= 2
        if self.path is None:
            new = np.full(new_cap, fill, dtype=dtype)
        else:
            gen = self._spec[name]["gen"] + 1 if name in self._spec else 0
            new = np.memmap(self._file(name, gen), dtype=dtype, mode="w+", shape=(new_cap,))
            if fill != 0:
                new[cap:] = fill
        if arr is not None:
            new[:cap] = arr[:cap]
            if self.path is not None and fill != 0:
                new[cap:] = fill
        self._arrs[name] = new
        if self.path is not None:
            old_gen = self._spec[name]["gen"] if name in self._spec else None
            self._spec[name] = {"dtype": dtype.str, "capacity": int(new_cap), "gen": gen}
            self.flush()
            if old_gen is not None:
                del arr
                try:
                    self._file(name, old_gen).unlink()
                except OSError:
                    pass
        return new

    def flush(self) -> None:
        if self.path is None:
            return
        for arr in self._arrs.values():
            if isinstance(arr, np.memmap):
                arr.flush()
        tmp = self.path / "meta.json.tmp"
        tmp.write_text(json.dumps({"meta": self.meta, "arrays": self._spec}))
        os.replace(tmp, self.path / "meta.json")
