"""Alert sinks. A dense community above the alert density becomes one alert document."""
from __future__ import annotations

import json
import time
from pathlib import Path


def make_alert_docs(result, stream: str, min_density: float = 0.0, ts: float | None = None) -> list[dict]:
    """Turn a :class:`~dspade.dist.driver.BatchResult` into alert documents (one per community)."""
    ts = time.time() if ts is None else ts
    docs = []
    for rank, com in enumerate(result.communities):
        if com["density"] < min_density or len(com["vertices"]) < 2:
            continue
        docs.append({
            "_id": f"{stream}:{result.batch_id}:{rank}",
            "stream": stream, "batch_id": int(result.batch_id), "rank": rank, "ts": ts,
            "density": float(com["density"]), "size": int(len(com["vertices"])),
            "accounts": [int(v) for v in com["vertices"]],
            "certified_ratio": float(result.ratio), "upper_bound": float(result.ub),
            "covered": bool(result.covered), "source": result.source if rank == 0 else "coordinator",
        })
    return docs


class JsonlAlertSink:
    """Append-only file sink (used where no MongoDB server is reachable)."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.count = 0

    def write(self, docs: list[dict]) -> int:
        with self.path.open("a") as fh:
            for d in docs:
                fh.write(json.dumps(d) + "\n")
        self.count += len(docs)
        return len(docs)

    def close(self) -> None:
        pass


class MongoAlertSink:
    """MongoDB sink. Writes are upserts keyed by ``stream:batch:rank``, so a micro-batch that
    Spark delivers twice (foreachBatch is at-least-once) never produces duplicate alerts."""

    def __init__(self, uri: str = "mongodb://localhost:27017", db: str = "dspade", collection: str = "alerts",
                 client=None):
        if client is None:
            from pymongo import MongoClient
            client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        self.client = client
        self.coll = client[db][collection]
        self.coll.create_index([("stream", 1), ("batch_id", 1)])
        self.coll.create_index([("density", -1)])
        self.count = 0

    def write(self, docs: list[dict]) -> int:
        if not docs:
            return 0
        from pymongo import ReplaceOne
        self.coll.bulk_write([ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs], ordered=False)
        self.count += len(docs)
        return len(docs)

    def close(self) -> None:
        self.client.close()
