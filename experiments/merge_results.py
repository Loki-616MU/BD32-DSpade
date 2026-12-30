"""Join the outputs of study sessions that ran side by side (kaggle/build.py, shard_*).

    python experiments/merge_results.py <out dir> <part dir> [<part dir> ...]

CSV files with the same name are concatenated (datasets in the order upi, paysim, elliptic);
run_info.json files are merged; other files are copied.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ORDER = {"upi": 0, "paysim": 1, "elliptic": 2}


def main() -> None:
    out, parts = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    frames: dict[str, list[pd.DataFrame]] = {}
    info = {"env": {}, "datasets": [], "failed": [], "parts": []}
    for part in parts:
        for f in sorted(part.glob("*")):
            if f.name == "run_info.json":
                ri = json.load(open(f))
                info["env"] = info["env"] or ri.get("env", {})
                info["parts"].append({"folder": part.name, "platform": ri.get("env", {}).get("platform"), "cpus": ri.get("env", {}).get("cpus")})
                for d in ri.get("datasets", []):
                    if d.get("dataset") not in [x.get("dataset") for x in info["datasets"]]:
                        info["datasets"].append(d)
                info["failed"] += [list(x) for x in ri.get("failed", [])]
            elif f.suffix == ".csv":
                frames.setdefault(f.name, []).append(pd.read_csv(f))
            elif f.is_file():
                shutil.copy(f, out / f.name)
    info["datasets"].sort(key=lambda d: ORDER.get(d.get("dataset"), 9))
    for name, dfs in frames.items():
        df = pd.concat(dfs, ignore_index=True)
        if "dataset" in df.columns:
            df = df.assign(_o=df.dataset.map(ORDER).fillna(9)).sort_values("_o", kind="stable").drop(columns="_o")
        df.to_csv(out / name, index=False)
        print(name, len(df), "rows from", len(dfs), "part(s)")
    json.dump(info, open(out / "run_info.json", "w"), indent=1)
    print("failed:", info["failed"])


if __name__ == "__main__":
    main()
