#!/usr/bin/env python
"""Write the results and limitations of the report into README.md (between the markers).

    python report/update_readme.py report/text.json experiments/results/kaggle
"""
import json
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
T = json.load(open(sys.argv[1]))
res = sys.argv[2].rstrip("/")
S = json.load(open(root / res / "summary.json"))


def table(key, cols=None, where=None):
    t = S["tables"][key]
    idx = [t["header"].index(c) for c in cols] if cols else list(range(len(t["header"])))
    rows = [r for r in t["rows"] if where is None or where(dict(zip(t["header"], r)))]
    out = ["| " + " | ".join(t["header"][i] for i in idx) + " |", "|" + "---|" * len(idx)]
    out += ["| " + " | ".join(str(r[i]) for i in idx) + " |" for r in rows]
    return f"**{t['title']}**\n\n" + "\n".join(out)


results = "\n\n".join([
    "## Results",
    f"The numbers below come from Kaggle sessions; all tables are in [{res}/SUMMARY.md]({res}/SUMMARY.md) and the raw "
    f"measurements next to it. The report with the discussion is [report/BD32_Report.docx](report/BD32_Report.docx).",
    *T["conclusion"],
    table("accuracy_budget", where=lambda r: r["Budget B"] in ("64", "512", "2,048")),
    "![Error against exact peeling](docs/figures/accuracy_budget.png)",
    table("latency", cols=["Dataset", "Batch (edges)", "Static re-peel", "Incremental, one machine", "DSpade, partitions in turn",
                           "DSpade, partitions in parallel", "DSpade on Spark (local)"]),
    "![Update latency](docs/figures/latency.png)",
    table("checks"),
    "![Certificate](docs/figures/certificate.png)",
    table("training", cols=["Task", "Model", "Features", "F1 (mean ± sd)", "Precision", "Recall", "PR-AUC"]),
])
limits = "\n".join(["## Limitations", "", *T["limitations"]])

p = root / "README.md"
s = p.read_text()
for name, block in (("RESULTS", results), ("LIMITATIONS", limits)):
    new = f"<!-- {name}:BEGIN -->\n{block}\n<!-- {name}:END -->"
    if f"<!-- {name}:BEGIN -->" in s:
        s = re.sub(rf"<!-- {name}:BEGIN -->.*?<!-- {name}:END -->", lambda m: new, s, flags=re.S)
    else:
        s = s.replace(f"<!-- {name} -->", new)
p.write_text(s)
print("README updated")
