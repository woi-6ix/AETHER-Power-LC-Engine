"""Create an offline report for the 27-day experiment and four earlier stress days."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def merged(table):
    return read(RESULTS / ("early_" + table + ".csv")) + read(RESULTS / (table + ".csv"))


baseline = json.loads((RESULTS / "experiment.json").read_text(encoding="utf-8"))
if (
    baseline["start"],
    baseline["end"],
    baseline["threshold"],
    baseline["days"],
    baseline["cost"],
) != ("2026-11-26", "2026-12-22", 2, 27, 1):
    raise SystemExit("Run the frozen replay and sensitivity.py first.")

lookup = {}
for r in merged("decisions"):
    d, h = r["date"], int(r["he"])
    row = lookup.setdefault(
        (d, h),
        dict(
            d=d,
            h=h,
            da=float(r["da"]),
            rt=float(r["rt"]),
            s=float(r["spread"]),
            flag=int(r["rt_flag_mask"]),
            m={},
        ),
    )
    row["m"][r["model"]] = [float(r["forecast"]) if r["forecast"] else None, int(r["position_mw"])]

for r in merged("risk"):
    row = lookup[r["date"], int(r["he"])]
    row["q"] = float(r["q90"])
    row["v"] = int(r["clipped_sale"])

for r in merged("signals"):
    row = lookup[r["date"], int(r["he"])]
    row.update(
        pos=int(r["positive"]),
        neg=int(r["negative"]),
        high=float(r["p_high"]),
        neighbors=r["neighbors"].split("|"),
        n=int(r["n_days"]),
        lowMean=float(r["low_mean"]),
        highMean=float(r["high_mean"]),
    )
rows = [lookup[k] for k in sorted(lookup)]
expected = {r["model"] for r in read(RESULTS / "summary.csv")}
if (
    len(rows) != 124
    or len(expected) != 25
    or any(set(r["m"]) != expected or "high" not in r or "q" not in r for r in rows)
):
    raise SystemExit("Unexpected replay dimensions")
data = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
resources = json.loads((ROOT / "hardware/release/route.json").read_text(encoding="utf-8"))
metrics = {
    k: [resources["utilization"][k][t] for t in ("used", "available")]
    for k in ("LUT4", "DFF", "BSRAM", "MULT18X18")
}
html = (HERE / "template.html").read_text(encoding="utf-8").replace("__SNAPSHOT__", data)
html = html.replace("__FIT__", json.dumps(metrics))
(ROOT / "AETHER_Report.html").write_text(html, encoding="utf-8")
