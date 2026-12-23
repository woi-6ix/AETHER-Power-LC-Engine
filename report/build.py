"""Regenerate the offline companion for the frozen 27-day experiment."""

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
baseline = json.loads((ROOT / "results" / "experiment.json").read_text(encoding="utf-8"))
if (
    baseline["start"],
    baseline["end"],
    baseline["threshold"],
    baseline["days"],
    baseline["changed_actions"],
) != ("2026-11-26", "2026-12-22", 2, 27, 0):
    raise SystemExit(
        "This report describes the original snapshot. Run the default experiment first."
    )
lookup = {}
with (ROOT / "results" / "decisions.csv").open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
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
        row["m"][r["model"]] = [
            float(r["forecast"]) if r["forecast"] else None,
            int(r["position_mw"]),
        ]
with (ROOT / "results/risk.csv").open(encoding="utf-8") as f:
    for r in csv.DictReader(f):
        row = lookup[r["date"], int(r["he"])]
        row["q"] = float(r["q90"])
        row["v"] = int(r["clipped_sale"])
rows = [lookup[k] for k in sorted(lookup)]
if len(rows) != 108 or any(len(r["m"]) != 14 for r in rows):
    raise SystemExit("Unexpected table dimensions")
data = json.dumps(rows, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
resources = json.loads((ROOT / "hardware/release/route.json").read_text(encoding="utf-8"))
metrics = {
    k: [resources["utilization"][k][t] for t in ("used", "available")]
    for k in ("LUT4", "DFF", "BSRAM", "MULT18X18")
}
html = (HERE / "template.html").read_text(encoding="utf-8").replace("__SNAPSHOT__", data)
html = html.replace("__FIT__", json.dumps(metrics))
(ROOT / "AETHER_Report.html").write_text(html, encoding="utf-8")
