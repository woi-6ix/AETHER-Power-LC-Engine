"""Check the earliest usable start and reconcile paper decisions without future labels."""

import argparse
import csv
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from download import ROOT, HOURS
from engine import DAY, load_data
from paper import predict_all
from run import run
from settle import score
from snapshot import write_csv


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def reconcile(data, reference):
    """Strip out unknown prices, reconstruct all mornings and settle without refitting."""
    prices, grid = load_data(data)
    lookup = {(r["date"], r["he"], r["model"]): r for r in reference}
    dates = sorted({d for d, _, _ in lookup})
    checked = 0
    for d in dates:
        day = date.fromisoformat(d)
        archived = {k: v for k, v in prices.items() if k[0] <= day - 2 * DAY}
        for h in HOURS:
            key = day - DAY, h
            archived[key] = {name: prices[key][name] for name in ("da", "da_at")}
        forecasts, _, _, _, _ = predict_all(
            archived, {k: v for k, v in grid.items() if k[0] <= day}, day
        )
        for saved in score(forecasts, prices):
            name = "zero" if saved["model"] == "pass" else saved["model"]
            key = d, saved["he"], name
            current = lookup[key]
            if (
                current["action"] != saved["action"]
                or abs(saved["net_cost1"] - current["net"]) > 1e-8
            ):
                raise ValueError(f"Paper mismatch for {key}")
            checked += 1
    print(f"Reconciled {checked} settled decisions over {len(dates)} days without future prices.")


def main(out, verify_paper):
    main_rows = read(out / "decisions.csv")
    if (
        len({r["date"] for r in main_rows}) != 27
        or min(r["date"] for r in main_rows) != "2026-11-26"
    ):
        raise ValueError("Run the frozen 27-day replay first")
    with TemporaryDirectory() as tmp:
        source = Path(tmp)
        info, _, reference = run(ROOT / "data", source, 31, 2.0, 1.0)
        if info["start"] != "2026-11-22" or info["end"] != "2026-12-22":
            raise ValueError("Expected the frozen input snapshot")
        if verify_paper:
            reconcile(ROOT / "data", reference)
        extras = {}
        for name in ("decisions", "risk", "signals"):
            combined = read(source / (name + ".csv"))
            old = [r for r in combined if r["date"] >= "2026-11-26"]
            # The earlier dates have their own as-of folds. They must have no
            # effect on any previously reported forecasts, outcomes or risk rows.
            if old != read(out / (name + ".csv")):
                raise ValueError(
                    f"Overlapping {name} changed. Rebuild both runs in one environment."
                )
            extras[name] = [r for r in combined if r["date"] < "2026-11-26"]
        for name, rows in extras.items():
            write_csv(out / ("early_" + name + ".csv"), rows)
        write_csv(out / "window31.csv", read(source / "summary.csv"))
    print("All overlapping rows match the 27-day replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--verify-paper", action="store_true")
    args = parser.parse_args()
    main(args.out, args.verify_paper)
