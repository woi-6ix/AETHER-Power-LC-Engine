"""Summarize saved AETHER paper settlements, keeping reconstructions separate."""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from download import ROOT
from engine import EST, cutoff, summarize
from settle import SIDES, load_forecast, score
from snapshot import write_csv

FORWARD = "paper run saved before cutoff"
REPLAY = "archived replay"


def read_day(folder, mode):
    day, inputs, audit = load_forecast(folder)
    if audit.get("version") != "0.3":
        raise ValueError(f"Expected v0.3 in {folder}")
    gate = cutoff(day).replace(tzinfo=EST).astimezone(timezone.utc)
    if mode == FORWARD:
        recorded = datetime.fromisoformat(audit["recorded_utc"])
        received = datetime.fromisoformat(audit["received_by_utc"])
        if not received <= recorded < gate:
            raise ValueError(f"Ineligible forward timestamp for {day}")
    if audit["mode"] != mode:
        raise ValueError(f"Wrong paper mode for {day}")
    # Score the earliest completed settlement only, so rerunning never double-counts it.
    manifests = sorted(folder.glob("score_*/score.json"))
    if not manifests:
        return day, []
    meta = json.loads(manifests[0].read_text(encoding="utf-8"))
    source = manifests[0].parent / "settlement.csv"
    if (
        meta["forecast_sha256"] != audit["forecast_sha256"]
        or meta["delivery"] != str(day)
        or hashlib.sha256(source.read_bytes()).hexdigest() != meta["settlement_sha256"]
    ):
        raise ValueError(f"Settlement checksum or identity mismatch for {day}")
    with source.open(encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))
    actual = {}
    for r in saved:
        h = int(r["he"])
        actual[day, h] = dict(da=0, rt=float(r["spread"]), flag_mask=int(r["flag_mask"]))
    expected = score(inputs, actual)
    for got, want in zip(saved, expected, strict=True):
        if any(
            got[k] != str(want[k]) for k in ("model", "action", "date", "he", "flag_mask")
        ) or any(
            not math.isclose(float(got[k]), want[k], abs_tol=1e-9)
            for k in ("spread", "gross", "net_cost0", "net_cost1", "net_cost3")
        ):
            raise ValueError(f"Settlement and saved action disagree for {day}")
    return day, expected


def aggregate(root, mode):
    found = {}
    for path in sorted(root.glob("*/audit.json")):
        audit = json.loads(path.read_text(encoding="utf-8"))
        if audit.get("mode") != mode or audit.get("version") != "0.3":
            continue
        day, rows = read_day(path.parent, mode)
        if day in found:
            raise ValueError(f"Ambiguous duplicate forecast for {day}. Use a single run per date.")
        found[day] = rows
    pending = [str(d) for d in sorted(found) if not found[d]]
    rows = [r for d in sorted(found) for r in found[d]]
    if not rows:
        return [], pending
    totals = []
    for c in (0, 1, 3):
        sample = [
            dict(
                r,
                model="zero" if r["model"] == "pass" else r["model"],
                forecast=None,
                position_mw=SIDES[r["action"]],
                net=r[f"net_cost{c}"],
            )
            for r in rows
        ]
        stats = {r["model"]: r for r in summarize(sample)}
        for key, s in stats.items():
            totals.append(
                dict(
                    mode=mode,
                    days=s["n"] // 4,
                    cost=c,
                    model="pass" if key == "zero" else key,
                    trades=s["trades"],
                    net=s["net"],
                    max_daily_drawdown=s["max_daily_drawdown"],
                    worst_day=s["worst_day"],
                    versus_sell=s["net"] - stats["offer"]["net"],
                    versus_lstm=s["net"] - stats["lstm"]["net"],
                )
            )
    return totals, pending


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "paper_runs")
    p.add_argument("--replay", action="store_true", help="Include only archived replays")
    p.add_argument("--out", type=Path, help="Optional CSV output for all three cost assumptions")
    args = p.parse_args()
    mode = REPLAY if args.replay else FORWARD
    totals, pending = aggregate(args.root, mode)
    print(f"{mode} | {len(pending)} awaiting settlement", *pending)
    if not totals:
        raise SystemExit("No completed v0.3 settlements in this mode")
    print("Model              Days  Trades    Net CAD    vs sell   vs LSTM     Max DD")
    for r in totals:
        if r["cost"] == 1:
            print(
                f"{r['model']:17s} {r['days']:5} {r['trades']:7} {r['net']:10.2f} "
                f"{r['versus_sell']:10.2f} {r['versus_lstm']:9.2f} {r['max_daily_drawdown']:10.2f}"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.out, totals)
