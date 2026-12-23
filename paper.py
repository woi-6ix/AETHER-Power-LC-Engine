"""Build four research forecasts without the target day's prices or D-1 real-time results.

Use the frozen data by default. --fetch obtains missing historical outcomes up to
D-2, D-1 day-ahead prices and dated D-1/D forecast issues only. No order interface.
"""

import argparse
import csv
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path

from chip import ACTIONS as CODES, infer
from download import DA, HOURS, ROOT, download, market_files
from engine import ACTIONS, DAY, EST, cutoff, features, load_data, panel
from fixed import decide
from forecasts import ADEQ, grab
from sequence import fit_fold, windows
from snapshot import build, day_ahead, document, physical, write_csv


def extend(prices, grid, day, folder):
    """Extend the local seed in a new, isolated folder. Save receipt bounds in UTC."""
    cache = folder / "cache"
    start = max(d for d, _ in prices) + DAY
    if start > day - DAY:
        start = day - DAY
    if (day - start).days > 90:
        raise ValueError("Refresh the seed with a recent snapshot first")
    earlier = day - DAY
    da_name = f"PUB_{DA}_{earlier:%Y%m%d}.xml"
    fetch_start = datetime.now(timezone.utc)
    download(cache, [*market_files(start, day - 2 * DAY), (DA, da_name)])
    grab(start, day, cache)
    received = datetime.now(timezone.utc)
    if start <= day - 2 * DAY:
        build(cache, folder / "history", start, day - 2 * DAY)
        more, more_grid = load_data(folder / "history")
        prices.update(more)
        grid.update(more_grid)
    manifest = []
    stamp, body = document(cache / da_name, DA, earlier, manifest)
    for he, value in day_ahead(body).items():
        prices[earlier, he] = dict(da=value, da_at=datetime.fromisoformat(stamp))
    with (cache / "forecast_index.csv").open(encoding="utf-8") as stream:
        refs = {date.fromisoformat(r["date"]): r for r in csv.DictReader(stream)}
    for d in (earlier, day):
        if d not in refs:
            raise ValueError(f"No eligible morning forecast for {d}")
        ref = refs[d]
        stamp, body = document(cache / ref["filename"], ADEQ, d, manifest)
        known = max(datetime.fromisoformat(t) for t in (stamp, ref["posted_est"]))
        for g in physical(body):
            grid[d, g["he"]] = dict(
                g,
                known=known,
                filename=ref["filename"],
                residual_mw=g["demand_mw"] - g["wind_mw"] - g["solar_mw"],
            )
    write_csv(folder / "morning_sources.csv", manifest)
    return {"started_utc": fetch_start.isoformat(), "received_by_utc": received.isoformat()}


def predict(prices, grid, day, threshold=2.0):
    """Reconstruct morning inputs. The target and previous real-time outcome are unnecessary."""
    history = {k: v for k, v in prices.items() if k[0] <= day - 2 * DAY}
    past = panel(history, grid)
    train = [r for r in past if "vintage" in r and r["known"] < cutoff(day)]
    context = []
    for d in (day - DAY, day):
        for h in HOURS:
            f = features(d, h, prices, grid)
            if f is None or "vintage" not in f:
                raise ValueError(f"Missing or late feature for {d} HE{h}. No forecast issued.")
            context.append(f)
    test = context[-len(HOURS) :]
    preds, bundle = fit_fold(train, test, windows(past + context), threshold)
    decisions, cases = [], []
    for row, p in zip(test, preds):
        plain = infer(p["words"][:-1] + [0])[1]
        decisions.append(
            dict(
                date=str(day),
                he=row["he"],
                cutoff_est=cutoff(day),
                last_label_est=bundle["last_label"],
                vintage=row["vintage"],
                forecast=p["forecast"],
                action=ACTIONS[decide(p["forecast"], threshold)],
                fixed_action=CODES[plain],
                q90=p["q90"],
                filtered_fixed_action=CODES[p["code"]],
            )
        )
        cases.append(
            dict(date=str(day), he=row["he"], words=p["words"], raw=p["raw"], code=p["code"])
        )
    return decisions, cases, bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("day", type=date.fromisoformat)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "paper_runs")
    p.add_argument(
        "--fetch", action="store_true", help="Fetch public IESO inputs into a new folder"
    )
    args = p.parse_args()
    day = args.day
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.out / f"{day}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    prices, grid = load_data(args.data)
    receipt = extend(prices, grid, day, folder) if args.fetch else {}
    decisions, cases, bundle = predict(prices, grid, day)
    now = datetime.now(timezone.utc)
    gate = cutoff(day).replace(tzinfo=EST).astimezone(timezone.utc)
    # Never present a late reconstruction or a bundled replay as an advance forecast.
    timing = (
        "archived replay" if not args.fetch or now >= gate else "paper run saved before cutoff"
    )
    write_csv(folder / "forecast.csv", decisions)
    details = dict(
        mode=timing,
        forecast_sha256=hashlib.sha256((folder / "forecast.csv").read_bytes()).hexdigest(),
        recorded_utc=now.isoformat(),
        cutoff_utc=gate.isoformat(),
        **receipt,
        input_sha256={
            f: hashlib.sha256((args.data / f).read_bytes()).hexdigest()
            for f in ["toronto.csv", "ontario.csv"]
        },
    )
    for file, obj in [("requests", cases), ("model", bundle), ("audit", details)]:
        (folder / (file + ".json")).write_text(
            json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{timing} | {folder}")
    for row in decisions:
        print(f"HE {row['he']} {row['forecast']:+.2f} CAD/MWh {row['action']}")


if __name__ == "__main__":
    main()
