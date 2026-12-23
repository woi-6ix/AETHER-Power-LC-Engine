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

import hybrid
from chip import ACTIONS as CODES, infer
from download import DA, HOURS, ROOT, download, market_files
from engine import ACTIONS, DAY, EST, cutoff, features, load_data, panel, num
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
    export_morning(day, cache, folder)
    replay_morning(prices, grid, day, folder)
    return {"started_utc": fetch_start.isoformat(), "received_by_utc": received.isoformat()}


def export_morning(day, cache, folder):
    """Freeze only the required next-day DA prices and two forecast vintages."""
    earlier = day - DAY
    manifest = []
    da_name = f"PUB_{DA}_{earlier:%Y%m%d}.xml"
    stamp, body = document(cache / da_name, DA, earlier, manifest)
    prices = [
        dict(date=str(earlier), he=h, da=value, da_est=stamp)
        for h, value in day_ahead(body).items()
    ]
    with (cache / "forecast_index.csv").open(encoding="utf-8") as stream:
        refs = {date.fromisoformat(r["date"]): r for r in csv.DictReader(stream)}
    grid = []
    for d in (earlier, day):
        if d not in refs:
            raise ValueError(f"No eligible morning forecast for {d}")
        ref = refs[d]
        stamp, body = document(cache / ref["filename"], ADEQ, d, manifest)
        grid.extend(dict(**ref, created_est=stamp, **g) for g in physical(body))
    write_csv(folder / "morning_sources.csv", manifest)
    write_csv(folder / "morning_da.csv", prices)
    write_csv(folder / "morning_grid.csv", grid)


def replay_morning(prices, grid, day, folder):
    """Attach a saved input bundle to a compatible historical seed."""
    from engine import read_table

    # If a collection filled a gap after the seed, include its historical extracts.
    if (folder / "history").is_dir():
        more, more_grid = load_data(folder / "history")
        if any(d > day - 2 * DAY for d, h in more):
            raise ValueError("Unexpected delivery prices in history")
        prices.update(more)
        grid.update(more_grid)
    da = read_table(folder / "morning_da.csv")
    physicals = read_table(folder / "morning_grid.csv")
    if set(da) != {(day - DAY, h) for h in HOURS} or set(physicals) != {
        (d, h) for d in (day - DAY, day) for h in (min(HOURS) - 1, *HOURS)
    }:
        raise ValueError("Incorrect or incomplete morning snapshot")
    for key, row in da.items():
        prices[key] = dict(da=num(row, "da"), da_at=datetime.fromisoformat(row["da_est"]))
    for key, row in physicals.items():
        known = max(datetime.fromisoformat(row[k]) for k in ("created_est", "posted_est"))
        residual = num(row, "demand_mw") - num(row, "wind_mw") - num(row, "solar_mw")
        grid[key] = dict(row, known=known, residual_mw=residual)


def predict_all(prices, grid, day, threshold=2.0):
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
    signals, hybrid_state = hybrid.fold(train, context, preds)
    decisions, cases, frames = [], [], []
    for row, p, (scores, detail, frame) in zip(test, preds, signals, strict=True):
        frames.append(frame)
        actions = {k + "_action": ACTIONS[decide(v, threshold)] for k, v in scores.items()}
        actions["fixed_hybrid_action"] = CODES[frame["code"]]
        actions["fixed_lc_hmm_action"] = CODES[frame["pair_code"]]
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
                **scores,
                **actions,
                lc_neighbors=detail["neighbors"],
                lc_positive=detail["positive"],
                lc_negative=detail["negative"],
                p_high=detail["p_high"],
                hybrid_last_train=detail["last_train"],
            )
        )
        cases.append(
            dict(date=str(day), he=row["he"], words=p["words"], raw=p["raw"], code=p["code"])
        )
    return decisions, cases, bundle, frames, hybrid_state


def predict(prices, grid, day, threshold=2.0):
    """Keep the original forecast, LSTM packets and weights interface."""
    return predict_all(prices, grid, day, threshold)[:3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("day", type=date.fromisoformat)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "paper_runs")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--morning", type=Path, help="Replay saved morning extracts offline")
    source.add_argument(
        "--fetch", action="store_true", help="Fetch public IESO inputs into a new folder"
    )
    args = p.parse_args()
    day = args.day
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = args.out / f"{day}_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)
    prices, grid = load_data(args.data)
    receipt = extend(prices, grid, day, folder) if args.fetch else {}
    morning = folder if args.fetch else args.morning
    if args.morning:
        replay_morning(prices, grid, day, args.morning)
    decisions, cases, bundle, frames, state = predict_all(prices, grid, day)
    write_csv(folder / "forecast.csv", decisions)
    now = datetime.now(timezone.utc)
    gate = cutoff(day).replace(tzinfo=EST).astimezone(timezone.utc)
    # Never present a late reconstruction or a bundled replay as an advance forecast.
    timing = "archived replay" if not args.fetch or now >= gate else "paper run saved before cutoff"
    details = dict(
        version="0.3",
        threshold=2.0,
        mode=timing,
        forecast_sha256=hashlib.sha256((folder / "forecast.csv").read_bytes()).hexdigest(),
        recorded_utc=now.isoformat(),
        cutoff_utc=gate.isoformat(),
        **receipt,
        morning_sha256={
            name: hashlib.sha256((morning / name).read_bytes()).hexdigest()
            for name in ("morning_grid.csv", "morning_da.csv", "morning_sources.csv")
            if morning and (morning / name).exists()
        },
        input_sha256={
            f: hashlib.sha256((args.data / f).read_bytes()).hexdigest()
            for f in ["toronto.csv", "ontario.csv"]
        },
    )
    for file, obj in [
        ("requests", cases),
        ("model", bundle),
        ("hybrid_requests", frames),
        ("hybrid_model", state),
        ("audit", details),
    ]:
        (folder / (file + ".json")).write_text(
            json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{timing} | {folder}")
    for row in decisions:
        print(
            f"HE {row['he']} | LC + HMM {row['lc_hmm']:+.2f} {row['lc_hmm_action']} | "
            f"three models {row['hybrid']:+.2f} {row['hybrid_action']} | "
            f"LSTM {row['forecast']:+.2f} {row['action']} | CAD/MWh"
        )


if __name__ == "__main__":
    main()
