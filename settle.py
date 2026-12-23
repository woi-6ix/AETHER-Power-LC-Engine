"""Score four previously saved paper decisions after delivery, without refitting."""

import argparse
import csv
import hashlib
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

from download import DA, HOURS, ROOT, RT, download, market_files
from engine import load_data
from snapshot import day_ahead, document, real_time, write_csv

SIDES = {"BID": 1, "PASS": 0, "OFFER": -1}


def outcomes(day, folder):
    """Fetch the dated DA report and four RT files. Require all twelve intervals per hour."""
    cache = folder / "cache"
    files = list(market_files(day, day))
    download(cache, files)
    manifest = []
    _, body = document(cache / files[0][1], DA, day, manifest)
    da = day_ahead(body)
    prices = {}
    for h, (_, name) in zip(HOURS, files[1:]):
        _, body = document(cache / name, RT, day, manifest)
        result = real_time(body, h)
        rt = math.fsum(result[f"rt{i:02d}"] for i in range(1, 13)) / 12
        prices[day, h] = dict(da=da[h], rt=rt, flag_mask=result["flag_mask"])
    write_csv(folder / "outcome_sources.csv", manifest)
    return prices


def check_rows(rows):
    if [int(r["he"]) for r in rows] != list(HOURS) or len({r["date"] for r in rows}) != 1:
        raise ValueError("Expected a single day, HE17 through HE20, once each, in order")
    for r in rows:
        if not math.isfinite(float(r["forecast"])) or any(
            r[k] not in SIDES for k in ("action", "fixed_action", "filtered_fixed_action")
        ):
            raise ValueError("Invalid saved forecast or action")
    return date.fromisoformat(rows[0]["date"])


def score(rows, prices):
    day = check_rows(rows)
    result = []
    for r in rows:
        h = int(r["he"])
        p = prices[day, h]
        spread = p["rt"] - p["da"]
        if not math.isfinite(spread):
            raise ValueError("Non-finite realized spread")
        for key, action in [
            ("lstm", r["action"]),
            ("fixed_lstm", r["fixed_action"]),
            ("chip", r["filtered_fixed_action"]),
            ("offer", "OFFER"),
            ("pass", "PASS"),
        ]:
            side = SIDES[action]
            gross = side * spread
            result.append(
                dict(
                    date=str(day),
                    he=h,
                    model=key,
                    action=action,
                    spread=spread,
                    flag_mask=p["flag_mask"],
                    gross=gross,
                    net_cost0=gross,
                    net_cost1=gross - abs(side),
                    net_cost3=gross - 3 * abs(side),
                )
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Dated output directory printed by paper.py")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--fetch", action="store_true", help="Fetch completed public price reports"
    )
    args = parser.parse_args()
    source = args.folder / "forecast.csv"
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    day = check_rows(rows)
    audit = json.loads((args.folder / "audit.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != audit["forecast_sha256"]:
        raise ValueError("Forecast file changed since the paper run")
    dest = args.folder / ("score_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    dest.mkdir(exist_ok=False)
    prices = outcomes(day, dest) if args.fetch else load_data(args.data)[0]
    results = score(rows, prices)
    write_csv(dest / "settlement.csv", results)
    print(f"{day} | {audit['mode']} | {dest}")
    for key in ("lstm", "fixed_lstm", "chip", "offer", "pass"):
        group = [r for r in results if r["model"] == key]
        total = math.fsum(r["net_cost1"] for r in group)
        print(f"{key:12s} {total:+.2f} CAD at 1 CAD/MWh")
    print("Simulated results using public prices. No positions were placed.")


if __name__ == "__main__":
    main()
