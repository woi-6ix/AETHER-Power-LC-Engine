"""Read one frozen delivery hour and its forecasts using only the Python standard library."""

import argparse
import csv
import math
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def records(path, day, hour=None):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if row["date"] == str(day) and (hour is None or int(row["he"]) == hour)
        ]


def explain(day, hour):
    entries = records("results/decisions.csv", day, hour)
    if not entries:
        raise SystemExit("Choose a delivery date and hour in the included decision table.")
    price = records("data/toronto.csv", day, hour)[0]
    grid = records("data/ontario.csv", day, hour)[0]
    prior = records("data/ontario.csv", day, hour - 1)[0]
    timing = records("results/cutoffs.csv", day)[0]

    def residual(g):
        return float(g["demand_mw"]) - float(g["wind_mw"]) - float(g["solar_mw"])

    print(f"TORONTO:HUB  /  {day}  /  HE {hour} EST")
    print(
        f"Decision {timing['cutoff_est']} EST. Last training delivery {timing['last_training_day']}."
    )
    print(f"Forecast file {grid['filename']} posted {grid['posted_est']} EST.")
    print(
        f"Ontario demand {grid['demand_mw']} MW, wind {grid['wind_mw']} MW, solar {grid['solar_mw']} MW"
    )
    print(
        f"Nuclear unavailable {grid['nuclear_outage_mw']} MW. Residual demand ramp {residual(grid) - residual(prior):+.0f} MW."
    )
    ticks = [float(price[f"rt{i:02d}"]) for i in range(1, 13)]
    rt = math.fsum(ticks) / 12
    spread = rt - float(price["da"])
    print("\nLater outcomes in CAD/MWh")
    print("Five-minute prices  " + "  ".join(f"{v:.2f}" for v in ticks))
    print(
        f"Real-time average {rt:.2f} minus day-ahead {float(price['da']):.2f} gives {spread:+.2f}."
    )
    if int(price["flag_mask"]):
        print("At least one interval was flagged by IESO and retained as published.")
    signal = records("results/signals.csv", day, hour)[0]
    print(f"\nLC    {signal['positive']} positive, {signal['negative']} negative of 7 neighbors")
    print("      " + signal["neighbors"].replace("|", " "))
    print(f"HMM   {float(signal['p_high']):.1%} probability of higher grid pressure")
    print(
        f"      State spreads {float(signal['low_mean']):+.2f} / {float(signal['high_mean']):+.2f} CAD/MWh"
    )
    print(f"\n{'Rule':<16} {'Forecast':>10} {'Choice':>8} {'Gross CAD':>12} {'Net CAD':>10}")
    for row in entries:
        pred = f"{float(row['forecast']):+.2f}" if row["forecast"] else "-"
        print(
            f"{row['model']:<16} {pred:>10} {row['action']:>8} {float(row['gross']):>12.2f} {float(row['net']):>10.2f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("date", nargs="?", type=date.fromisoformat, default=date(2026, 12, 15))
    parser.add_argument("hour", nargs="?", type=int, choices=(17, 18, 19, 20), default=19)
    args = parser.parse_args()
    explain(args.date, args.hour)
