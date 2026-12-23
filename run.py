"""Rebuild a historical walk-forward experiment entirely from the included CSV files."""

import argparse
import json
from pathlib import Path

from download import ROOT
from engine import NAMES, load_data, panel, summarize, walk
from experiment import augment, breakdown
from fixed import stress_vectors, write_vectors
from snapshot import write_csv
from diagnostics import compare
from hybrid_chip import CAP


def run(data, out, days, threshold, cost):
    prices, grid = load_data(data)
    rows = panel(prices, grid)
    decisions, vectors, audit, weights = walk(rows, days, threshold, cost)
    bundles, cases, stats, hybrids, details, frames = augment(
        rows, days, threshold, cost, decisions, audit
    )
    periods, risks = breakdown(decisions, stats)
    summary = summarize(decisions)
    test = [r for r in decisions if r["model"] == "grid"]
    stress = list(stress_vectors())
    info = dict(
        lstm=risks,
        hybrid=dict(
            n_states=2,
            k=hybrids[0]["k"],
            max_days=CAP,
            folds=len(hybrids),
            hours=len(details),
            action_changes=sum(
                r["fixed_action"] != r["action"] for r in decisions if r["model"] == "hybrid"
            ),
            pair_action_changes=sum(
                r["fixed_action"] != r["action"] for r in decisions if r["model"] == "lc_hmm"
            ),
            max_errors={
                k: max(abs(d[k] - d["fixed_" + k]) for d in details)
                for k in ("lc", "hmm", "p_high", "hybrid", "lc_hmm")
            },
        ),
        start=audit[0]["date"].isoformat(),
        end=audit[-1]["date"].isoformat(),
        days=days,
        price_hours=len(prices),
        source_days=len({d for d, h in prices}),
        grid_days=len({d for d, h in grid}),
        flagged_hours=sum(int(p["flag_mask"]) != 0 for p in prices.values()),
        flagged_test_hours=sum(r["rt_flag_mask"] != 0 for r in test),
        threshold=threshold,
        cost=cost,
        model_vectors=len(vectors),
        test_vectors=len(stress),
        max_quantization_error=max(abs(r["fixed_score"] - r["forecast"]) for r in test),
        changed_actions=sum(r["fixed_action"] != r["action"] for r in test),
    )
    out.mkdir(parents=True, exist_ok=True)
    comparisons, differences = compare(decisions)
    for filename, records in [
        ("decisions", decisions),
        ("summary", summary),
        ("cutoffs", audit),
        ("periods", periods),
        ("risk", stats),
        ("signals", details),
        ("comparisons", comparisons),
    ]:
        write_csv(out / (filename + ".csv"), records)
    write_csv(
        out / "deviations.csv",
        differences,
        ("date", "he", "model", "reference", "action", "reference_action", "spread", "net_delta"),
    )
    for filename, obj in [
        ("weights", weights),
        ("experiment", info),
        ("lstm", bundles),
        ("requests", cases),
        ("hybrid_models", hybrids),
        ("hybrid_requests", frames),
    ]:
        (out / (filename + ".json")).write_text(
            json.dumps(
                obj, indent=2 if not filename.endswith("requests") else None, allow_nan=False
            )
            + "\n",
            encoding="utf-8",
        )
    write_vectors(out / "vectors.txt", vectors + stress)
    print(f"TORONTO:HUB | {info['start']} to {info['end']} | {len(vectors)} hours")
    print(f"1 MW assumed cleared | hurdle > {threshold:g} | cost {cost:g} CAD/MWh")
    print(f"{'Forecast':32} {'MAE':>9} {'Trades':>8} {'Net CAD':>11} {'Max DD':>10}")
    for s in summary:
        err = f"{s['mae']:.2f}" if s["mae"] is not None else "-"
        print(
            f"{NAMES[s['model']]:32} {err:>9} {s['trades']:8d} {s['net']:11.2f} {s['max_daily_drawdown']:10.2f}"
        )
    print(f"Ridge fixed-point decision changes: {info['changed_actions']}/{len(test)}")
    print(f"Ridge maximum score difference: {info['max_quantization_error']:.6f} CAD/MWh")
    print(
        f"LSTM + filter fixed-point decision changes: {risks['all']['fixed_action_changes']}/{len(cases)}"
    )
    print(f"LSTM maximum score difference: {risks['all']['max_error']:.6f} CAD/MWh")
    print(
        f"Fixed LC + HMM / three-model action changes: {info['hybrid']['pair_action_changes']} / {info['hybrid']['action_changes']} across {len(cases)} hours"
    )
    print("Research simulation. All orders assumed filled. No real transactions.")
    return info, summary, decisions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--days", type=int, default=27, help="Number of complete evaluation days")
    p.add_argument(
        "--threshold", type=float, default=2.0, help="Strict absolute forecast hurdle, CAD/MWh"
    )
    p.add_argument(
        "--cost", type=float, default=1.0, help="Assumed total charge per traded MWh in CAD"
    )
    args = p.parse_args()
    run(args.data, args.out, args.days, args.threshold, args.cost)
