"""Add the LSTM and a sell-side risk ablation to the existing replay."""

import numpy as np

from chip import ACTIONS as CODES, RAW_PER_CAD
from engine import ACTIONS, splits, summarize
from fixed import decide
from sequence import fit_fold, windows, QUANTILE, SELL_LIMIT


def augment(rows, horizon, threshold, cost, decisions, audit):
    index = windows(rows)
    bundles, cases, stats = [], [], []
    grid = {(r["date"], r["he"]): r for r in decisions if r["model"] == "grid"}
    for fold, (date, _, train, test) in enumerate(splits(rows, horizon)):
        preds, state = fit_fold(train, test, index, threshold)
        bundles.append(state)
        audit[fold].update(
            n_lstm=state["n_train"],
            latest_lstm_label_est=state["last_label"],
            n_clipped_test=state["clipped_test"],
        )
        for r, p in zip(test, preds):
            base = grid[str(date), r["he"]]
            side = decide(p["forecast"], threshold)
            fixed_side = decide(p["fixed"], round(threshold * RAW_PER_CAD) / RAW_PER_CAD)
            guarded = 0 if p["veto"] and side < 0 else side
            quantized = (0, 1, -1)[p["code"]]
            err = r["y"] - p["q90"]
            cases.append(
                dict(date=str(date), he=r["he"], words=p["words"], raw=p["raw"], code=p["code"])
            )
            stats.append(
                dict(
                    date=str(date),
                    he=r["he"],
                    q90=p["q90"],
                    spread=r["y"],
                    clipped_sale=int(guarded != side),
                    pinball=max(QUANTILE * err, (QUANTILE - 1) * err),
                    exceeded=int(err > 0),
                    fixed_error=abs(p["fixed"] - p["forecast"]),
                    plain_flip=int(fixed_side != side),
                    action_flip=int(quantized != guarded),
                )
            )
            for key, pred, pos in [
                ("lstm", p["forecast"], side),
                ("fixed_lstm", p["fixed"], fixed_side),
                ("guard", p["forecast"], guarded),
                ("chip", p["fixed"], quantized),
                ("aligned", p["comparator"], decide(p["comparator"], threshold)),
            ]:
                gross = pos * r["y"]
                decisions.append(
                    dict(
                        base,
                        model=key,
                        forecast=pred,
                        action=ACTIONS[pos],
                        position_mw=pos,
                        gross=gross,
                        net=gross - abs(pos) * cost,
                        fixed_score=p["fixed"] if key in ("lstm", "guard") else "",
                        fixed_action=CODES[p["code"]]
                        if key == "guard"
                        else (ACTIONS[fixed_side] if key == "lstm" else ""),
                    )
                )
    decisions.sort(key=lambda r: (r["date"], r["he"], r["model"]))
    return bundles, cases, stats


def breakdown(decisions, diagnostics):
    """Separate the previously studied period from later retrospective observations."""
    summary, risks = [], {}
    for name, pred in [
        ("original", lambda d: d <= "2026-12-16"),
        ("extension", lambda d: d > "2026-12-16"),
        ("all", lambda d: True),
    ]:
        part = [r for r in decisions if pred(r["date"])]
        if not part:
            continue
        summary.extend(dict(period=name, **v) for v in summarize(part))
        diag = [r for r in diagnostics if pred(r["date"])]
        risks[name] = dict(
            hours=len(diag),
            q=QUANTILE,
            sell_limit=SELL_LIMIT,
            exceedances=sum(v["exceeded"] for v in diag),
            mean_pinball=float(np.mean([v["pinball"] for v in diag])),
            skipped_sales=sum(v["clipped_sale"] for v in diag),
            plain_action_changes=sum(v["plain_flip"] for v in diag),
            fixed_action_changes=sum(v["action_flip"] for v in diag),
            max_error=max(v["fixed_error"] for v in diag),
            mean_error=float(np.mean([v["fixed_error"] for v in diag])),
        )
    return summary, risks
