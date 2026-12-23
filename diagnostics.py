"""Matched comparisons. Resample blocks of delivery days jointly across models."""

from collections import defaultdict

import numpy as np

from hybrid import MODELS

REPLICATES = 5000
BLOCK = 3


def compare(decisions):
    book = defaultdict(dict)
    for r in decisions:
        k = r["date"], r["he"]
        if k in book[r["model"]]:
            raise ValueError("Duplicate hour for a model")
        book[r["model"]][k] = r
    keys = sorted(book["offer"])
    days = sorted({d for d, _ in keys})
    by_day = {d: i for i, d in enumerate(days)}
    # Circular moving blocks preserve the within-evening dependence and some persistence.
    n = len(days)
    length = min(BLOCK, n)
    starts = np.random.default_rng(918).integers(0, n, (REPLICATES, (n + length - 1) // length))
    samples = ((starts[:, :, None] + np.arange(length)) % n).reshape(REPLICATES, -1)[:, :n]
    results, details = [], []
    for model in ("lstm", *MODELS, "trees", "ptree"):
        if sorted(book[model]) != keys:
            raise ValueError("Comparison requires the same delivery hours")
        controls = {"lc": ("euclidean", "hour_median"), "hmm": ("hour_mean",)}
        for ref in ("offer", "lstm", *controls.get(model, ())):
            if model == ref:
                continue
            daily = np.zeros(n)
            changed = 0
            for k in keys:
                row, base = book[model][k], book[ref][k]
                delta = row["net"] - base["net"]
                daily[by_day[k[0]]] += delta
                if row["action"] != base["action"]:
                    changed += 1
                    details.append(
                        dict(
                            date=k[0],
                            he=k[1],
                            model=model,
                            reference=ref,
                            action=row["action"],
                            reference_action=base["action"],
                            spread=row["spread"],
                            net_delta=delta,
                        )
                    )
            lo, hi = np.quantile(daily[samples].sum(axis=1), [0.025, 0.975])
            rows = list(book[model].values())
            results.append(
                dict(
                    model=model,
                    reference=ref,
                    days=n,
                    changed_hours=changed,
                    better_days=int((daily > 0).sum()),
                    worse_days=int((daily < 0).sum()),
                    net_delta=daily.sum(),
                    block_days=length,
                    bootstrap_lo=lo,
                    bootstrap_hi=hi,
                    **{
                        f"net_cost{c}": sum(r["gross"] - abs(r["position_mw"]) * c for r in rows)
                        for c in (0, 1, 3)
                    },
                )
            )
    return results, details
