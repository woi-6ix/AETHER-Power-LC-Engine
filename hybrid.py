"""Same-hour Lorentzian classification, daily grid regimes and fixed-weight blends."""

import math
from collections import defaultdict

import numpy as np

import hybrid_chip as hw
import regime
from download import HOURS
from engine import DAY, cutoff, matrix

COLUMNS = (
    "weekend",
    "da_d1",
    "spread_d2",
    "mean7",
    "residual_mw",
    "residual_ramp_mw",
    "wind_mw",
    "nuclear_outage_mw",
)
MODELS = (
    "hour_mean",
    "hour_median",
    "euclidean",
    "lc",
    "hmm",
    "lc_hmm",
    "fixed_lc_hmm",
    "lstm_lc",
    "lstm_hmm",
    "hybrid",
    "fixed_hybrid",
)


def classify(history, query):
    """Exact log-distance kNN. The median exceeds a hurdle iff a majority do."""
    x = matrix(history, COLUMNS)
    if not hw.K <= len(x) <= hw.CAP:
        raise ValueError("Invalid neighbor pool size")
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1
    z = np.clip((x - center) / scale, -6, 6)
    target = np.clip((matrix([query], COLUMNS)[0] - center) / scale, -6, 6)
    y = np.array([r["y"] for r in history])
    dist = np.log1p(np.abs(z - target)).sum(axis=1)
    if not np.isfinite(dist).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite LC input")
    indices = np.argsort(dist, kind="stable")[: hw.K]
    neighbors = y[indices]
    info = dict(
        lc=float(np.median(neighbors)),
        positive=int((neighbors > 0).sum()),
        negative=int((neighbors < 0).sum()),
        neighbors="|".join(str(history[i]["date"]) for i in indices),
        distances="|".join(f"{dist[i]:.8f}" for i in indices),
    )
    return info, z, target, dict(center=center.tolist(), scale=scale.tolist())


def group(rows):
    days = defaultdict(dict)
    for r in rows:
        d, h = r["date"], r["he"]
        if h not in HOURS or h in days[d]:
            raise ValueError("Unexpected or duplicate hour")
        if max(r["grid_at_est"], r["last_price_input_est"]) >= cutoff(d):
            raise ValueError("Late feature in hybrid input")
        days[d][h] = r
    return days


def pressure(rows):
    return math.fsum(rows[h]["residual_mw"] + rows[h]["nuclear_outage_mw"] for h in HOURS) / len(
        HOURS
    )


def fold(train, context, lstm):
    """Fit using complete labelled evenings. Context contains D-1 and D features only."""
    recent = group(context)
    day = max(recent)
    if (
        set(recent) != {day - DAY, day}
        or any(len(r) != len(HOURS) for r in recent.values())
        or len(lstm) != len(HOURS)
    ):
        raise ValueError("Two complete consecutive context days required")
    if any(r["date"] > day - 2 * DAY or r["known"] >= cutoff(day) for r in train):
        raise ValueError("Hybrid training label unavailable at cutoff")
    history = group(train)
    dates = sorted(d for d in history if len(history[d]) == len(HOURS))[-hw.CAP :]
    reset = [i == 0 or d != dates[i - 1] + DAY for i, d in enumerate(dates)]
    state, filtered = regime.fit([pressure(history[d]) for d in dates], reset)
    spreads = np.array([[history[d][h]["y"] for h in HOURS] for d in dates])
    if not np.isfinite(spreads).all():
        raise ValueError("Non-finite spread")
    means = regime.state_prices(filtered, spreads)
    gap = dates[-1] != day - 2 * DAY
    levels = [pressure(recent[d]) for d in sorted(recent)]
    post, evidence = regime.project(state, levels, gap)
    state.update(
        date=str(day),
        training_dates=list(map(str, dates)),
        columns=COLUMNS,
        k=hw.K,
        hour_scalers={},
        state_prices=means.tolist(),
        pressure_mw=levels,
        reset_before_context=gap,
        posterior=post.tolist(),
        evidence=evidence.tolist(),
    )
    prior = None if gap else state["last_filtered"][1]
    transitions = [v[1] for v in state["transition"]]
    result = []
    for i, (h, model) in enumerate(zip(HOURS, lstm, strict=True)):
        pool = [history[d][h] for d in dates]
        detail, z, query, scaler = classify(pool, recent[day][h])
        state["hour_scalers"][str(h)] = scaler
        base, lc, hmm = model["forecast"], detail["lc"], float(post[-1] @ means[:, i])
        words = hw.encode(
            model["words"], z, query, spreads[:, i], prior, transitions, evidence, means[:, i]
        )
        raw, code = hw.hybrid_infer(words)
        pair_raw, pair_code = hw.hybrid_infer(hw.pair_only(words))
        qlc, qp, qhmm = hw.components(words)
        # Matched controls use the exact same dates, scaling and hour as the candidates.
        nearest = np.argsort(((z - query) ** 2).sum(axis=1), kind="stable")[: hw.K]
        forecasts = dict(
            hour_mean=float(spreads[:, i].mean()),
            hour_median=float(np.median(spreads[:, i])),
            euclidean=float(np.median(spreads[nearest, i])),
            lc=lc,
            hmm=hmm,
            lc_hmm=(lc + hmm) / 2,
            fixed_lc_hmm=pair_raw / hw.PAIR_PER_CAD,
            lstm_lc=(base + lc) / 2,
            lstm_hmm=(base + hmm) / 2,
            hybrid=(base + lc + hmm) / 3,
            fixed_hybrid=raw / hw.PER_CAD,
        )
        diag = dict(
            date=str(day),
            he=h,
            n_days=len(dates),
            last_train=str(dates[-1]),
            pressure_mw=levels[-1],
            p_high=float(post[-1, 1]),
            low_mean=float(means[0, i]),
            high_mean=float(means[1, i]),
            **detail,
            hmm=hmm,
            lstm=base,
            hybrid=forecasts["hybrid"],
            lc_hmm=forecasts["lc_hmm"],
            fixed_lc_hmm=forecasts["fixed_lc_hmm"],
            fixed_lc=qlc / hw.PRICE,
            fixed_p_high=qp / hw.P,
            fixed_hmm=qhmm / (hw.PRICE * hw.P),
            fixed_hybrid=forecasts["fixed_hybrid"],
        )
        frame = dict(
            date=str(day),
            he=h,
            words=words,
            raw=raw,
            code=code,
            pair_raw=pair_raw,
            pair_code=pair_code,
        )
        result.append((forecasts, diag, frame))
    return result, state
