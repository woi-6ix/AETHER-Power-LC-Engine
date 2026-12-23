"""AETHER. Historical replay only. No orders, account access, or live endpoint."""

import csv
import math
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from download import HOURS
from fixed import decide, replay
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

EST = timezone(timedelta(hours=-5))
TORONTO = ZoneInfo("America/Toronto")
DAY = timedelta(days=1)
ALPHA = 50.0
PRICE = ("weekend", "he18", "he19", "he20", "da_d1", "spread_d2", "spread_d7", "mean7")
GRID = ("residual_mw", "residual_ramp_mw", "wind_mw", "nuclear_outage_mw")
FEATURES = PRICE + GRID
NAMES = {
    "hybrid": "LSTM + LC + HMM",
    "fixed_hybrid": "Fixed LSTM + LC + HMM",
    "lc": "Lorentzian classifier",
    "euclidean": "Euclidean kNN",
    "hour_mean": "Matched hourly mean",
    "hour_median": "Matched hourly median",
    "hmm": "Grid HMM",
    "lc_hmm": "LC + HMM",
    "fixed_lc_hmm": "Fixed LC + HMM",
    "lstm_lc": "LSTM + LC",
    "lstm_hmm": "LSTM + HMM",
    "lstm": "LSTM",
    "fixed_lstm": "Fixed LSTM",
    "guard": "LSTM + sell filter",
    "chip": "Fixed LSTM + sell filter",
    "aligned": "Grid trees · LSTM rows",
    "zero": "Zero spread",
    "mean7": "7-day mean",
    "long": "Price ridge · longer history",
    "price": "Price ridge · matched",
    "grid": "Grid ridge",
    "ptree": "Price trees",
    "trees": "Grid trees",
    "offer": "Always offer",
    "bid": "Always bid",
}
ACTIONS = {1: "BID", -1: "OFFER", 0: "PASS"}


def cutoff(day):
    """09:00 Eastern prevailing time on D-1, as naive fixed EST to match report stamps."""
    return datetime.combine(day - DAY, time(9), TORONTO).astimezone(EST).replace(tzinfo=None)


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        result = {}
        for row in csv.DictReader(f):
            key = date.fromisoformat(row["date"]), int(row["he"])
            if key in result:
                raise ValueError(f"Duplicate key {key} in {path}")
            result[key] = row
        return result


def num(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Invalid {key}")
    return value


def load_data(folder):
    prices = read_table(folder / "toronto.csv")
    grid = read_table(folder / "ontario.csv")
    for (day, h), p in prices.items():
        p["da"] = num(p, "da")
        p["rt"] = math.fsum(num(p, f"rt{i:02d}") for i in range(1, 13)) / 12
        p["spread"] = p["rt"] - p["da"]
        p["da_at"] = datetime.fromisoformat(p["da_est"])
        p["known"] = max(
            p["da_at"], datetime.fromisoformat(p["rt_est"]), datetime.combine(day, time(h))
        )
    for (day, h), g in grid.items():
        g["known"] = max(datetime.fromisoformat(g[k]) for k in ("created_est", "posted_est"))
        g["residual_mw"] = num(g, "demand_mw") - num(g, "wind_mw") - num(g, "solar_mw")
    return prices, grid


def features(day, h, prices, grid):
    """Use only earlier prices and a pre-auction physical forecast for the target hour."""
    gate = cutoff(day)
    previous = prices.get((day - DAY, h))
    history = [prices.get((day - k * DAY, h)) for k in range(2, 9)]
    if not previous or any(r is None for r in history):
        return None
    latest = max(previous["da_at"], *(r["known"] for r in history))
    if latest >= gate:
        return None  # e.g. a corrected report with no usable earlier version
    s = [r["spread"] for r in history]
    values = [
        int(day.weekday() >= 5),
        int(h == 18),
        int(h == 19),
        int(h == 20),
        previous["da"],
        s[0],
        s[5],
        math.fsum(s) / len(s),
    ]
    f = dict(zip(PRICE, values))
    f.update(date=day, he=h, cutoff_est=gate, last_price_input_est=latest)
    now, prior = grid.get((day, h)), grid.get((day, h - 1))
    vintage_limit = datetime.combine(day - DAY, time(7, 30))
    if (
        now
        and prior
        and now["filename"] == prior["filename"]
        and max(now["known"], prior["known"]) <= vintage_limit < gate
    ):
        f.update(
            residual_mw=now["residual_mw"],
            residual_ramp_mw=now["residual_mw"] - prior["residual_mw"],
            wind_mw=num(now, "wind_mw"),
            nuclear_outage_mw=num(now, "nuclear_outage_mw"),
            grid_at_est=now["known"],
            vintage=now["filename"],
        )
    return f


def panel(prices, grid):
    rows = []
    for (day, h), p in sorted(prices.items()):
        f = features(day, h, prices, grid)
        if f is not None:
            # Keep the label and original fields outside the explicit feature lists.
            rows.append(
                dict(
                    **f,
                    y=p["spread"],
                    known=p["known"],
                    da=p["da"],
                    rt=p["rt"],
                    flag_mask=int(p["flag_mask"]),
                )
            )
    return rows


def matrix(rows, columns):
    return np.asarray([[row[c] for c in columns] for row in rows], dtype=float)


def train_ridge(train, test, columns):
    scaler = StandardScaler()
    x = scaler.fit_transform(matrix(train, columns))
    z = scaler.transform(matrix(test, columns))
    model = Ridge(alpha=ALPHA, solver="svd").fit(x, np.asarray([r["y"] for r in train]))
    return model.predict(z), model, scaler, z


def splits(rows, horizon):
    if horizon < 1:
        raise ValueError("Evaluation horizon must be positive")
    by_day = defaultdict(list)
    for r in rows:
        if "vintage" in r:
            by_day[r["date"]].append(r)
    days = sorted(day for day, v in by_day.items() if sorted(r["he"] for r in v) == list(HOURS))
    if len(days) < horizon + 11:
        raise ValueError("Need at least 11 prior forecast days plus the test horizon.")
    for day in days[-horizon:]:
        # D-1 evening has not happened yet. Exclude it even if a clock is malformed.
        train = [r for r in rows if r["date"] <= day - 2 * DAY and r["known"] < cutoff(day)]
        matched = [r for r in train if "vintage" in r]
        if len(matched) < 40:
            raise ValueError("Fewer than 40 training rows for the matched comparison.")
        yield day, train, matched, by_day[day]


def walk(rows, horizon=21, threshold=2.0, cost=1.0):
    if not (0 <= threshold < 128 and 0 <= cost < 10000):
        raise ValueError("Use a finite, nonnegative threshold below 128 and cost below 10000")
    decisions, vectors, audit, weights = [], [], [], []
    for day, train, matched, test in splits(rows, horizon):
        benchmark = [r["mean7"] for r in test]
        long = train_ridge(train, test, PRICE)[0]
        price = train_ridge(matched, test, PRICE)[0]
        grid, model, scaler, z = train_ridge(matched, test, FEATURES)

        def boosted(columns):
            tree = GradientBoostingRegressor(
                loss="huber",
                learning_rate=0.05,
                n_estimators=40,
                max_depth=2,
                min_samples_leaf=12,
                random_state=918,
            )
            tree.fit(matrix(matched, columns), [r["y"] for r in matched])
            return tree.predict(matrix(test, columns))

        trees = boosted(FEATURES)
        ptree = boosted(PRICE)
        predictions = dict(
            zero=[0.0] * len(test),
            mean7=benchmark,
            long=long,
            price=price,
            grid=grid,
            ptree=ptree,
            trees=trees,
            offer=None,
            bid=None,
        )
        audit.append(
            dict(
                date=day,
                cutoff_est=cutoff(day),
                last_training_day=max(r["date"] for r in matched),
                latest_label_est=max(r["known"] for r in train),
                n_long=len(train),
                n_matched=len(matched),
                grid_at_est=test[0]["grid_at_est"],
                latest_price_input_est=max(r["last_price_input_est"] for r in test),
            )
        )
        weights.append(
            dict(
                date=str(day),
                columns=list(FEATURES),
                mean=scaler.mean_.tolist(),
                scale=scaler.scale_.tolist(),
                bias=float(model.intercept_),
                weights=model.coef_.tolist(),
            )
        )
        for i, r in enumerate(test):
            quantized, vector = replay(z[i], model.coef_, model.intercept_, threshold)
            vectors.append(vector)
            for key, preds in predictions.items():
                if preds is None:
                    pred = None
                    side = -1 if key == "offer" else 1
                else:
                    pred = float(preds[i])
                    side = decide(pred, threshold)
                gross = side * r["y"]  # 1 MW for one hour, full clearing assumed
                decisions.append(
                    dict(
                        date=str(day),
                        he=r["he"],
                        model=key,
                        da=r["da"],
                        rt=r["rt"],
                        spread=r["y"],
                        forecast=pred,
                        action=ACTIONS[side],
                        position_mw=side,
                        gross=gross,
                        net=gross - abs(side) * cost,
                        rt_flag_mask=r["flag_mask"],
                        fixed_score=quantized if key == "grid" else "",
                        fixed_action={0: "PASS", 1: "BID", 2: "OFFER"}[vector[-1]]
                        if key == "grid"
                        else "",
                    )
                )
    return decisions, vectors, audit, weights


def summarize(decisions):
    summary = []
    for key in NAMES:
        rows = [r for r in decisions if r["model"] == key]
        if not rows:
            continue
        trades = [r for r in rows if r["position_mw"]]
        daily = defaultdict(float)
        for r in rows:
            daily[r["date"]] += r["net"]
        equity = np.cumsum([0.0, *[daily[k] for k in sorted(daily)]])
        errors = [abs(r["spread"] - r["forecast"]) for r in rows if r["forecast"] is not None]
        mae = float(np.mean(errors)) if errors else None
        signs = [
            np.sign(r["spread"]) == np.sign(r["forecast"])
            for r in rows
            if r["forecast"] is not None and r["spread"] != 0
        ]
        summary.append(
            dict(
                model=key,
                n=len(rows),
                mae=mae,
                rmse=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
                direction_accuracy=float(np.mean(signs)) if signs else None,
                win_fraction=sum(r["net"] > 0 for r in trades) / len(trades) if trades else None,
                trades=len(trades),
                bid=sum(r["position_mw"] == 1 for r in trades),
                offer=sum(r["position_mw"] == -1 for r in trades),
                gross=sum(r["gross"] for r in rows),
                net=sum(r["net"] for r in rows),
                max_daily_drawdown=float(np.max(np.maximum.accumulate(equity) - equity)),
                worst_day=min(daily.values()),
                best_day=max(daily.values()),
            )
        )
    return summary
