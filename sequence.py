"""Small, daily refitted PyTorch LSTM with explicit dated windows, no random split."""

import numpy as np
import torch
from torch import nn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from chip import F, H, T, TARGET_SCALE, RAW_PER_CAD, encode_request, infer
from engine import FEATURES, DAY, matrix, cutoff

SEED, EPOCHS, LR, CLIP = 918, 24, 0.015, 6.0
QUANTILE, SELL_LIMIT = 0.90, 25.0


class SpreadLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(F, H, batch_first=True)
        self.head = nn.Linear(H, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1, :]).squeeze(-1)


def windows(rows):
    """Index by endpoint. Every step is an as-of snapshot for the same delivery hour."""
    lookup = {(r["date"], r["he"]): r for r in rows if "vintage" in r}
    result = {}
    for day, he in lookup:
        seq = [lookup.get((day - k * DAY, he)) for k in reversed(range(T))]
        if any(r is None for r in seq):
            continue  # a missing day never shortens or compresses a sequence
        if any(
            max(r["last_price_input_est"], r["grid_at_est"]) >= cutoff(r["date"]) for r in seq
        ):
            raise ValueError("Feature arrived too late")
        result[day, he] = matrix(seq, FEATURES)
    return result


def fit_fold(train, test, indexed, threshold):
    """The test rows need no labels. The scaler only sees eligible training windows."""
    day = test[0]["date"]
    if any(r["date"] != day for r in test):
        raise ValueError("One decision day per fold")
    if any(r["date"] > day - 2 * DAY or r["known"] >= cutoff(day) for r in train):
        raise ValueError("Training target was unavailable at decision time")

    def key(r):
        return r["date"], r["he"]

    eligible = [r for r in train if key(r) in indexed]
    if len(eligible) < 32 or any(key(r) not in indexed for r in test):
        raise ValueError(f"{day} needs 32 historical windows and seven consecutive feature days")
    x = np.stack([indexed[key(r)] for r in eligible])
    z = np.stack([indexed[key(r)] for r in test])
    scaler = StandardScaler().fit(x.reshape(-1, F))

    def standardize(a):
        b = (a - scaler.mean_) / scaler.scale_
        return np.clip(b, -CLIP, CLIP).astype(np.float32), int((np.abs(b) > CLIP).sum())

    x, clipped_train = standardize(x)
    z, clipped_test = standardize(z)
    y = torch.tensor([r["y"] / TARGET_SCALE for r in eligible], dtype=torch.float32)
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = SpreadLSTM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        loss = nn.SmoothL1Loss(beta=0.5)
        inputs = torch.from_numpy(x)
        for _ in range(EPOCHS):
            optimizer.zero_grad()
            err = loss(model(inputs), y)
            err.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            preds = (model(torch.from_numpy(z)) * TARGET_SCALE).tolist()
    # Use the same eligible endpoints for a tabular baseline and the risk overlay.
    tabular = matrix(eligible, FEATURES)
    outcomes = [r["y"] for r in eligible]

    def trees(loss_name):
        m = GradientBoostingRegressor(
            loss=loss_name,
            alpha=QUANTILE,
            n_estimators=40,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=12,
            random_state=SEED,
        )
        return m.fit(tabular, outcomes).predict(matrix(test, FEATURES)).tolist()

    baseline, q90 = trees("huber"), trees("quantile")
    state = {key: p.detach().tolist() for key, p in model.state_dict().items()}
    bundle = dict(
        date=str(day),
        columns=list(FEATURES),
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        state=state,
        n_train=len(eligible),
        last_label=str(max(r["known"] for r in eligible)),
        clipped_train=clipped_train,
        clipped_test=clipped_test,
        steps=T,
        hidden=H,
        target_scale=TARGET_SCALE,
        input_clip=CLIP,
        seed=SEED,
        epochs=EPOCHS,
        learning_rate=LR,
    )
    outputs = []
    for i, pred in enumerate(preds):
        veto = q90[i] > SELL_LIMIT
        words = encode_request(z[i], state, threshold, veto)
        raw, code = infer(words)
        outputs.append(
            dict(
                forecast=pred,
                comparator=baseline[i],
                q90=q90[i],
                veto=veto,
                fixed=raw / RAW_PER_CAD,
                raw=raw,
                code=code,
                words=words,
            )
        )
    return outputs, bundle
