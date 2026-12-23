"""Numerical, timing, replay, hardware interface and settlement checks."""

import csv
import itertools
import json
import math
import unittest
from datetime import date
from hashlib import sha256

import numpy as np

import hybrid
import hybrid_chip as hw
import regime
from board import crc8, golden_cases, packet
from download import ROOT, HOURS
from engine import DAY, cutoff, load_data, panel, splits
from fixed import decide
from paper import predict_all, replay_morning
from settle import score


def records(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class RegimeTests(unittest.TestCase):
    def test_forward_backward_matches_exhaustive_paths(self):
        transition = np.array([[0.96, 0.04], [0.16, 0.84]])
        likelihood = np.array([[0.3, 0.7], [0.1, 0.9], [0.99, 0.01], [0.8, 0.2]])
        for reset in ([True, False, False, False], [True, False, True, False]):
            gamma, counts = regime.expectation(likelihood, transition, reset)
            exact = np.zeros_like(gamma)
            trans = np.zeros_like(counts)
            total = 0
            for path in itertools.product([0, 1], repeat=len(reset)):
                weight = math.prod(
                    likelihood[t, k] * (0.5 if reset[t] else transition[path[t - 1], k])
                    for t, k in enumerate(path)
                )
                total += weight
                for t, k in enumerate(path):
                    exact[t, k] += weight
                    if not reset[t]:
                        trans[path[t - 1], k] += weight
            np.testing.assert_allclose(gamma, exact / total)
            np.testing.assert_allclose(counts, trans / total)

    def test_gap_and_filter_causality(self):
        obs = np.array([[0.15, 0.85], [0.21, 0.79], [0.12, 0.88], [0.1, 0.9]])
        a = np.array([[0.8, 0.2], [0.25, 0.75]])
        reset = [True, False, True, False]
        p = regime.forward(obs, a, reset)
        obs[-1] = [1, 0]
        np.testing.assert_allclose(p[:-1], regime.forward(obs, a, reset)[:-1])
        np.testing.assert_allclose(p[2], obs[2])

    def test_states_and_constant_history(self):
        x = [0] * 10 + [1500] * 10
        for values in [x, [20000] * 20]:
            m, filtered = regime.fit(values, [True] + [False] * 19)
            self.assertLessEqual(*m["means_z"])
            np.testing.assert_allclose(filtered.sum(axis=1), 1)
            np.testing.assert_allclose(np.sum(m["transition"], axis=1), 1)
            self.assertTrue(np.isfinite(filtered).all())
            if values == x:
                self.assertGreater(filtered[-1, 1], 0.9)
                self.assertLess(filtered[0, 1], 0.1)
        with self.assertRaises(ValueError):
            regime.fit([1] * 9, [True] * 9)
        with self.assertRaises(ValueError):
            regime.fit([float("nan")] * 10, [True] * 10)

    def test_ties_and_majority(self):
        row = dict.fromkeys(hybrid.COLUMNS, 0.0)
        ys = [-8, -4, -3, -2, 7, 12, 18, 99]
        train = [dict(row, date=i, y=y) for i, y in enumerate(ys)]
        diag, *_ = hybrid.classify(train, row)
        self.assertEqual(diag["neighbors"], "0|1|2|3|4|5|6")
        self.assertEqual(diag["lc"], -2)
        self.assertEqual(diag["negative"], 4)
        for t in [0, 1, 2, 20]:
            self.assertEqual(
                decide(diag["lc"], t),
                int(sum(y > t for y in ys[:7]) >= 4) - int(sum(y < -t for y in ys[:7]) >= 4),
            )


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.g = load_data(ROOT / "data")
        cls.rows = panel(cls.p, cls.g)
        cls.decisions = {
            (r["date"], int(r["he"]), r["model"]): r for r in records("results/decisions.csv")
        }
        cls.signals = records("results/signals.csv")
        cls.frames = json.loads((ROOT / "results/hybrid_requests.json").read_text())

    def test_only_eligible_neighbors_and_causal_parameters(self):
        self.assertEqual(len(self.signals), 108)
        for s in self.signals:
            day = date.fromisoformat(s["date"])
            dates = [date.fromisoformat(d) for d in s["neighbors"].split("|")]
            self.assertEqual(len(set(dates)), 7)
            neighbors = [self.p[d, int(s["he"])] for d in dates]
            self.assertTrue(all(d <= day - 2 * DAY for d in dates))
            self.assertTrue(all(p["known"] < cutoff(day) for p in neighbors))
            self.assertAlmostEqual(float(s["lc"]), np.median([p["spread"] for p in neighbors]))
            prob = float(s["p_high"])
            self.assertTrue(0 <= prob <= 1)
            self.assertAlmostEqual(
                float(s["hmm"]), prob * float(s["high_mean"]) + (1 - prob) * float(s["low_mean"])
            )
            self.assertAlmostEqual(
                float(s["hybrid"]), sum(float(s[k]) for k in ("lc", "hmm", "lstm")) / 3
            )

    def test_inputs_only_no_unpublished_outcomes(self):
        day = date(2026, 12, 15)
        p = {k: v for k, v in self.p.items() if k[0] <= day - 2 * DAY}
        for h in HOURS:
            prev = self.p[day - DAY, h]
            p[day - DAY, h] = dict(da=prev["da"], da_at=prev["da_at"])
        grid = {k: v for k, v in self.g.items() if k[0] <= day}
        forecasts, _, _, frames, model = predict_all(p, grid, day)
        self.assertEqual(model["training_dates"][-1], "2026-12-13")
        for v, f in zip(forecasts, frames, strict=True):
            self.assertEqual(len(f["words"]), hw.TOTAL)
            for key in hybrid.MODELS:
                r = self.decisions[str(day), v["he"], key]
                self.assertAlmostEqual(v[key], float(r["forecast"]), delta=0.02)
                self.assertEqual(v[key + "_action"], r["action"])
        saved = score(forecasts, self.p)
        for v in saved:
            if v["model"] == "pass":
                continue
            self.assertAlmostEqual(
                v["net_cost1"], float(self.decisions[v["date"], v["he"], v["model"]]["net"])
            )
        forecasts[0]["lc_hmm_action"] = "INVALID"
        with self.assertRaises(ValueError):
            score(forecasts, self.p)

    def test_invalid_and_withheld_features(self):
        day, _, train, test = next(splits(self.rows, 1))
        context = [r for r in self.rows if r["date"] in (day - DAY, day)]
        lstm = [dict(words=[0] * 364, forecast=1) for _ in test]
        with self.assertRaisesRegex(ValueError, "unavailable"):
            hybrid.fold(train + [test[0]], context, lstm)
        with self.assertRaisesRegex(ValueError, "Late"):
            hybrid.fold(train, [dict(context[0], grid_at_est=cutoff(day))] + context[1:], lstm)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            hybrid.fold(train + [train[0]], context, lstm)
        with self.assertRaisesRegex(ValueError, "complete"):
            hybrid.fold(train, context[:-1], lstm)
        _, state = hybrid.fold(train[:-1], context, lstm)
        self.assertTrue(state["reset_before_context"])
        self.assertNotIn(str(day - 2 * DAY), state["training_dates"])
        # Mutating outcome fields of the context must never affect a forecast.
        expected = hybrid.fold(train, context, lstm)
        self.assertEqual(
            hybrid.fold(train, [dict(r, y=1e9, da=-1e9, rt=1e9) for r in context], lstm), expected
        )

    def test_matched_net_comparisons(self):
        for r in records("results/comparisons.csv"):
            pairs = [
                (v, self.decisions[d, h, r["reference"]])
                for (d, h, m), v in self.decisions.items()
                if m == r["model"]
            ]
            self.assertEqual(len(pairs), 108)
            self.assertEqual(
                sum(a["action"] != b["action"] for a, b in pairs), int(r["changed_hours"])
            )
            self.assertAlmostEqual(
                sum(float(a["net"]) - float(b["net"]) for a, b in pairs), float(r["net_delta"])
            )
            for cost in [0, 1, 3]:
                self.assertAlmostEqual(
                    sum(float(a["gross"]) - cost * (a["action"] != "PASS") for a, _ in pairs),
                    float(r[f"net_cost{cost}"]),
                )

    def test_frozen_morning(self):
        folder = ROOT / "examples/2026-12-24"
        audit = json.loads((folder / "audit.json").read_text())
        self.assertEqual(audit["mode"], "archived replay")
        self.assertEqual(
            sha256((folder / "forecast.csv").read_bytes()).hexdigest(), audit["forecast_sha256"]
        )
        for name, digest in audit["morning_sha256"].items():
            self.assertEqual(sha256((folder / name).read_bytes()).hexdigest(), digest)
        p, g = self.p.copy(), self.g.copy()
        day = date(2026, 12, 24)
        replay_morning(p, g, day, folder)
        self.assertNotIn((day, 17), p)
        result = predict_all(p, g, day)[0]
        for original, now in zip(records(folder / "forecast.csv"), result, strict=True):
            for key in hybrid.MODELS:
                self.assertAlmostEqual(float(original[key]), now[key], delta=0.02)
        with self.assertRaisesRegex(ValueError, "morning snapshot"):
            replay_morning(p, g, day - DAY, folder)

    def test_extended_packets(self):
        for mode, k, scale in [
            ("pair", "fixed_lc_hmm", hw.PAIR_PER_CAD),
            ("hybrid", "fixed_hybrid", hw.PER_CAD),
        ]:
            frames = golden_cases(ROOT / "results/hybrid_requests.json", mode)
            self.assertEqual(len(frames), 108)
            for f in frames:
                r = self.decisions[f["date"], f["he"], k]
                self.assertAlmostEqual(f["raw"] / scale, float(r["forecast"]))
                self.assertEqual(r["action"], ("PASS", "BID", "OFFER")[f["code"]])
            msg = packet(frames[0]["words"], 33)
            self.assertEqual(msg[:3], bytes.fromhex("a75b21"))
            self.assertEqual(len(msg), 1916)
            self.assertEqual(crc8(msg[1:-1]), msg[-1])

    def test_log_interpolation(self):
        rom = (ROOT / "hardware/rtl/log1p.hex").read_text()
        self.assertEqual(tuple(int(x, 16) for x in rom.splitlines()), hw.LOG)
        err = max(
            abs(math.log1p(i / hw.X) - hw.distance_term(i) / 16384) for i in range(12 * hw.X + 1)
        )
        self.assertLess(err, 0.0001)

    def test_reject_bad_frames(self):
        for addr, value in [
            (363, 2),
            (364, 6),
            (364, 65),
            (365, -2),
            (366, 0),
            (367, 16384),
            (368, 16385),
            (369, -1),
            (372, 12289),
            (380, -12289),
        ]:
            words = self.frames[0]["words"].copy()
            words[addr] = value
            with self.assertRaises(ValueError):
                hw.hybrid_infer(words)
        with self.assertRaises(OverflowError):
            hw.quantize_price(2048)
