"""Cross-check the trained model, board protocol, resource evidence and data clock."""

import csv
import json
import re
import unittest
from datetime import date

from board import packet, reply, unpack, golden_cases, crc8
from chip import ROM, RAW_PER_CAD, action, quantize, activation, infer, Q
from download import ROOT
from engine import load_data, panel, splits, DAY, cutoff
from paper import predict
from settle import score
from sequence import fit_fold, windows, SpreadLSTM


class TimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.g = load_data(ROOT / "data")
        cls.rows = panel(cls.p, cls.g)
        cls.idx = windows(cls.rows)

    def test_gap_stays_a_gap(self):
        self.assertNotIn((date(2026, 11, 12), 19), self.idx)
        self.assertIn((date(2026, 11, 13), 19), self.idx)
        self.assertEqual(self.idx[date(2026, 11, 13), 19].shape, (7, 12))

    def test_asof_inputs(self):
        sample = [dict(r) for r in self.rows]
        sample[-1]["grid_at_est"] = cutoff(sample[-1]["date"])
        with self.assertRaisesRegex(ValueError, "late"):
            windows(sample)

    def test_unavailable_labels(self):
        d, _, train, test = next(splits(self.rows, 1))
        train[-1] = dict(train[-1], known=cutoff(d))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            fit_fold(train, test, self.idx, 2)

    def test_no_target_data_needed(self):
        day = date(2026, 12, 22)
        prices = {k: v for k, v in self.p.items() if k[0] <= day - 2 * DAY}
        for he in range(17, 21):
            prev = self.p[day - DAY, he]
            prices[day - DAY, he] = {"da": prev["da"], "da_at": prev["da_at"]}
        result, frames, fit = predict(prices, self.g, day)
        self.assertEqual(len(frames), 4)
        self.assertEqual(fit["n_train"], 152)
        self.assertTrue(all("spread" not in r for r in result))
        # CPU kernels can differ slightly. Compare with small numerical tolerance.
        with (ROOT / "results/decisions.csv").open(encoding="utf-8") as file:
            actual = [
                float(r["forecast"])
                for r in csv.DictReader(file)
                if r["date"] == str(day) and r["model"] == "lstm"
            ]
        self.assertEqual(len(actual), 4)
        for r, v in zip(result, actual):
            self.assertAlmostEqual(r["forecast"], v, delta=0.02)

    def test_score_saved_actions(self):
        day = date(2026, 12, 22)
        rows = [
            dict(
                date=str(day),
                he=h,
                forecast=2.5,
                action="BID",
                fixed_action="BID",
                filtered_fixed_action="PASS",
            )
            for h in range(17, 21)
        ]
        scored = score(rows, self.p)
        self.assertEqual(len(scored), 20)
        self.assertAlmostEqual(scored[0]["net_cost1"], self.p[day, 17]["spread"] - 1)
        self.assertEqual(scored[2]["net_cost3"], 0)
        with self.assertRaises(ValueError):
            score(rows[:-1], self.p)

    def test_size(self):
        self.assertEqual(sum(p.numel() for p in SpreadLSTM().parameters()), 293)

    def test_missing_morning_rejected(self):
        d = date(2026, 12, 22)
        grid = self.g.copy()
        del grid[d, 19]
        with self.assertRaisesRegex(ValueError, "Missing or late"):
            predict(self.p, grid, d)


class BoardTests(unittest.TestCase):
    def test_fixed_range_and_gates(self):
        self.assertEqual(quantize(-8), -32768)
        with self.assertRaises(OverflowError):
            quantize(8)
        with self.assertRaises(ValueError):
            quantize(float("nan"))
        for x in (0, 1, 1000000, 1 << 33):
            self.assertEqual(activation(-x, False) + activation(x, False), Q)
            self.assertEqual(activation(-x, True), -activation(x, True))
        self.assertEqual([action(x, 2, False) for x in [-3, -2, 0, 2, 3]], [2, 0, 0, 0, 1])
        self.assertEqual(action(-3, 2, True), 0)
        self.assertEqual(action(3, 2, True), 1)

    def test_rom(self):
        path = ROOT / "hardware/rtl/activation.hex"
        self.assertEqual(tuple(int(v, 16) for v in path.read_text().splitlines()), ROM)

    def test_roundtrip_and_refusals(self):
        self.assertEqual(crc8(b"123456789"), 0xF4)
        self.assertEqual(len(packet([0] * 364, 255)), 732)
        msg = reply(19, -(1 << 38) + 1, 2)
        self.assertEqual(unpack(msg, 19), (-(1 << 38) + 1, 2))
        for damaged in (
            msg[:-1],
            msg[:-1] + bytes([msg[-1] ^ 1]),
            reply(18, 0, 0),
            reply(19, 0, 3),
        ):
            with self.assertRaises(ValueError):
                unpack(damaged, 19)

    def test_filtered_and_plain_match_rtl_reference(self):
        r = golden_cases(ROOT / "results/requests.json")
        with (ROOT / "results/decisions.csv").open(encoding="utf-8") as f:
            rows = {(v["date"], int(v["he"]), v["model"]): v for v in csv.DictReader(f)}
        self.assertEqual(len(r), 108)
        for v in r:
            key = v["date"], v["he"]
            for model, w in (("fixed_lstm", v["words"][:-1] + [0]), ("chip", v["words"])):
                raw, act = infer(w)
                row = rows[key + (model,)]
                self.assertAlmostEqual(raw / RAW_PER_CAD, float(row["forecast"]))
                self.assertEqual(row["action"], ("PASS", "BID", "OFFER")[act])

    def test_constraints_and_fit(self):
        content = (ROOT / "hardware/board/tang9k.cst").read_text()
        names = ["clk", "rst_n", "uart_rx_pin", "uart_tx_pin"] + [f"led_n[{i}]" for i in range(6)]
        self.assertEqual(
            dict(re.findall(r'IO_LOC "(.+?)" (\d+);', content)),
            dict(zip(names, map(str, [52, 3, 18, 17, 10, 11, 13, 14, 15, 16]))),
        )
        for name in names:
            level = "18" if name == "rst_n" or name.startswith("led") else "33"
            self.assertIn(f'IO_PORT "{name}" IO_TYPE=LVCMOS{level}', content)
        route = json.loads((ROOT / "hardware/release/route.json").read_text())
        self.assertGreaterEqual(next(iter(route["fmax"].values()))["achieved"], 27)
        for k in ("LUT4", "DFF", "BSRAM", "MULT18X18"):
            v = route["utilization"][k]
            self.assertLessEqual(v["used"], v["available"])


if __name__ == "__main__":
    unittest.main()
