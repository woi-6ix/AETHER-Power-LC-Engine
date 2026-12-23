"""Regression tests run offline using the frozen starter data."""

import csv
import unittest
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta

from download import ROOT
from engine import FEATURES, cutoff, features, load_data, panel, splits, summarize, walk
from fixed import MAX, MIN, SCALE, decide, encode, packed, replay
from forecasts import select_vintages
from snapshot import real_time


class MarketDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices, cls.grid = load_data(ROOT / "data")

    def test_snapshot(self):
        self.assertEqual(len(self.prices), 360)
        self.assertEqual(len(self.grid), 48 * 5)
        with (ROOT / "data/sources.csv").open(encoding="utf-8") as f:
            reports = list(csv.DictReader(f))
        self.assertEqual(len({r["file"] for r in reports}), 498)
        self.assertEqual(sum(int(p["flag_mask"]) != 0 for p in self.prices.values()), 6)

    def test_report_clock(self):
        self.assertEqual(cutoff(date(2026, 10, 31)), datetime(2026, 10, 30, 8))
        self.assertEqual(cutoff(date(2026, 11, 2)), datetime(2026, 11, 1, 9))

    def test_known_price_hour(self):
        p = self.prices[date(2026, 12, 15), 19]
        self.assertAlmostEqual(p["da"], 59.59)
        self.assertAlmostEqual(p["rt"], 144.85083333333)
        self.assertAlmostEqual(p["spread"], 85.26083333333)

    def test_broken_interval_sets_rejected(self):
        for numbers in [list(range(1, 12)), list(range(1, 12)) + [1]]:
            tags = "".join(
                f"<IntervalPrice><Interval>{i}</Interval><ZonalPrice>1</ZonalPrice><FlagNo>0</FlagNo></IntervalPrice>"
                for i in numbers
            )
            xml = ET.fromstring(
                f"<DocBody><DELIVERYHOUR>18</DELIVERYHOUR><TransactionZone><ZoneName>TORONTO:HUB</ZoneName>{tags}</TransactionZone></DocBody>"
            )
            with self.assertRaisesRegex(ValueError, "12 distinct"):
                real_time(xml, 18)

    def test_forecast_selection_skips_late_issue(self):
        def entry(v, when):
            return f'<a href="PUB_Adequacy3_20261201_v{v}.xml">item</a>  30-Nov-2026 {when}  161K'

        html = entry(66, "05:27") + entry(67, "09:08")
        d = date(2026, 12, 1)
        self.assertTrue(select_vintages(html, d, d)[str(d)][1].endswith("_v66.xml"))
        self.assertEqual(select_vintages(entry(67, "09:08"), d, d), {})

    def test_mutating_unavailable_prices_leaves_features_unchanged(self):
        day = date(2026, 12, 15)
        before = features(day, 19, self.prices, self.grid)
        prices = self.prices.copy()
        prices[day, 19] = dict(prices[day, 19], da=500, rt=500, spread=0)
        prior = (day - timedelta(days=1), 19)
        prices[prior] = dict(prices[prior], rt=-800, spread=-900)
        self.assertEqual(features(day, 19, prices, self.grid), before)
        # Observe that changing an older, usable price DOES change features.
        usable = (day - timedelta(days=2), 19)
        prices[usable] = dict(prices[usable], spread=-100)
        self.assertNotEqual(features(day, 19, prices, self.grid), before)

    def test_correction_is_excluded_until_available(self):
        self.assertIsNone(features(date(2026, 10, 23), 18, self.prices, self.grid))
        self.assertIsNotNone(features(date(2026, 10, 24), 18, self.prices, self.grid))

    def test_forecast_after_cutoff_is_ineligible(self):
        d = date(2026, 12, 1)
        grid = self.grid.copy()
        grid[d, 19] = dict(grid[d, 19], known=datetime(2026, 11, 30, 10))
        self.assertNotIn("vintage", features(d, 19, self.prices, grid))

    def test_daily_training_split(self):
        folds = list(splits(panel(self.prices, self.grid), 27))
        self.assertEqual(len(folds), 27)
        self.assertEqual(len(folds[0][2]), 80)
        self.assertEqual(len(folds[-1][2]), 184)
        for day, train, matched, test in folds:
            self.assertEqual(len(test), 4)
            self.assertTrue(
                all(
                    r["known"] < cutoff(day) and r["date"] <= day - timedelta(days=2)
                    for r in train
                )
            )
            self.assertTrue(all(r["grid_at_est"] < r["cutoff_est"] for r in test + matched))
            self.assertTrue(
                all(r["last_price_input_est"] < r["cutoff_est"] for r in test + train)
            )
            self.assertTrue(
                all(key not in FEATURES for key in ("da", "rt", "y", "known", "flag_mask"))
            )

    def test_trading_sides_and_friction(self):
        results, vectors, _, _ = walk(panel(self.prices, self.grid), horizon=1)
        self.assertEqual(len(vectors), 4)
        for d in results:
            self.assertAlmostEqual(
                d["net"], d["position_mw"] * (d["rt"] - d["da"]) - abs(d["position_mw"])
            )
        summary = {r["model"]: r for r in summarize(results)}
        self.assertEqual(summary["zero"]["net"], 0)
        self.assertAlmostEqual(summary["bid"]["net"] + summary["offer"]["net"], -8)
        self.assertIsNone(summary["offer"]["mae"])


class FixedPointTests(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual([decide(v, 2) for v in (-3, -2, 0, 2, 3)], [-1, 0, 0, 0, 1])

    def test_range_checks(self):
        self.assertEqual(encode(-128), MIN)
        self.assertEqual(encode(MAX / SCALE), MAX)
        with self.assertRaises(OverflowError):
            encode(128)
        with self.assertRaises(ValueError):
            encode(float("nan"))

    def test_signed_accumulation(self):
        value, vector = replay([1.5] * 12, [-1.0] * 12, 1, 2)
        self.assertEqual(value, -17)
        self.assertEqual(vector[-1], 2)
        self.assertEqual(packed([MIN] * 13, [MIN] * 13, 0)[-2], 13 * (MIN**2))


if __name__ == "__main__":
    unittest.main()
