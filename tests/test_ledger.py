"""Paper scorecard integrity checks using an archived delivery."""

import csv
import hashlib
import io
import json
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import settle
from download import ROOT
from engine import load_data
from ledger import aggregate, REPLAY, FORWARD
from paper import predict
from snapshot import write_csv


class LedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = predict(*load_data(ROOT / "data"), date(2026, 12, 22))[0]

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.run_dir = self.root / "demo"
        self.run_dir.mkdir()
        self.file = self.run_dir / "forecast.csv"
        write_csv(self.file, self.rows)
        self.audit = dict(
            mode=REPLAY,
            version="0.3",
            forecast_sha256=hashlib.sha256(self.file.read_bytes()).hexdigest(),
        )
        self.write_audit()

    def write_audit(self):
        (self.run_dir / "audit.json").write_text(json.dumps(self.audit))

    def settle_day(self):
        with (
            patch.object(sys, "argv", ["settle.py", str(self.run_dir)]),
            redirect_stdout(io.StringIO()),
        ):
            settle.main()

    def test_separate_and_score_once(self):
        self.assertEqual(aggregate(self.root, REPLAY), ([], ["2026-12-22"]))
        self.settle_day()
        self.settle_day()
        self.assertEqual(aggregate(self.root, FORWARD), ([], []))
        summary, pending = aggregate(self.root, REPLAY)
        self.assertFalse(pending)
        group = [r for r in summary if r["model"] == "lc_hmm" and r["cost"] == 1]
        self.assertEqual(len(group), 1)
        self.assertEqual(group[0]["days"], 1)
        with (ROOT / "results/decisions.csv").open() as stream:
            net = sum(
                float(r["net"])
                for r in csv.DictReader(stream)
                if r["date"] == "2026-12-22" and r["model"] == "lc_hmm"
            )
        self.assertAlmostEqual(group[0]["net"], net)
        shutil.copytree(self.run_dir, self.root / "repeat")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            aggregate(self.root, REPLAY)

    def test_after_cutoff_cannot_be_forward(self):
        self.audit.update(
            mode=FORWARD,
            received_by_utc="2026-12-21T13:45:00+00:00",
            recorded_utc="2026-12-21T14:00:00+00:00",
        )
        self.write_audit()
        with self.assertRaisesRegex(ValueError, "timestamp"):
            aggregate(self.root, FORWARD)

    def test_reject_modified_data(self):
        self.settle_day()
        next(self.run_dir.glob("score_*/settlement.csv")).write_text("edited")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            aggregate(self.root, REPLAY)
        self.file.write_bytes(self.file.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.settle_day()
