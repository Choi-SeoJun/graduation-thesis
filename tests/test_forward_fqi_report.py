import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from src.execution import Session
from src.fetch_market import write_csv
from src.forward_fqi_report import checked_replay, published_references
from src.forward_test import PUBLISHED, period_rows
from src.report import read
from src.server_train import greedy, replay_policy


class ForwardFqiReportTest(unittest.TestCase):
    def test_replayed_actions_preserve_positions_across_quarters(self):
        days = [date(2025,12,30), date(2026,1,2), date(2026,3,31), date(2026,4,1),
                date(2026,6,30), date(2026,7,1), date(2026,9,30)]
        sessions = [Session(day, previous, Decimal(100+i), Decimal(101+i), "open", True)
                    for i, (day, previous) in enumerate(zip(days[1:], days[:-1], strict=True))]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            replay_policy(folder, sessions, lambda d,h: (0., 1.) if d == days[0] else (1., 1.), greedy, False)
            path = folder / "ledger.csv"
            ledger = checked_replay(path, sessions, "fqi")
            whole,q1,q2,q3 = period_rows("X","market","fqi",ledger,None)
            self.assertEqual([r["trades"] for r in (whole,q1,q2,q3)], [2,1,0,1])
            self.assertEqual(q1["end_booked_krw"], q2["start_booked_krw"])
            self.assertEqual(q2["end_booked_krw"], q3["start_booked_krw"])
            original = read(path)
            for col,value in (("booked_equity","0"),("q_long","nan"),("q_cash","2"),("decision_day","2026-01-02")):
                with self.subTest(column=col):
                    rows = [dict(original[0],**{col:value}), *original[1:]]
                    write_csv(path, list(rows[0]), rows)
                    with self.assertRaises(ValueError):
                        checked_replay(path, sessions, "fqi")

    def test_reference_coverage_requires_all_matched_conditions_and_quarters(self):
        rows = read(PUBLISHED)
        self.assertEqual(len(published_references(rows)), 144)
        for corrupted in (rows[:-1], [*rows, rows[-1]], [dict(rows[0],period="Q4"), *rows[1:]]):
            with self.subTest(), self.assertRaises(ValueError):
                published_references(corrupted)
