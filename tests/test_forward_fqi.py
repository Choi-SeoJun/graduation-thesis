import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import forward_fqi
from src.execution import Dividend, Session, run_account
from src.market_data import FEATURES
from src.news_schema import NEWS
from src.report import read


def sessions(dates):
    return [Session(current, previous, Decimal(10000), Decimal(10000), "open", True)
            for previous, current in zip(dates, dates[1:])]


def row(day, event):
    return {"date": str(day), **dict.fromkeys(FEATURES, 1), **dict.fromkeys(NEWS, 0),
            "contract_signed": event, "target_up_5": "unusable", "next_open": "unusable"}


class ForwardFQITest(unittest.TestCase):
    def test_contemporaneous_projection_and_unchanged_year_boundary(self):
        days = list(map(date.fromisoformat, ["2024-12-26","2024-12-27","2024-12-30",
                                             "2025-01-02","2025-12-30","2026-01-02","2026-09-30"]))
        old_rows = [row(d, i) for i,d in enumerate(days[1:5])]
        prices = old_rows + [row(d, 0) for d in days[5:]]
        history, test = sessions(days[:5]), sessions(days[4:])
        events = {r["date"]: r for r in old_rows[2:]}
        training, decisions = forward_fqi.observations(history, test, old_rows[:2], old_rows, prices, events)
        self.assertEqual(list(training), days[1:5])
        self.assertEqual([r["date"] for r in decisions], [str(days[4]), str(days[5])])
        self.assertEqual(decisions[0]["contract_signed"], 3)
        self.assertNotIn("contract_signed", decisions[1])
        self.assertEqual(set(decisions[0]), {"date", *FEATURES, *NEWS})
        self.assertTrue(all(set(r) == set(decisions[0]) for r in training.values()))
        with self.assertRaises(ValueError):
            forward_fqi.observations(history, test, old_rows[:2], old_rows, prices[1:], events)
        with self.assertRaises(ValueError):
            stale = [dict(old_rows[0], ret_5=2), *old_rows[1:]]
            forward_fqi.observations(history, test, old_rows[:2], stale, prices, events)

    def test_cross_year_dividend_unlocks_at_disclosure_and_payment(self):
        days = list(map(date.fromisoformat, ["2024-12-25","2024-12-26","2024-12-27","2024-12-30",
                                             "2025-01-31","2025-02-03","2025-04-18","2025-12-30"]))
        history = sessions(days)
        from dataclasses import replace
        history[1] = replace(history[1], dividends=(Dividend(None,None,None),))
        expanded = forward_fqi.training_rights("005930", history)
        self.assertEqual(history[1].dividends, (Dividend(None,None,None),))
        self.assertEqual(expanded[1].dividends[0].per_share, Decimal(363))
        ledger = run_account(expanded, {days[0]: True, days[1]: False})
        self.assertEqual([e.pending_rights for e in ledger[1:5]], [1,1,1,0])
        self.assertEqual(ledger[4].receivable, ledger[0].shares * 363)
        self.assertEqual(ledger[5].paid_dividend, ledger[4].receivable)
        self.assertIs(forward_fqi.training_rights("035420", history), history)

    def test_same_actions_for_each_condition_and_last_decision_within_history(self):
        days = list(map(date.fromisoformat, ["2024-12-30","2025-01-02","2025-01-03","2025-12-26",
                                             "2025-12-29","2025-12-30","2026-01-02","2026-09-30"]))
        history, future = sessions(days[:6]), sessions(days[5:])
        training = {s.day: row(s.day,0) for s in history}
        decisions = [row(s.previous_session,0) for s in future]
        traced = {}
        def fixed(history_arg, by_day, transitions, observed, columns, seed):
            self.assertEqual(max(by_day), date(2025,12,30))
            self.assertIs(traced.setdefault(seed, transitions), transitions)
            self.assertEqual(len(transitions), len(history)-2)
            self.assertIsNone(transitions[-1].end)
            self.assertEqual(transitions[-1].steps, 2)
            return {(date.fromisoformat(r["date"]),held): (0.,1.) for r in observed for held in (True,False)}
        with TemporaryDirectory() as tmp, patch.object(forward_fqi, "q_scores", side_effect=fixed):
            work = Path(tmp)
            forward_fqi.fit_accounts(work, history, training, future, decisions)
            self.assertEqual(len(list(work.rglob("ledger.csv"))), 15)
            for table in work.rglob("ledger.csv"):
                ledger = read(table)
                self.assertEqual([r["order"] for r in ledger], ["buy","sell"])
                self.assertEqual(ledger[0]["decision_day"], "2025-12-30")
