import unittest
from copy import deepcopy
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from src.execution import Session
from src.holdout_fqi import decision_rows, fit_accounts
from src.market_data import FEATURES
from src.news_schema import CONDITIONS, CONTRACT, EARNINGS, UNION_CONTRACT
from src.report import read


def sample():
    close, first, second, third = dates = ["2024-12-30", "2025-01-02", "2025-01-03", "2025-01-06"]
    news_fields = (*CONTRACT, *UNION_CONTRACT, *EARNINGS)
    past = [{"date": close, **dict.fromkeys(FEATURES, 1.0), **dict.fromkeys(news_fields, 0)}]
    prices = [{"date": day, **dict.fromkeys(FEATURES, float(i + 1))} for i, day in enumerate(dates)]
    sessions = [SimpleNamespace(previous_session=date.fromisoformat(before), day=date.fromisoformat(after))
                for before, after in zip(dates, dates[1:])]
    news = {day: dict.fromkeys(news_fields, 0) for day in dates[1:]}
    past[0][CONTRACT[0]] = 2
    news[first][CONTRACT[0]] = 5
    return past, prices, sessions, news


class FQIHoldoutBoundaryTest(unittest.TestCase):
    def test_historical_only_exploration_and_matched_account_outputs(self):
        past, prices, session_dates, news = sample()
        decisions = decision_rows(past, prices, session_dates, news)
        price = Decimal(10000)
        sessions = [Session(s.day, s.previous_session, price, price, "open", True) for s in session_dates]
        end = sessions[0].previous_session
        dates = [end - timedelta(days=i) for i in range(4, -1, -1)]
        history = [Session(d, d - timedelta(days=1), price, price, "open", True) for d in dates]
        train = {d: dict(past[0], date=d.isoformat()) for d in dates}
        transition_sets = {}

        def fixed_policy(hist, observed, transitions, evaluate, columns, seed):
            self.assertEqual([s.day for s in hist], dates)
            self.assertEqual(list(observed), dates)
            self.assertIs(transition_sets.setdefault(seed, transitions), transitions)
            self.assertEqual(len(transitions), len(history) - 2)
            self.assertTrue(all(t.end is None or t.end < len(history) for t in transitions))
            return {(date.fromisoformat(r["date"]), held): (0.0, 1.0)
                    for r in evaluate for held in (True, False)}

        with TemporaryDirectory() as folder, patch("src.holdout_fqi.q_scores", side_effect=fixed_policy):
            work = Path(folder)
            fit_accounts(work, "000660", history, train, sessions, decisions)
            for seed in (11, 23, 37, 53, 71):
                for condition in CONDITIONS:
                    ledger = read(work / condition / f"fqi-{seed}" / "ledger.csv")
                    self.assertEqual([r["order"] for r in ledger], ["buy", "hold", "sell"])
                    self.assertEqual(ledger[0]["decision_day"], "2024-12-30")
            self.assertEqual(len(read(work / "source-comparison/fqi.csv")), 10)
            self.assertEqual(len(read(work / "source-comparison/fqi-seeds.csv")), 2)

    def test_previous_close_and_news_without_labels_or_last_close(self):
        past, prices, sessions, news = sample()
        decisions = decision_rows(past, prices, sessions, news)
        self.assertEqual([r["date"] for r in decisions], ["2024-12-30", "2025-01-02", "2025-01-03"])
        self.assertEqual([r[CONTRACT[0]] for r in decisions], [2, 5, 0])
        self.assertEqual(set(decisions[0]), {"date", *FEATURES, *CONTRACT, *UNION_CONTRACT, *EARNINGS})
        contaminated = deepcopy(prices)
        for row in contaminated:
            row.update(target_up_5="do not read", next_open=float("nan"), label_end_date_5="2099-01-01")
        contaminated[-1][FEATURES[0]] = -999
        self.assertEqual(decision_rows(past, contaminated, sessions, news), decisions)

    def test_rejects_gap_or_changed_development_close(self):
        past, prices, sessions, news = sample()
        with self.assertRaises(ValueError):
            decision_rows(past, prices, sessions[1:], news)
        prices[0][FEATURES[0]] = 100
        with self.assertRaises(ValueError):
            decision_rows(past, prices, sessions, news)

