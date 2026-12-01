import unittest
from datetime import date, timedelta
from types import SimpleNamespace

from src.contract_sources import Contract, Witness
from src.holdout_news_daily import build
from src.holdout_test import frozen_fold
from src.market_data import FEATURES
from src.news_schema import CONTRACT, EARNINGS, UNION_CONTRACT


def fixture():
    days = [date(2024, 12, 30) + timedelta(days=i) for i in range(-1230, 1)]
    dates = [date(2025, 1, 2) + timedelta(days=i) for i in range(8)]
    sessions = [SimpleNamespace(day=d, previous_session=prior) for d, prior in zip(dates, [days[-1], *dates])]
    closes = [*days, *dates]
    prices = []
    for i, d in enumerate(closes):
        nxt, end = closes[i+1:i+2], closes[i+6:i+7]
        prices.append({"date": str(d), "next_open_date": str(nxt[0]) if nxt else None,
                       "label_end_date_5": str(end[0]) if end else None, "target_up_5": 1 if end else None,
                       **dict.fromkeys(FEATURES, 1.)})
    past = [dict(row, **dict.fromkeys((*CONTRACT, *UNION_CONTRACT, *EARNINGS), 0)) for row in prices[:1231]]
    for row in past[-6:]:
        row["label_end_date_5"] = row["target_up_5"] = ""
    return past, prices, sessions


class HoldoutBoundaryTest(unittest.TestCase):
    def test_carry_in_exam_close_and_paired_editions(self):
        dates = [date(2025, 1, 2), date(2025, 11, 13), date(2025, 11, 14)]
        earlier = Witness("a", "https://a.example", "2025-11-13T16:20:00+09:00")
        later = Witness("b", "https://b.example", "2025-11-13T16:31:00+09:00")
        old = Witness("c", "https://c.example", "2024-12-31T09:00:00+09:00")
        events = [Contract("035420", "prior", "prior", "signed", "buyer", bigkinds=old),
                  Contract("035420", "first", "package", "signed", "buyer", later, earlier),
                  Contract("035420", "second", "package", "signed", "buyer", later, earlier)]
        rows = [r for r in build(dates, events, []) if r["symbol"] == "035420"]
        self.assertEqual([(r["contract_signed"], r["contract_reports"]) for r in rows],
                         [(0, 0), (0, 0), (2, 1)])
        self.assertEqual([(r["union_contract_signed"], r["union_contract_reports"]) for r in rows],
                         [(1, 1), (2, 1), (0, 0)])

    def test_last_development_close_is_first_decision_only(self):
        past, prices, sessions = fixture()
        past[-1]["contract_signed"] = 2
        news = {str(s.day): dict.fromkeys((*CONTRACT, *UNION_CONTRACT, *EARNINGS), 0) for s in sessions}
        train, decisions = frozen_fold(past, prices, sessions, news)
        self.assertEqual(len(train), 1225)
        self.assertEqual(len(decisions), len(sessions))
        self.assertEqual(decisions[0]["date"], past[-1]["date"])
        self.assertEqual(decisions[0]["contract_signed"], 2)
        self.assertEqual(decisions[0]["target_up_5"], "1")
        self.assertEqual(past[-1]["target_up_5"], "")
        self.assertEqual(sum(d["target_up_5"] != "" for d in decisions), len(sessions)-5)

    def test_rejects_label_crossing_the_boundary_and_calendar_mismatch(self):
        past, prices, sessions = fixture()
        past[0]["label_end_date_5"] = "2025-01-02"
        with self.assertRaises(ValueError):
            frozen_fold(past, prices, sessions)
        past, prices, sessions = fixture()
        prices[-4]["target_up_5"] = 1
        with self.assertRaises(ValueError):
            frozen_fold(past, prices, sessions)


if __name__ == "__main__":
    unittest.main()
