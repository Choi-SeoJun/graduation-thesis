import unittest

from src.fqi_repeat import LEDGER, compare_ledgers, expected_files


class FQIRepeatTests(unittest.TestCase):
    def test_q_change_is_separate_from_later_order_or_position_change(self):
        first = []
        for day, previous in (("2023-02-03","2023-02-02"),("2023-02-06","2023-02-03")):
            row = dict.fromkeys(LEDGER,"")
            row.update(day=day,decision_day=previous,q_cash="0.2",q_long="0.1",
                       target="False",order="hold",prior_shares="0",shares="0",filled_qty="0")
            first.append(row)
        repeat = [dict(r) for r in first]
        repeat[0]["q_cash"] = "0.3"
        repeat[1].update(q_long="0.4",target="True",order="buy",shares="2",filled_qty="2")
        _, divergence, counts = compare_ledgers(first,repeat,"test")
        self.assertEqual(divergence["q"]["decision_day"],"2023-02-02")
        self.assertEqual(divergence["execution"]["day"],"2023-02-06")
        self.assertEqual(counts["q"],2)
        self.assertEqual(counts["execution"],1)

    def test_calendar_disagreement_is_rejected(self):
        a = dict(day="2023-01-02",decision_day="2022-12-29")
        b = dict(a,decision_day="2022-12-28")
        with self.assertRaisesRegex(ValueError,"date sequences differ"):
            compare_ledgers([a],[b],"test")

    def test_expected_comparison_includes_every_policy_and_published_aggregate(self):
        files = expected_files()
        self.assertEqual(len(files),561)
        self.assertEqual(sum(n.endswith("/ledger.csv") for n in files),225)
        self.assertEqual(sum(n.endswith("/daily.csv") for n in files),90)
        self.assertEqual(sum(n.startswith("research/") for n in files),3)
