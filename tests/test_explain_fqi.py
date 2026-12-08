"""Public-data checks, independent of the private price and news archives."""
import unittest
from collections import Counter
from math import fsum

from src.fetch_market import ROOT
from src.report import read
from src.explain_fqi import NAMES, summarize


class QExplanationTests(unittest.TestCase):
    def test_published_gap_predictions_and_summary(self):
        data = read(ROOT / "research/fqi_explanations.csv")
        counts = Counter(r["version"] for r in data)
        self.assertEqual(counts, {"windows": 15 * (241 + 181), "decimal_case": 181})
        for r in data:
            gap = float(r["q_long"]) - float(r["q_cash"])
            self.assertAlmostEqual(gap, float(r["gap"]), places=14)
            total = float(r["base_gap"]) + fsum(float(r[f"phi_{key}"]) for key in NAMES)
            self.assertAlmostEqual(gap, total, places=12)
            held = bool(int(r["prior_holding"]))
            target = held if gap == 0 else gap > 0
            self.assertEqual(r["order"], "hold" if held == target else "buy" if target else "sell")
            r["validation_year"] = int(r["validation_year"])
            for name in NAMES:
                r[f"phi_{name}"] = float(r[f"phi_{name}"])
        published = read(ROOT / "research/fqi_explanations_summary.csv")
        self.assertEqual(published, [{k: str(v) for k, v in row.items()} for row in summarize(data)])

    def test_case_matches_first_archive_disagreement(self):
        rows = read(ROOT / "research/fqi_explanations.csv")
        cases = {r["version"]: r for r in rows if (r["symbol"], r["seed"], r["day"]) ==
                 ("035420", "23", "2026-02-26")}
        self.assertEqual(cases["decimal_case"]["order"], "hold")
        self.assertEqual(cases["windows"]["order"], "buy")
        pair, = [r for r in read(ROOT / "research/fqi_divergence.csv")
                 if (r["symbol"], r["seed"], r["validation_year"]) == ("035420", "23", "2026")]
        for version, original in (("decimal_case", "ubuntu"), ("windows", "windows")):
            self.assertEqual(cases[version]["gap"], pair[f"first_greedy_{original}_gap"])
            self.assertEqual(cases[version]["decision_day"], pair["first_greedy_decision"])
