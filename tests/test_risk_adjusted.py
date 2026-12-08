import unittest
from math import sqrt

from src import risk_adjusted as risk


class RiskAdjustedTests(unittest.TestCase):
    def test_initial_loss_cash_days_and_partial_year_annualization(self):
        # Initial capital -> 0.99 -> 0.99 -> 1.0098. Sample variance is 7/30000.
        row = risk.metrics([-.01, 0, .02], [2, 0, 0])
        self.assertAlmostEqual(row["booked_return_pct"], .98)
        self.assertAlmostEqual(row["booked_max_drawdown_pct"], 1)
        self.assertAlmostEqual(row["sharpe"], sqrt(252) / 300 / sqrt(7 / 30000))
        self.assertAlmostEqual(row["sortino"], sqrt(252) / 300 / sqrt(.0001 / 3))
        self.assertAlmostEqual(row["calmar"], (1.0098 ** 84 - 1) / .01)
        self.assertEqual(row["holding_sessions"], 1)
        self.assertAlmostEqual(row["exposure_pct"], 100 / 3)

    def test_zero_denominators_are_undefined(self):
        for returns in ([0, 0], [.01] * 3, [.02]):
            row = risk.metrics(returns, [0] * len(returns))
            for key in ("sharpe", "sortino", "calmar"):
                self.assertIsNone(row[key])
        row = risk.metrics([-.01, -.01], [1, 0])
        self.assertIsNone(row["sharpe"])
        self.assertAlmostEqual(row["sortino"], -sqrt(252))
        self.assertLess(row["calmar"], 0)

    def test_invalid_or_unpaired_paths_fail(self):
        for returns, shares in (([], []), ([0], []), ([float("nan")], [0]),
                                ([-1], [0]), ([0], [-1])):
            with self.assertRaises(ValueError):
                risk.metrics(returns, shares)

    def test_fqi_medians_are_per_metric_and_require_all_five_seeds(self):
        accounts = {f"fqi-{seed}": dict(sharpe=a, sortino=b, calmar=c)
                    for seed, a, b, c in [(11, 3, 9, None), (23, 1, 6, 1), (37, 5, 5, 2),
                                          (53, 2, 7, 3), (71, 4, 8, 4)]}
        self.assertEqual(risk.fqi_medians(accounts), dict(sharpe=3, sortino=7, calmar=None))
        del accounts["fqi-71"]
        with self.assertRaises(ValueError):
            risk.fqi_medians(accounts)

    def test_drawdown_and_exposure_must_match_references(self):
        row = dict(booked_max_drawdown_pct=2.1, holding_sessions=25)
        ref = dict(booked_max_drawdown_pct="2.10000000001", holding_days="25")
        risk.check_risk("logistic", row, ref)
        for changed in (dict(holding_days="26"), dict(booked_max_drawdown_pct="2.101")):
            with self.assertRaises(ValueError):
                risk.check_risk("logistic", row, ref | changed)
