import unittest
from datetime import date, timedelta

from src.robust_regimes import previous_trends, classify


class RegimeTests(unittest.TestCase):
    def test_execution_day_price_cannot_change_signal(self):
        days = [date(2025, 1, 1) + timedelta(days=i) for i in range(63)]
        closes = dict.fromkeys(days, 100)
        closes[days[60]] = 110
        closes[days[61]] = 75
        trend = previous_trends(closes)
        self.assertNotIn(days[60], trend)
        self.assertAlmostEqual(trend[days[61]], 10)
        self.assertAlmostEqual(trend[days[62]], -25)

    def test_boundaries_are_neutral(self):
        self.assertEqual([classify(v, 5) for v in (-6, -5, 5, 6)],
                         ["down", "flat", "flat", "up"])
