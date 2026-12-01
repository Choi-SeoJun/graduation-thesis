import unittest
from itertools import product

from src.fetch_market import SYMBOLS
from src.holdout_fqi_report import logistic_references
from src.news_schema import CONDITIONS


class HoldoutComparisonTest(unittest.TestCase):
    def test_missing_duplicate_and_wrong_year_reference_rejected(self):
        rows = [dict(symbol=s, condition=c, model="logistic", validation_year="2025",
                     horizon="5", slippage_bps="5", forecast_days="237") for s,c in product(SYMBOLS,CONDITIONS)]
        self.assertEqual(len(logistic_references(rows)), 15)
        for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0],validation_year="2024"), *rows[1:]],
                    [dict(rows[0],forecast_days="242"), *rows[1:]]):
            with self.subTest(), self.assertRaises(ValueError):
                logistic_references(bad)
