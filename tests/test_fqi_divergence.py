from datetime import date
from decimal import localcontext
from types import SimpleNamespace
import unittest

from src.fqi_divergence import compare, decimal_log, q_errors, split_changes


def day(previous, execution, cash, long, *, held=0, order="hold", qty=0, equity="10000000"):
    return dict(day=execution, decision_day=previous, prior_shares=str(held),
                q_cash=str(cash), q_long=str(long), order=order, filled_qty=str(qty),
                booked_equity=equity)


class DivergenceTests(unittest.TestCase):
    def test_same_state_flips_are_distinct_from_path_dependence_and_trade_sizes(self):
        left = [day("2025-12-30", "2026-01-02", 2, 1),
                day("2026-01-02", "2026-01-05", 2, 2),
                day("2026-01-05", "2026-01-06", 2, 1),
                day("2026-01-06", "2026-01-07", 2, 1, held=3, order="sell", qty=3)]
        right = [dict(left[0], q_cash="3"), dict(left[1], q_long="3", order="buy", filled_qty="2"),
                 dict(left[2], prior_shares="2", q_long="4"),
                 dict(left[3], prior_shares="2", filled_qty="2", booked_equity="10100000")]
        result = compare(left, right)
        self.assertEqual(result["same_state_days"], 3)
        self.assertEqual(result["q_diff_days"], 2)
        self.assertEqual(result["first_q_decision"], "2025-12-30")
        self.assertEqual(result["first_q_windows_cash"], 3)
        self.assertEqual(result["greedy_diff_days"], 1)
        self.assertEqual(result["first_greedy_decision"], "2026-01-02")
        self.assertEqual(result["first_greedy_ubuntu_gap"], 0)
        self.assertEqual(result["first_greedy_windows_gap"], 1)
        self.assertEqual(result["first_order_day"], "2026-01-05")
        self.assertEqual(result["order_diff_days"], 1)
        self.assertEqual(result["fill_qty_diff_days"], 2)
        self.assertEqual(result["windows_minus_ubuntu_pp"], 1)

    def test_numeric_equivalence_and_misaligned_dates(self):
        row = day("2025-12-30", "2026-01-02", 2, 1)
        result = compare([row], [dict(row, q_cash="2.000", booked_equity="10000000.0")])
        self.assertEqual(result["q_diff_days"], 0)
        self.assertIsNone(result["first_greedy_decision"])
        self.assertIsNone(result["first_order_day"])
        with self.assertRaises(ValueError):
            compare([row], [dict(row, decision_day="2025-12-29")])

    def test_refit_scores_use_each_reference_holding_and_count_individual_cells(self):
        scores = {(date(2025, 12, 30), True): (2, 1), (date(2025, 12, 30), False): (1, 2)}
        row = day("2025-12-30", "2026-01-02", 2, 1.25, held=3)
        self.assertEqual(q_errors(scores, [row]), (1, .25))

    def test_decimal_log_preserves_binary_ratio_and_isolates_precision(self):
        with localcontext() as context:
            context.prec = 4
            self.assertEqual(decimal_log(1.0000000000000002), 2.2204460492503128e-16)
            self.assertEqual(context.prec, 4)

    def test_split_changes_include_threshold_only_and_leaf_to_branch(self):
        old = SimpleNamespace(feature=[0, -2, -2], threshold=[.1, -2., -2.])
        new = SimpleNamespace(feature=[0, 2, -2, -2, -2], threshold=[.1, .5, -2., -2., -2.])
        moved = SimpleNamespace(feature=old.feature, threshold=[.2, -2., -2.])
        self.assertEqual(split_changes([old, old, old], [old, new, moved]), [(1, 1), (2, 0)])
