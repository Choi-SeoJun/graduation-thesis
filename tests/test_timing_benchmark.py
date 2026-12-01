import unittest
from itertools import combinations, product
from random import Random

from src.timing_benchmark import HoldingSpells, distribution


class FixedCuts:
    def __init__(self, cuts):
        self.cuts = cuts

    def sample(self, population, k):
        if len(self.cuts) != k or any(i not in population for i in self.cuts):
            raise ValueError("Unexpected separator range")
        return self.cuts


class TimingBenchmarkTest(unittest.TestCase):
    def test_uniform_placements_are_bijective_at_all_boundaries(self):
        # Exhaust every binary position path before terminal liquidation. Each
        # admissible path must arise from exactly one equiprobable separator set.
        for days in range(1, 8):
            by_plan = {}
            for positions in product((False, True), repeat=days):
                plan = HoldingSpells.from_positions(positions)
                by_plan.setdefault(plan, set()).add(positions)
            for plan, expected in by_plan.items():
                _, variable, spare = plan.placements()
                choices = combinations(range(spare + len(variable) - 1), len(variable) - 1) if variable else [()]
                drawn = [tuple(plan.sample(FixedCuts(cuts))) for cuts in choices]
                self.assertCountEqual(drawn, expected)
                self.assertEqual(plan.possible_schedules(), len(expected))

    def test_spells_touching_both_boundaries_stay_fixed(self):
        plan = HoldingSpells.from_positions([True, True, False, False, True, True, True])
        self.assertEqual(plan.possible_schedules(), 1)
        self.assertEqual(plan.sample(Random(7)), [True, True, False, False, True, True, True])

    def test_ranks_use_midranks_with_direction_and_interpolated_quantiles(self):
        draws = [0, 10, 10, 10, 20]
        returns = distribution(10, draws)
        self.assertEqual(returns["p05_pct"], 2)
        self.assertEqual(returns["median_pct"], 10)
        self.assertEqual(returns["p95_pct"], 18)
        self.assertEqual(returns["ties"], 3)
        self.assertEqual(returns["favorable_percentile"], 50)
        self.assertEqual(distribution(5, draws)["favorable_percentile"], 20)
        self.assertEqual(distribution(5, draws, lower_is_better=True)["favorable_percentile"], 80)
        self.assertEqual(distribution(0, [0, 0], lower_is_better=True)["favorable_percentile"], 50)


if __name__ == "__main__":
    unittest.main()
