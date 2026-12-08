from dataclasses import asdict
from datetime import date
from decimal import Decimal
from unittest import TestCase

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.execution import Session, run_account
from src import explain_decisions as explain


class DecisionExplanationTest(TestCase):
    def test_weighted_and_tree_shares_interaction_and_ignores_unused_feature(self):
        # x0 is the root. v(empty)=.1, v(x0)=.25, v(x1)=.4, v(both)=1.
        x = np.array([[0, 0, 2], [1, 0, 2], [1, 1, 2], [0, 1, 2]])
        forest = RandomForestClassifier(n_estimators=1, bootstrap=False, max_features=None, random_state=11)
        forest.fit(x, [0, 0, 1, 0], sample_weight=[2, 3, 1, 4])
        self.assertEqual(forest.estimators_[0].tree_.feature[0], 0)
        base, impacts = explain.tree_shap(forest, x, output=1)
        self.assertAlmostEqual(base, .1)
        np.testing.assert_allclose(impacts[2], [.375, .525, 0])
        np.testing.assert_allclose(base + impacts.sum(axis=1), [0, 0, 1, 0], atol=1e-14)

    def test_only_discretionary_fills_contribute_to_pooled_mean(self):
        common = dict(symbol="000660", condition="market", model="forest", unit="probability",
                      terminal=False, order="buy", year=2025, contribution_ret_5=-.1)
        rows = [common, dict(common, order="hold", contribution_ret_5=.6),
                dict(common, year=2026, order="sell", contribution_ret_5=.2),
                dict(common, year=2026, order="sell", terminal=True, contribution_ret_5=.5)]
        pooled, = [r for r in explain.summarize(rows) if r["year"] == "pooled"]
        self.assertEqual(pooled["orders"], 2)
        self.assertAlmostEqual(pooled["mean_abs_contribution"], .15)

    def test_logit_centered_on_training_data_preserves_masked_dimensions(self):
        train = [{"ret_5": i, "target_up_5": int(i >= 2)} for i in range(4)]
        model = explain.fit_supervised(train, "logistic", ("ret_5", None), 5)
        base, impacts = explain.logit_terms(model, np.array([[1.5, 0], [3, 0]]))
        np.testing.assert_allclose(impacts[0], 0)
        self.assertAlmostEqual(impacts[1, 0], 1.5 / (1.25**.5) * model[-1].coef_[0, 0])
        self.assertAlmostEqual(base + impacts[1].sum(), model.decision_function([[3, 0]])[0])

    def test_outcomes_use_market_entries_and_count_terminal_exits(self):
        key = dict(symbol="000660", model="forest", condition="market", year=2025)
        entries, closed = [], []
        for year, day, tag, pnl, effect, forced in [
                (2025, 1, "market", 200, .03, False), (2026, 2, "market", 1, -.01, True),
                (2026, 3, "market", -1, .1, False), (2026, 2, "contracts-earnings", -1, .5, False)]:
            meta = dict(key, year=year, condition=tag)
            entries.append(dict(**meta, execution_open=day, order="buy", unit="probability",
                                contribution_ret_5=effect, up_probability=.56))
            closed.append(dict(**meta, entry_open=day, trading_pnl_ex_div_krw=pnl, terminal_exit=forced))
        rows = list(explain.entry_outcomes(entries, closed))
        self.assertEqual(len(rows), 2)
        win, = [r for r in rows if r["outcome"] == "win"]
        loss, = [r for r in rows if r["outcome"] == "loss"]
        self.assertEqual((win["entries"], win["terminal_exits"], loss["entries"]), (2, 1, 1))
        self.assertAlmostEqual(win["mean_contribution"], .01)
        self.assertAlmostEqual(win["mean_abs_contribution"], .02)
        self.assertAlmostEqual(loss["mean_contribution"], .1)
        loss_only = list(explain.entry_outcomes(entries[2:], closed[2:]))
        empty, = [r for r in loss_only if r["outcome"] == "win"]
        self.assertEqual((empty["entries"], empty["mean_abs_contribution"]), (0, None))

    def test_replay_rejects_even_hold_score_drift_and_wrong_terminal_fill(self):
        days = [date(2025, 1, i) for i in [2, 3, 6, 7]]
        sessions = [Session(d, p, Decimal(price), Decimal(price), "open", True)
                    for d, p, price in zip(days[1:], days, [100, 105, 110])]
        scores = [.55, .51, .59]
        ledger = run_account(sessions, dict.fromkeys(days, True))
        saved = [{k: "" if v is None else str(v) for k, v in asdict(e).items()} | {"score": str(p)}
                 for e, p in zip(ledger, scores)]
        decisions = [{"date": str(d)} for d in days[:-1]]
        self.assertEqual(explain.verify_replay(decisions, sessions, scores, saved), ledger)
        for i, key, wrong in [(1, "score", ".51001"), (2, "filled_qty", "0"), (0, "order", "hold")]:
            bad = [r.copy() for r in saved]
            bad[i][key] = wrong
            with self.assertRaises(ValueError):
                explain.verify_replay(decisions, sessions, scores, bad)
        trade, = explain.round_trips(ledger)
        self.assertTrue(trade["terminal_exit"])
        self.assertEqual(trade["holding_intervals"], 2)
        self.assertEqual(trade["trading_pnl_ex_div_krw"], ledger[-1].cash - 10_000_000)
