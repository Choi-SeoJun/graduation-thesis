"""Reproduce archived five-session forecasts and explain the 2025 and 2026 Q1–Q3 decisions.

Run python -m src.explain_decisions after the holdout and forward accounts exist.
LR contributions are standardized inputs times fitted coefficients in log odds.
Forest SHAP values use the class-1 probability and tree training-path weights.
All rows, including holds and terminal overrides, must pass the ledger replay.
"""
import json
from collections import defaultdict
from dataclasses import asdict
from datetime import date
from statistics import mean

import numpy as np
import sklearn
from scipy.special import expit

from src import forward_market, forward_test, holdout_market, holdout_test
from src.execution import run_account
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.market_data import FEATURES
from src.news_schema import CONDITIONS
from src.report import read
from src.server_setup import MANIFEST, verify
from src.server_train import fit_supervised, read_panel, threshold, values
from src.tree_attribution import tree_shap


def logit_terms(model, x):
    return float(model[-1].intercept_[0]), model[0].transform(x) * model[-1].coef_[0]


def verify_replay(decisions, sessions, scores, archived):
    by_date = {date.fromisoformat(r["date"]): float(p) for r, p in zip(decisions, scores, strict=True)}
    if [s.previous_session for s in sessions] != list(by_date) or len(by_date) != len(decisions):
        raise ValueError("Execution calendar differs from forecast dates")
    ledger = run_account(sessions, lambda d, held: threshold(by_date[d], held))
    for entry, row in zip(ledger, archived, strict=True):
        if not np.isclose(by_date[entry.decision_day], float(row["score"]), atol=1e-12, rtol=0):
            raise ValueError(f"Archived score differs on {entry.decision_day}")
        for key, value in asdict(entry).items():
            if row[key] != ("" if value is None else str(value)):
                raise ValueError(f"Archived {key} differs on {entry.day}")
    return ledger


def round_trips(ledger):
    """Measure realized price P&L after slippage, fees and tax. Dividend rights stay separate."""
    purchase = None
    for i, entry in enumerate(ledger):
        if entry.order == "buy":
            if purchase is not None:
                raise ValueError("Overlapping purchases")
            purchase, start = entry, i
        elif entry.order == "sell":
            if purchase is None or purchase.filled_qty != entry.filled_qty:
                raise ValueError("Expected one matching full exit")
            qty = entry.filled_qty
            cost = qty * purchase.fill_price + purchase.fee
            proceeds = qty * entry.fill_price - entry.fee - entry.sell_tax
            yield dict(entry_decision=purchase.decision_day, entry_open=purchase.day,
                       exit_decision=entry.decision_day, exit_open=entry.day, terminal_exit=entry.terminal,
                       holding_intervals=i-start, shares=qty, trading_pnl_ex_div_krw=proceeds-cost,
                       trading_return_ex_div_pct=100*(proceeds-cost)/cost)
            purchase = None
    if purchase is not None:
        raise ValueError("Missing exit")


def summarize(rows):
    """Pool individual model-initiated fills across years within each condition."""
    groups = defaultdict(list)
    for r in rows:
        if r["terminal"] or r["order"] not in ("buy", "sell"):
            continue
        for key, impact in r.items():
            if key.startswith("contribution_"):
                feature = key.removeprefix("contribution_")
                for yr in (r["year"], "pooled"):
                    groups[yr, r["symbol"], r["condition"], r["model"], r["unit"], feature].append(impact)
    for (yr, symbol, condition, model, unit, feature), impacts in groups.items():
        yield dict(year=yr, symbol=symbol, condition=condition, model=model, unit=unit,
                   feature=feature, orders=len(impacts), mean_abs_contribution=mean(map(abs, impacts)))


def entry_outcomes(rows, trades):
    """Post-hoc market entries by realized trading P&L, including terminal exits."""
    entries = {(r["symbol"], r["model"], r["year"], r["execution_open"]): r for r in rows
               if r["condition"] == "market" and r["order"] == "buy"}
    examples = {(r["symbol"], r["model"]): r for r in entries.values()}
    groups = defaultdict(list)
    for symbol, model in examples:
        for outcome in ("win", "loss"):
            groups[symbol, model, outcome] = []
    for t in trades:
        if t["condition"] != "market":
            continue
        symbol, model = t["symbol"], t["model"]
        entry = entries.pop((symbol, model, t["year"], t["entry_open"]))
        pnl = t["trading_pnl_ex_div_krw"]
        outcome = "win" if pnl > 0 else "loss" if pnl < 0 else "flat"
        groups[symbol, model, outcome].append((entry, t["terminal_exit"]))
    if entries:
        raise ValueError("Unmatched market entry")
    for (symbol, model, outcome), group in groups.items():
        example = examples[symbol, model]
        buys = [r for r, _ in group]
        for key in example:
            if key.startswith("contribution_"):
                impacts = [r[key] for r in buys]
                yield dict(symbol=symbol, model=model, year="pooled", condition="market", outcome=outcome,
                           entries=len(group), terminal_exits=sum(forced for _, forced in group), unit=example["unit"],
                           mean_up_probability=mean(r["up_probability"] for r in buys) if buys else None,
                           feature=key.removeprefix("contribution_"), mean_contribution=mean(impacts) if buys else None,
                           mean_abs_contribution=mean(map(abs, impacts)) if buys else None)


def folds(symbol):
    sessions = holdout_market.sessions_2025(symbol)
    past, prices = read_panel(symbol, 5), holdout_market.market_rows(symbol)
    train, decisions = holdout_test.frozen_fold(past, prices, sessions)
    yield 2025, "market", holdout_test.OUT / symbol / "market", train, decisions, sessions
    if symbol == "000660":
        news = holdout_test.audited_news(symbol, [str(s.day) for s in sessions])
        train, decisions = holdout_test.frozen_fold(past, prices, sessions, news)
        for tag in ("contracts-earnings", "union-contracts-earnings"):
            yield 2025, tag, holdout_test.OUT / symbol / "news", train, decisions, sessions
    sessions = forward_market.sessions_for(symbol)
    train, decisions = forward_test.prepare_fold(symbol, forward_market.price_panel(symbol), sessions)
    yield 2026, "market", forward_test.OUT / symbol, train, decisions, sessions


def explain_account(meta, path, train, decisions, sessions):
    name, tag = meta["model"], meta["condition"]
    columns = (*FEATURES, *CONDITIONS[tag])
    x = np.asarray([values(r, columns) for r in decisions])
    # Preserve deterministic summation order when scoring the archived forest.
    model = fit_supervised(train, name, columns, 5, n_jobs=1)
    scores = model.predict_proba(x)[:, 1]
    archived = read(path / tag / name / "ledger.csv")
    ledger = verify_replay(decisions, sessions, scores, archived)
    active = {j: k for j, k in enumerate(columns) if k is not None}
    coefficients = []
    if name == "logistic":
        base, impacts = logit_terms(model, x)
        reconstructed = expit(base + impacts.sum(axis=1))
        for j, key in active.items():
            coefficients.append(dict(**meta, feature=key, training_mean=model[0].mean_[j],
                                     scale=model[0].scale_[j], coefficient=model[-1].coef_[0, j], intercept=base))
        unit = "log_odds"
    else:
        base, impacts = tree_shap(model, x, output=1)
        reconstructed = base + impacts.sum(axis=1)
        unit = "probability"
    masked = [j for j, key in enumerate(columns) if key is None]
    if not np.allclose(reconstructed, scores, atol=1e-12, rtol=0) or np.any(impacts[:, masked]):
        raise ValueError(f"Non-additive attribution or nonzero masked contribution for {meta}")
    rows = []
    for entry, p, inputs, contributions in zip(ledger, scores, x, impacts, strict=True):
        rows.append(dict(**meta, decision_close=entry.decision_day, execution_open=entry.day,
                         prior_shares=entry.prior_shares, up_probability=p, model_target_long=entry.target,
                         order=entry.order, filled_qty=entry.filled_qty, terminal=entry.terminal,
                         unit=unit, base=base,
                         **{f"input_{k}": inputs[j] for j, k in active.items()},
                         **{f"contribution_{k}": contributions[j] for j, k in active.items()}))
    trades = [meta | t for t in round_trips(ledger)]
    pnl = sum(t["trading_pnl_ex_div_krw"] for t in trades)
    dividends = sum(e.paid_dividend for e in ledger) + ledger[-1].receivable
    if pnl + dividends + 10_000_000 != ledger[-1].booked_equity:
        raise ValueError(f"Round trips do not reconcile to booked equity for {meta}")
    audit = dict(**meta, train_rows=len(train), train_last_label_end=train[-1]["label_end_date_5"],
                 scores_verified=len(scores), ledger_rows_verified=len(ledger),
                 max_abs_score_error=max(abs(scores - [float(r["score"]) for r in archived])),
                 max_abs_reconstruction_error=max(abs(scores - reconstructed)),
                 signal_fills=sum(e.filled_qty > 0 and not e.terminal for e in ledger),
                 forced_exits=int(ledger[-1].filled_qty > 0), round_trips=len(trades),
                 trading_pnl_ex_div_krw=pnl, booked_dividends_krw=dividends,
                 pending_rights=ledger[-1].pending_rights, end_booked_equity_krw=ledger[-1].booked_equity)
    return rows, coefficients, trades, audit


def main():
    if sklearn.__version__ != "1.7.2":
        raise ValueError("Use the archived scikit-learn 1.7.2")
    verify(json.loads(MANIFEST.read_text(encoding="utf-8")))
    forward_market.restore()
    rows, coefficients, trades, audits = [], [], [], []
    for symbol in SYMBOLS:
        for year, tag, path, train, decisions, sessions in folds(symbol):
            for model in ("logistic", "forest") if tag == "market" else ("logistic",):
                meta = dict(year=year, symbol=symbol, condition=tag, model=model)
                local, params, closed, audit = explain_account(meta, path, train, decisions, sessions)
                rows.extend(local)
                coefficients.extend(params)
                trades.extend(closed)
                audits.append(audit)
    for suffix, records in (("", rows), ("_summary", list(summarize(rows))), ("_coefficients", coefficients),
                            ("_trades", trades), ("_audit", audits), ("_outcomes", list(entry_outcomes(rows, trades)))):
        fields = list(dict.fromkeys(k for record in records for k in record))
        write_csv(ROOT / f"research/decision_explanations{suffix}.csv", fields, records)
    print(f"Verified {len(rows)} scores and ledger entries across {len(audits)} accounts, {len(trades)} round trips")


if __name__ == "__main__":
    main()
