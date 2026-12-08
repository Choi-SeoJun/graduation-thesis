"""Post-hoc threshold sensitivity using frozen five-session forecast ledgers.

Run python -m src.robust_thresholds with the original local market and account
archives. Each year starts in cash. The 2026 account runs through September.
No forecasts are refitted and no threshold is selected from these results.

Trades include forced liquidation. For the SK hynix news comparison, policy
sell dates and changes in filled sides exclude the terminal open. Only the
expanded-source row reports the paired differences for each model/cutoff.
"""
from decimal import Decimal
from math import isclose

from src.execution import run_account
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.forward_market import sessions_for
from src.forward_test import OUT as FORWARD
from src.holdout_hynix_case import CAPITAL, CONDITIONS
from src.holdout_market import sessions_2025
from src.holdout_test import MODELS, OUT as HOLDOUT
from src.report import read
from src.rights import load_sessions
from src.server_train import RESULTS, YEARS


RESEARCH = ROOT / "research"
CUTOFFS = ((50, 50), (52.5, 47.5), (55, 45), (57.5, 42.5), (60, 40))


def target(p, holding, buy, sell):
    # Match the original inclusive, buy-first rule, including a tie at 50/50.
    if p >= buy:
        return True
    if p <= sell:
        return False
    return holding


def load_scores(directory, sessions):
    saved = read(directory / "ledger.csv")
    scores = {}
    for bar, row in zip(sessions, saved, strict=True):
        if (row["day"], row["decision_day"]) != (str(bar.day), str(bar.previous_session)):
            raise ValueError(f"Calendar mismatch at {bar.day} in {directory}")
        p = float(row["score"])
        if not 0 <= p <= 1:
            raise ValueError(f"Invalid probability at {bar.previous_session} in {directory}")
        scores[bar.previous_session] = p
    return saved, scores


def metrics(ledger):
    peak, drawdown = CAPITAL, Decimal(0)
    for e in ledger:
        peak = max(peak, e.booked_equity)
        drawdown = max(drawdown, 1 - e.booked_equity / peak)
    fees = sum(e.fee for e in ledger)
    tax = sum(e.sell_tax for e in ledger)
    slip = sum(e.slippage_cost for e in ledger)
    return dict(booked_return_pct=100 * (ledger[-1].booked_equity / CAPITAL - 1),
                booked_max_drawdown_pct=100 * drawdown, trades=sum(e.filled_qty > 0 for e in ledger),
                holding_sessions=sum(e.shares > 0 for e in ledger), fee_krw=fees, sell_tax_krw=tax,
                slippage_krw=slip, total_trading_cost_krw=fees + tax + slip,
                pending_rights=ledger[-1].pending_rights)


def check_reference(saved, ledger, stats, published, condition, model, buy_hold):
    """Check daily trades and booked balances, account metrics and buy-and-hold."""
    for old, new in zip(saved, ledger, strict=True):
        if (old["order"], int(old["filled_qty"]), int(old["shares"]), Decimal(old["booked_equity"])) != (
                new.order, new.filled_qty, new.shares, new.booked_equity):
            raise ValueError(f"55/45 ledger differs on {new.day} for {condition}/{model}")
    ref, = [r for r in published if r["condition"] == condition and r.get("model", r.get("strategy")) == model]
    if int(ref["horizon"]) != 5 or int(ref.get("slippage_bps", 5)) != 5:
        raise ValueError("Reference must use the five-session forecast and 5 bp slippage")
    # The development baseline in src.baselines is rounded to four decimal places.
    year = ledger[-1].day.year
    if year == 2026:
        baseline, = [r for r in published if r["strategy"] == "buy_hold" and r["condition"] == "baseline"]
        expected_hold = baseline["booked_return_pct"]
    else:
        expected_hold = ref["buy_hold_return_pct"]
    tolerance = 0.000050001 if year in YEARS else 1e-9
    if not isclose(float(buy_hold), float(expected_hold), rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"Buy-and-hold differs for {ref['symbol']}/{year}")
    aliases = {"holding_sessions": "holding_days", "total_trading_cost_krw": "total_cost_krw"}
    for name, value in stats.items():
        expected = ref[name if name in ref else aliases[name]]
        if not isclose(float(value), float(expected), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"55/45 {name} differs for {ref['symbol']}/{condition}/{model} on {ledger[-1].day}")


def accounts(symbol):
    development = load_sessions(symbol)
    for year in YEARS:
        yield year, [s for s in development if s.day.year == year], RESULTS / "paired-observed/h5" / symbol / str(year)
    yield 2025, sessions_2025(symbol), HOLDOUT / symbol / "market"
    yield 2026, sessions_for(symbol), FORWARD / symbol


def scenarios(symbol, year, sessions, directory, model, conditions, published, buy_hold):
    sources = {c: load_scores(directory / c / model, sessions) for c in conditions}
    for buy, sell in CUTOFFS:
        pair = {}
        for condition, (saved, scores) in sources.items():
            ledger = run_account(sessions, lambda day, held: target(scores[day], held, buy / 100, sell / 100))
            stats = metrics(ledger)
            if (buy, sell) == (55, 45):
                check_reference(saved, ledger, stats, published, condition, model, buy_hold)
            pair[condition] = ledger, stats
        for condition, (ledger, stats) in pair.items():
            delta = changed = sell_dates = ""
            if condition != "market":
                sell_dates = "|".join(str(e.day) for e in ledger if e.order == "sell" and not e.terminal)
            if condition == CONDITIONS[1]:
                base, ref = pair[CONDITIONS[0]]
                delta = stats["booked_return_pct"] - ref["booked_return_pct"]
                changed = sum((a.order if a.filled_qty else None) != (b.order if b.filled_qty else None)
                              for a, b in zip(base, ledger, strict=True) if not a.terminal)
            yield dict(symbol=symbol, year=year, first_session=sessions[0].day, last_session=sessions[-1].day,
                       sessions=len(sessions), condition=condition, model=model, horizon=5, slippage_bps=5,
                       buy_pct=buy, sell_pct=sell, **stats, buy_hold_return_pct=buy_hold,
                       net_return_minus_buy_hold_pp=stats["booked_return_pct"] - buy_hold,
                       union_minus_etoday_pp=delta, changed_fill_days=changed, policy_sell_dates=sell_dates)


def main():
    history = read(RESEARCH / "development_validation.csv") + read(RESEARCH / "holdout_validation.csv")
    forward = [r for r in read(RESEARCH / "forward_2026_results.csv") if r["period"] == "Q1-Q3"]
    rows = []
    for symbol in SYMBOLS:
        for year, sessions, directory in accounts(symbol):
            published = [r for r in (forward if year == 2026 else history)
                         if r["symbol"] == symbol and int(r.get("validation_year", 2026)) == year]
            hold = run_account(sessions, {sessions[0].previous_session: True})
            buy_hold = metrics(hold)["booked_return_pct"]
            for model in MODELS:
                rows.extend(scenarios(symbol, year, sessions, directory, model, ("market",), published, buy_hold))
                if (symbol, year) == ("000660", 2025):
                    rows.extend(scenarios(symbol, year, sessions, HOLDOUT / symbol / "news",
                                          model, CONDITIONS, published, buy_hold))
    write_csv(RESEARCH / "robust_thresholds.csv", list(rows[0]), rows)
    print(f"{len(rows)} post-hoc accounts. Checked {len(rows) // len(CUTOFFS)} original 55/45 ledgers and summaries.")


if __name__ == "__main__":
    main()
