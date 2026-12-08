"""Audit original market-only ledgers with python -m src.risk_adjusted.

Each year starts in cash, including the separate Jan–Sep 2026 evaluation.
Use all booked close-to-close returns, including flat days, with zero cash
interest and a zero downside target. Ratios are annualized on 252 sessions.
Missing denominators give blank CSV cells, including in five-seed medians.
"""
from math import isclose, isfinite, sqrt
from statistics import fmean, median, stdev

from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.report import read
from src.robust_bootstrap import ACCOUNTS, CALENDAR, MODELS, check_published, daily_returns, ledger_paths
from src.server_train import SEEDS, YEARS


ANNUAL = 252


def metrics(returns, shares):
    """Exposure counts closes with positive shares, including all cash days in n."""
    r = list(map(float, returns))
    n = len(r)
    if (not n or n != len(shares) or any(q < 0 for q in shares)
            or any(not isfinite(x) or x <= -1 for x in r)):
        raise ValueError("Invalid or unpaired returns and positions")
    wealth = peak = 1.
    drawdown = 0.
    for x in r:
        wealth *= 1 + x
        peak = max(peak, wealth)
        drawdown = max(drawdown, 1 - wealth / peak)
    annual_return = wealth ** (ANNUAL / n) - 1
    volatility = stdev(r) if n > 1 else None
    downside = sqrt(fmean(min(x, 0.) ** 2 for x in r))
    scaled_mean = sqrt(ANNUAL) * fmean(r)
    holding = sum(q > 0 for q in shares)
    return dict(booked_return_pct=100 * (wealth - 1), booked_max_drawdown_pct=100 * drawdown,
                annualized_return_pct=100 * annual_return,
                sharpe=scaled_mean / volatility if volatility else None,
                sortino=scaled_mean / downside if downside else None,
                calmar=annual_return / drawdown if drawdown else None,
                holding_sessions=holding, exposure_pct=100 * holding / n)


def fqi_medians(accounts):
    """Take each median after scoring all five original accounts separately."""
    names = [f"fqi-{seed}" for seed in SEEDS]
    if any(name not in accounts for name in names):
        raise ValueError("Missing original FQI account")
    result = {}
    for key in accounts[names[0]]:
        values = [accounts[name][key] for name in names]
        result[key] = None if None in values else median(values)
    return result


def check_risk(name, row, reference, tolerance=1e-9):
    if not isclose(row["booked_max_drawdown_pct"], float(reference["booked_max_drawdown_pct"]),
                   rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"Unreconciled drawdown for {name}")
    if row["holding_sessions"] != int(reference.get("holding_sessions", reference.get("holding_days"))):
        raise ValueError(f"Unreconciled exposure for {name}")


def reconcile(symbol, year, accounts):
    import numpy as np

    check_published(symbol, year, np.array([accounts[name]["booked_return_pct"] / 100 for name in ACCOUNTS]))
    prefix = "development" if year in YEARS else "holdout" if year == 2025 else "forward_2026"

    def matching(table):
        return [r for r in read(ROOT / f"research/{prefix}_{table}.csv")
                if r["symbol"] == symbol and r["condition"] == "market"
                and (r["period"] == "Q1-Q3" if year == 2026 else r["validation_year"] == str(year))]

    supervised = matching("results" if year == 2026 else "validation")
    policies = matching("fqi")
    for model in MODELS:
        ref, = [r for r in supervised if r.get("model", r.get("strategy")) == model]
        check_risk(f"{symbol} {year} {model}", accounts[model], ref)
    for seed in SEEDS:
        ref, = [r for r in policies if int(r["seed"]) == seed]
        check_risk(f"{symbol} {year} fqi-{seed}", accounts[f"fqi-{seed}"], ref)
    # Buy-and-hold closes in cash on the last day. Development references
    # were rounded to four decimals in percentage units.
    hold = dict(booked_max_drawdown_pct=policies[0]["buy_hold_max_drawdown_pct"],
                holding_sessions=CALENDAR[year][2] - 1)
    check_risk(f"{symbol} {year} buy_hold", accounts["buy_hold"], hold,
               tolerance=.000050001 if year in YEARS else 1e-9)


def evaluate(symbol, year):
    days, returns = daily_returns(symbol, year)
    accounts = {name: metrics(returns[name], [int(r["shares"]) for r in read(path)])
                for name, path in ledger_paths(symbol, year).items()}
    reconcile(symbol, year, accounts)
    common = dict(symbol=symbol, validation_year=year, period="Q1-Q3" if year == 2026 else "annual",
                  first_session=days[0], last_session=days[-1], sessions=len(days), condition="market")
    summary = [dict(**common, model=name, **accounts[name]) for name in ("buy_hold", *MODELS)]
    summary.append(dict(**common, model="fqi", **fqi_medians(accounts)))
    individual = [dict(**common, model="fqi", seed=seed, **accounts[f"fqi-{seed}"]) for seed in SEEDS]
    return summary, individual


def main():
    summary, seeds = [], []
    for symbol in SYMBOLS:
        for year in CALENDAR:
            rows, individual = evaluate(symbol, year)
            summary.extend(rows)
            seeds.extend(individual)
    write_csv(ROOT / "research/risk_adjusted.csv", list(summary[0]), summary)
    write_csv(ROOT / "research/risk_adjusted_fqi.csv", list(seeds[0]), seeds)
    print(f"{len(summary)} comparisons, {len(seeds)} individual FQI accounts")


if __name__ == "__main__":
    main()
