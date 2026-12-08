"""Paired circular block intervals for realized market-only returns vs buy-and-hold.

Run python -m src.robust_bootstrap with NumPy and the archived account ledgers.
Each fold is resampled separately, with no retraining or artificial trades at
block boundaries. Intervals condition on the fitted policies and booked rights.
"""
from datetime import date
from hashlib import sha256
from math import ceil, isclose

from src.baselines import OUTPUT as BASELINES
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.forward_fqi import FORWARD_RUNS
from src.forward_test import OUT as FORWARD
from src.holdout_fqi import HOLDOUT_RUNS
from src.holdout_test import OUT as HOLDOUT
from src.report import read
from src.server_train import RESULTS, SEEDS, YEARS


FUND = 10_000_000
DRAWS = 10_000
BLOCKS = (5, 10, 20)
MODELS = ("logistic", "forest")
ACCOUNTS = ("buy_hold", *MODELS, *(f"fqi-{s}" for s in SEEDS))
CALENDAR = {
    2022: ("2022-01-03", "2022-12-29", 246),
    2023: ("2023-01-02", "2023-12-28", 245),
    2024: ("2024-01-02", "2024-12-30", 244),
    2025: ("2025-01-02", "2025-12-30", 242),
    2026: ("2026-01-02", "2026-09-30", 182),
}


def ledger_paths(symbol, year):
    """Locate the original 5 bp accounts, including the five daily FQI seeds."""
    if year in YEARS:
        base = RESULTS / "paired-observed/h5" / symbol / str(year)
        hold = BASELINES / symbol / str(year) / "buy_hold.csv"
        # The local development run can differ from the published Ubuntu run.
        replay = RESULTS.parent / "ubuntu-14c7923-replay" / RESULTS.relative_to(ROOT)
        runs = (replay if replay.is_dir() else RESULTS) / "fqi-daily/paired-observed"
    elif year == 2025:
        base = HOLDOUT / symbol / "market"
        hold = base / "baselines/buy_hold/ledger.csv"
        runs = HOLDOUT_RUNS
    elif year == 2026:
        base = FORWARD / symbol
        hold = base / "baseline/buy_hold/ledger.csv"
        runs = FORWARD_RUNS
    else:
        raise ValueError(f"Unknown evaluation year {year}")
    fqi = runs / symbol / str(year) / "market"
    return {
        "buy_hold": hold,
        **{m: base / "market" / m / "ledger.csv" for m in MODELS},
        **{f"fqi-{s}": fqi / f"fqi-{s}" / "ledger.csv" for s in SEEDS},
    }


def daily_returns(symbol, year):
    """Return trading dates and aligned simple returns as fractions of prior equity."""
    import numpy as np

    days = None
    returns = {}
    timing = "fqi_timing" if year in YEARS else "holdout_fqi_timing" if year == 2025 else "forward_2026_fqi_timing"
    digests = {f"fqi-{r['policy_seed']}": r["reference_ledger_sha256"]
               for r in read(ROOT / f"research/{timing}.csv")
               if (r["symbol"], r["validation_year"], r["condition"]) == (symbol, str(year), "market")}
    for name, path in ledger_paths(symbol, year).items():
        if name.startswith("fqi-") and sha256(path.read_bytes()).hexdigest() != digests[name]:
            raise ValueError(f"Expected published Ubuntu FQI ledger at {path}")
        rows = read(path)
        dates = tuple(date.fromisoformat(r["day"]) for r in rows)
        if (not dates or (str(dates[0]), str(dates[-1]), len(dates)) != CALENDAR[year]
                or dates != tuple(sorted(set(dates))) or (days is not None and dates != days)
                or [r["decision_day"] for r in rows[1:]] != [r["day"] for r in rows[:-1]]):
            raise ValueError(f"Unpaired or incomplete calendar in {path}")
        days = dates
        if (rows[0]["prior_shares"] != "0" or rows[-1]["shares"] != "0"
                or [r["terminal"] for r in rows] != ["False"] * (len(days) - 1) + ["True"]):
            raise ValueError(f"Unexpected account boundaries in {path}")
        # The first close includes the opening trade. The last row includes liquidation.
        equity = np.array([FUND, *(float(r["booked_equity"]) for r in rows)])
        if not np.isfinite(equity).all() or (equity <= 0).any():
            raise ValueError(f"Invalid booked account value in {path}")
        returns[name] = equity[1:] / equity[:-1] - 1
    return days, returns


def circular_totals(returns, starts, block):
    """Compound each account on the same sampled dates. Return draws × accounts."""
    import numpy as np

    n = returns.shape[1]
    if not 1 <= block <= n or starts.shape[1] != ceil(n / block):
        raise ValueError("Invalid block size or number of starts")
    # Precompute every circular block's growth factors once, then truncate the
    # final block so each draw uses exactly n sessions, including for n % block == 0.
    indices = (np.arange(n)[:, None] + np.arange(block)) % n
    windows = 1 + returns[:, indices]
    full = windows.prod(axis=2).T
    tail = windows[:, :, :n % block or block].prod(axis=2).T
    return full[starts[:, :-1]].prod(axis=1) * tail[starts[:, -1]] - 1


def reported_totals(totals):
    """Take the FQI median across compounded seed returns within each draw."""
    import numpy as np

    return np.column_stack((totals[:, :3], np.median(totals[:, 3:], axis=1)))


def check_published(symbol, year, totals):
    """Reconcile all eight compounded accounts to the original research tables."""
    prefix = "development" if year in YEARS else "holdout" if year == 2025 else "forward_2026"
    suffix = "results" if year == 2026 else "validation"

    def matching(table):
        return [r for r in read(ROOT / f"research/{prefix}_{table}.csv")
                if r["symbol"] == symbol and r["condition"] == "market"
                and (r["period"] == "Q1-Q3" if year == 2026 else r["validation_year"] == str(year))]

    supervised, policies = matching(suffix), matching("fqi")
    observed = dict(zip(ACCOUNTS, totals * 100, strict=True))
    for model in MODELS:
        row, = [r for r in supervised if r.get("model", r.get("strategy")) == model]
        if row["horizon"] != "5" or row.get("slippage_bps", "5") != "5":
            raise ValueError(f"Wrong supervised setting for {symbol} {year} {model}")
        if not isclose(observed[model], float(row["booked_return_pct"]), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"Unreconciled return for {symbol} {year} {model}")
    # Development baseline tables were rounded to four decimals in percentage units.
    tol = 0.000050001 if year in YEARS else 1e-9
    for seed in SEEDS:
        row, = [r for r in policies if int(r["seed"]) == seed]
        if (int(row["sessions"]) != CALENDAR[year][2]
                or not isclose(observed[f"fqi-{seed}"], float(row["booked_return_pct"]), rel_tol=0, abs_tol=1e-9)
                or not isclose(observed["buy_hold"], float(row["buy_hold_return_pct"]), rel_tol=0, abs_tol=tol)):
            raise ValueError(f"Unreconciled FQI or baseline for {symbol} {year} seed {seed}")


def evaluate(symbol, year):
    import numpy as np

    days, returns = daily_returns(symbol, year)
    n = len(days)
    data = np.stack([returns[k] for k in ACCOUNTS])
    totals = (1 + data).prod(axis=1) - 1
    check_published(symbol, year, totals)
    observed = reported_totals(totals[None, :])[0] * 100
    for block in BLOCKS:
        # Use common date draws across stocks and all eight accounts in each fold.
        seed = year * 100 + block
        rng = np.random.Generator(np.random.PCG64(seed))
        starts = rng.integers(0, n, size=(DRAWS, ceil(n / block)))
        sampled = reported_totals(circular_totals(data, starts, block))
        differences = 100 * (sampled[:, 1:] - sampled[:, :1])
        lower, upper = np.quantile(differences, [0.025, 0.975], axis=0, method="linear")
        for i, model in enumerate((*MODELS, "fqi")):
            yield {
                "symbol": symbol, "validation_year": year, "period": "Q1-Q3" if year == 2026 else "annual",
                "first_session": days[0], "last_session": days[-1], "sessions": n,
                "condition": "market", "model": model, "block_sessions": block,
                "draws": DRAWS, "rng_seed": seed, "booked_return_pct": observed[i + 1],
                "buy_hold_return_pct": observed[0], "net_return_minus_buy_hold_pp": observed[i + 1] - observed[0],
                "ci_lower_pp": lower[i], "ci_upper_pp": upper[i],
            }


def main():
    rows = [row for symbol in SYMBOLS for year in CALENDAR for row in evaluate(symbol, year)]
    write_csv(ROOT / "research/robust_bootstrap.csv", list(rows[0]), rows)
    print(f"{len(rows)} paired 95% percentile intervals with {DRAWS:,} draws each")


if __name__ == "__main__":
    main()
