"""Summarize realized net daily returns by KOSPI trend known before each open."""
from datetime import date
from statistics import median

from src.fetch_market import MARKET, ROOT, SYMBOLS, write_csv
from src.forward_market import load_recent
from src.holdout_market import test_year_bars
from src.market_data import load_bars
from src.server_train import SEEDS, YEARS


def previous_trends(closes):
    """At open i, compare the two closes at i-1 and i-61, including across years."""
    days = sorted(closes)
    return {
        days[i]: 100 * (closes[days[i-1]] - closes[days[i-61]]) / closes[days[i-61]]
        for i in range(61, len(days))
    }


def classify(trend_pct, cutoff):
    if trend_pct > cutoff:
        return "up"
    if trend_pct < -cutoff:
        return "down"
    return "flat"


def summarize(symbol, period, days, returns, trends):
    import numpy as np

    # Keep the original account and its overnight position on a regime change.
    for cutoff in (3, 5, 7):
        labels = np.array([classify(trends[day], cutoff) for day in days])
        for label in ("up", "flat", "down"):
            mask = labels == label
            if not mask.any():
                continue
            means = {k: float(v[mask].mean()) * 10_000 for k, v in returns.items()}
            row = dict(symbol=symbol, period=period, cutoff_pct=cutoff, regime=label,
                       sessions=int(mask.sum()), buy_hold_bp=means["buy_hold"])
            means["fqi"] = median(means[f"fqi-{seed}"] for seed in SEEDS)
            for model in ("logistic", "forest", "fqi"):
                row[f"{model}_bp"] = means[model]
                row[f"{model}_minus_hold_bp"] = means[model] - means["buy_hold"]
            yield row


def main():
    import numpy as np

    from src.robust_bootstrap import daily_returns

    bars = load_bars(MARKET / "raw/KOSPI.csv") | test_year_bars("KOSPI") | load_recent("KOSPI")
    trends = previous_trends({date.fromisoformat(k): v["close"] for k, v in bars.items()})
    rows = []
    for symbol in SYMBOLS:
        history = {}
        for year in (*YEARS, 2025, 2026):
            days, returns = daily_returns(symbol, year)
            if tuple(days) != tuple(sorted(day for day in trends if day.year == year)):
                raise ValueError(f"{symbol} {year}: index and trading calendars disagree")
            history[year] = days, returns
            rows.extend(summarize(symbol, str(year), days, returns, trends))
        # Pool only development days. Each annual account still starts from cash.
        days = [day for year in YEARS for day in history[year][0]]
        pooled = {k: np.concatenate([history[y][1][k] for y in YEARS]) for k in returns}
        rows.extend(summarize(symbol, "2022-2024", days, pooled, trends))
    write_csv(ROOT / "research/robust_regimes.csv", list(rows[0]), rows)


if __name__ == "__main__":
    main()
