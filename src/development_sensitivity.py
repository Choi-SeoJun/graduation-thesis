"""Summarize the prespecified logistic development sensitivities from server accounts."""
import json
from math import isclose

from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.report import read as read_csv
from src.server_train import FEATURE_SETS, RESULTS, YEARS


def account(path, year, horizon, bps):
    forecast = json.loads((path / "forecast-diagnostics.json").read_text(encoding="utf-8"))
    sessions = {2022: 246, 2023: 245, 2024: 244}[year]
    if (forecast["horizon"], forecast["n"]) != (horizon, sessions - horizon):
        raise ValueError(f"Unexpected forecast evaluation dates in {path}")
    directory = path if bps == 5 else path / f"slippage-{bps}bp"
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary["execution_slippage_bps"] != bps:
        raise ValueError(f"Unexpected execution cost in {directory}")
    return summary


def compare(symbol, year, horizon, bps, family, reference, candidate, base, alternative):
    return {
        "symbol": symbol, "validation_year": year, "model": "logistic", "comparison": family,
        "horizon_sessions": horizon, "one_way_slippage_bps": bps,
        "reference": reference, "candidate": candidate,
        "reference_return_pct": 100 * base["book_return"],
        "candidate_return_pct": 100 * alternative["book_return"],
        "return_delta_pp": 100 * (alternative["book_return"] - base["book_return"]),
        "reference_max_drawdown_pct": 100 * base["book_max_drawdown"],
        "candidate_max_drawdown_pct": 100 * alternative["book_max_drawdown"],
        "reference_trades": base["trades"], "candidate_trades": alternative["trades"],
        "reference_pending_rights": base["pending_end"], "candidate_pending_rights": alternative["pending_end"],
    }


def news_comparisons(symbol, year):
    for horizon in (1, 5, 10):
        directory = RESULTS / "paired-observed" / f"h{horizon}" / symbol / str(year)
        matched = [r for r in read_csv(directory / "source-comparison/supervised.csv")
                   if r["model"] == "logistic" and r["contrast"] == "with-earnings"]
        costs = [0, 5, 10] if horizon == 5 else [5]
        if sorted(int(r["slippage_bps"]) for r in matched) != costs:
            raise ValueError(f"Missing or duplicate paired estimates in {directory}")
        for r in matched:
            bps = int(r["slippage_bps"])
            reference, candidate = "contracts-earnings", "union-contracts-earnings"
            if (r["symbol"], r["validation_year"], r["etoday_condition"], r["union_condition"]) != (
                    symbol, str(year), reference, candidate):
                raise ValueError(f"Unexpected comparison in {directory}")
            base, alternative = (account(directory / condition / "logistic", year, horizon, bps)
                                 for condition in (reference, candidate))
            pair = compare(symbol, year, horizon, bps, "contract_sources", reference, candidate, base, alternative)
            if not isclose(pair["return_delta_pp"], float(r["net_return_delta_pp"]), rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Return difference disagrees with source accounts in {directory}")
            yield pair


def market_comparisons(symbol, year):
    # Masked constant news columns in the main market-only logistic model carry zero coefficients.
    main = RESULTS / "paired-observed/h5" / symbol / str(year) / "market/logistic"
    reduced = RESULTS / "price-only/h5" / symbol / "features"
    estimates = {}
    for feature_set in FEATURE_SETS:
        path = main if feature_set == "all" else reduced / feature_set / str(year) / "market/logistic"
        estimates[feature_set] = account(path, year, 5, 5)
    for feature_set, estimate in estimates.items():
        yield compare(symbol, year, 5, 5, "market_features", "trend", feature_set, estimates["trend"], estimate)


def main():
    rows = []
    for symbol in SYMBOLS:
        for year in YEARS:
            rows.extend(news_comparisons(symbol, year))
            rows.extend(market_comparisons(symbol, year))
    write_csv(ROOT / "research/development_sensitivity.csv", list(rows[0]), rows)
    print(f"{len(rows)} development sensitivity comparisons")


if __name__ == "__main__":
    main()
