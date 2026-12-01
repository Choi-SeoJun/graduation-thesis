"""Compare sealed server results with the corresponding 2022–24 development accounts."""
import json
from statistics import median

from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.holdout_test import DAILY, MODELS, OUT, YEAR
from src.server_setup import digest
from src.news_schema import CONDITIONS
from src.report import read
from src.validation_report import STRATEGIES, source_contrasts, validation_cell


def history(records, symbol, model, metric, condition=None):
    rows = {int(r["validation_year"]): float(r[metric]) for r in records
            if r["symbol"] == symbol and r["model"] == model and
            (condition is None or r["condition"] == condition)}
    if set(rows) != {2022, 2023, 2024}:
        raise ValueError("Incomplete development reference")
    return {**{f"development_{y}_pp": v for y, v in sorted(rows.items())},
            "development_median_pp": median(rows.values())}


def baselines(directory):
    results = {}
    for name in STRATEGIES:
        summary = json.loads((directory / "baselines" / name / "summary.json").read_text(encoding="utf8"))
        results[f"{name}_return_pct"] = 100 * summary["book_return"]
        results[f"{name}_max_drawdown_pct"] = 100 * summary["book_max_drawdown"]
        results[f"{name}_pending_rights"] = summary["pending_end"]
    return results


def main():
    public = ROOT / "research"
    dev_accounts = read(public / "development_validation.csv")
    dev_sources = read(public / "development_source_contrasts.csv")
    accounts, differences, source_rows = [], [], []
    for symbol in SYMBOLS:
        market = OUT / symbol / "market"
        common = baselines(market)
        for stage in ("market", "news"):
            directory = OUT / symbol / stage
            sealed = directory / "completed.json"
            if stage == "news" and not sealed.exists():
                print(f"{symbol}: news comparison pending")
                continue
            meta = json.loads(sealed.read_text(encoding="utf8"))
            if (meta["stock"], meta["stage"], meta["train_rows"], meta["protocol"]) != (symbol, stage, 1225, "1cbb6c2"):
                raise ValueError(f"Unexpected final-test manifest in {directory}")
            if stage == "news" and meta["news_daily_sha256"] != digest(DAILY):
                raise ValueError(f"Stored news result does not match the published inputs for {symbol}")
            conditions = ["market"] if stage == "market" else [c for c in CONDITIONS if c != "market"]
            cells = {(c, m): validation_cell(directory, symbol, YEAR, c, m, common,
                                              expected_days=meta["sessions"] - 5) for c in conditions for m in MODELS}
            accounts.extend(cells.values())
            if stage == "market":
                for model in MODELS:
                    previous = history(dev_accounts, symbol, model, "net_return_minus_buy_hold_pp", "market")
                    current = cells["market", model]["net_return_minus_buy_hold_pp"]
                    differences.append({"symbol": symbol, "model": model, "comparison": "market_minus_buy_hold",
                                        **previous, "final_2025_pp": current,
                                        "change_from_development_median_pp": current - previous["development_median_pp"]})
            else:
                for r in source_contrasts(directory, symbol, YEAR, cells):
                    source_rows.append(r)
                    previous = history(dev_sources, symbol, r["model"], "net_return_delta_pp")
                    current = r["net_return_delta_pp"]
                    differences.append({"symbol": symbol, "model": r["model"], "comparison": "expanded_minus_etoday",
                                        **previous, "final_2025_pp": current,
                                        "change_from_development_median_pp": current - previous["development_median_pp"]})
    for filename, rows in (("holdout_validation.csv", accounts), ("holdout_comparison.csv", differences),
                           ("holdout_source_contrasts.csv", source_rows)):
        if rows:
            write_csv(public / filename, list(rows[0]), rows)
            print(f"{filename}: {len(rows)} rows")


if __name__ == "__main__":
    main()
