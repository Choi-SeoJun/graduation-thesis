"""Publish aggregate statistics from the completed five-day development runs."""
import json
from decimal import Decimal
from math import isclose, isfinite

from src.baselines import OUTPUT as BASELINES
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.news_schema import CONDITIONS
from src.report import read as read_csv
from src.server_train import RESULTS, YEARS


MODELS = ("logistic", "forest")
STRATEGIES = ("cash", "buy_hold", "ma20")
FORECAST_DAYS = {2022: 241, 2023: 240, 2024: 239}
DIAGNOSTICS = ("training_up_rate", "up_rate", "majority_accuracy", "accuracy",
               "balanced_accuracy", "prevalence_brier", "brier")


def baseline_columns(records, symbol, year):
    values = {}
    for strategy in STRATEGIES:
        matches = [r for r in records if (r["symbol"], r["year"], r["strategy"])
                   == (symbol, str(year), strategy)]
        if len(matches) != 1:
            raise ValueError(f"Expected one {strategy} baseline for {symbol} in {year}")
        baseline = matches[0]
        values[f"{strategy}_return_pct"] = float(baseline["booked_return_pct"])
        values[f"{strategy}_max_drawdown_pct"] = float(baseline["booked_drawdown_pct"])
        values[f"{strategy}_pending_rights"] = int(baseline["unpriced_rights_at_end"])
    return values


def validation_cell(year_dir, symbol, year, condition, model, baselines, *, expected_days=None):
    path = year_dir / condition / model
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    diagnostic = json.loads((path / "forecast-diagnostics.json").read_text(encoding="utf-8"))
    if expected_days is None:
        expected_days = FORECAST_DAYS[year]
    if (diagnostic["horizon"], diagnostic["n"], summary["execution_slippage_bps"]) != (5, expected_days, 5):
        raise ValueError(f"Unexpected horizon, evaluation count or execution cost in {path}")
    if any(not 0 <= diagnostic[field] <= 1 for field in DIAGNOSTICS):
        raise ValueError(f"Invalid forecast diagnostic in {path}")
    if not isfinite(summary["book_return"]) or not 0 <= summary["book_max_drawdown"] <= 1:
        raise ValueError(f"Invalid account return or drawdown in {path}")
    ledger = read_csv(path / "ledger.csv")
    if len(ledger) != diagnostic["n"] + diagnostic["horizon"]:
        raise ValueError(f"Unexpected account session count in {path}")
    fee = sum(Decimal(row["fee"]) for row in ledger)
    sell_tax = sum(Decimal(row["sell_tax"]) for row in ledger)
    slippage = sum(Decimal(row["slippage_cost"]) for row in ledger)
    return {
        "symbol": symbol, "validation_year": year, "condition": condition, "model": model,
        "horizon": diagnostic["horizon"], "slippage_bps": summary["execution_slippage_bps"],
        "booked_return_pct": 100 * summary["book_return"],
        "booked_max_drawdown_pct": 100 * summary["book_max_drawdown"],
        "trades": summary["trades"], "pending_rights": summary["pending_end"],
        "holding_sessions": sum(int(row["shares"]) > 0 for row in ledger),
        "fee_krw": fee, "sell_tax_krw": sell_tax, "slippage_krw": slippage,
        "total_trading_cost_krw": fee + sell_tax + slippage,
        **baselines, "net_return_minus_buy_hold_pp": 100 * summary["book_return"] - baselines["buy_hold_return_pct"],
        "forecast_days": diagnostic["n"], **{field: diagnostic[field] for field in DIAGNOSTICS},
    }


def source_contrasts(year_dir, symbol, year, cells):
    comparisons = read_csv(year_dir / "source-comparison/supervised.csv")
    primary = [r for r in comparisons if r["contrast"] == "with-earnings" and r["slippage_bps"] == "5"]
    if sorted(r["model"] for r in primary) != sorted(MODELS):
        raise ValueError(f"Missing or duplicate models in source comparison for {symbol} {year}")
    contrasts = []
    for r in primary:
        model = r["model"]
        left = cells["contracts-earnings", model]
        right = cells["union-contracts-earnings", model]
        if (r["symbol"], r["validation_year"], r["etoday_condition"], r["union_condition"]) != (
                symbol, str(year), left["condition"], right["condition"]):
            raise ValueError(f"Source comparison keys disagree in {year_dir}")
        expected = {
            "etoday_book_return": left["booked_return_pct"] / 100, "union_book_return": right["booked_return_pct"] / 100,
            "etoday_book_drawdown": left["booked_max_drawdown_pct"] / 100,
            "union_book_drawdown": right["booked_max_drawdown_pct"] / 100,
            "net_return_delta_pp": right["booked_return_pct"] - left["booked_return_pct"],
            "drawdown_delta_pp": right["booked_max_drawdown_pct"] - left["booked_max_drawdown_pct"],
            "etoday_trades": left["trades"], "union_trades": right["trades"],
            "etoday_end_unvalued_rights": left["pending_rights"], "union_end_unvalued_rights": right["pending_rights"],
        }
        for field, value in expected.items():
            if not isclose(float(r[field]), value, rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"{field} disagrees with the two account summaries for {symbol} {year} {model}")
        daily = read_csv(year_dir / "source-comparison/with-earnings" / model / "daily.csv")
        changed = [day for day in daily if day["decision_changed"] == "1" and day["forced_liquidation_day"] == "0"]
        filled = [day for day in daily if day["filled_side_changed"] == "1" and day["forced_liquidation_day"] == "0"]
        if (len(changed), len(filled)) != (int(r["buy_sell_hold_changed_days"]), int(r["filled_side_changed_nonterminal_days"])):
            raise ValueError(f"Daily changed decision or fill counts disagree for {symbol} {year} {model}")
        contrasts.append({
            "symbol": symbol, "validation_year": year, "model": model, "contrast": r["contrast"], "slippage_bps": 5,
            "etoday_return_pct": left["booked_return_pct"], "union_return_pct": right["booked_return_pct"],
            "net_return_delta_pp": float(r["net_return_delta_pp"]),
            "etoday_max_drawdown_pct": left["booked_max_drawdown_pct"],
            "union_max_drawdown_pct": right["booked_max_drawdown_pct"], "drawdown_delta_pp": float(r["drawdown_delta_pp"]),
            "first_changed_decision_close": min((d["decision_close"] for d in changed), default=""),
            "first_changed_execution_open": min((d["execution_open"] for d in filled), default=""),
            **{field: int(r[field]) for field in (
                "eligible_policy_days", "source_input_changed_policy_days", "target_changed_days",
                "buy_sell_hold_changed_days", "filled_side_changed_nonterminal_days", "terminal_fill_side_changed",
                "etoday_trades", "union_trades", "etoday_end_unvalued_rights", "union_end_unvalued_rights")},
        })
    return contrasts


def main():
    baselines = read_csv(BASELINES / "annual.csv")
    validations, contrasts = [], []
    for symbol in SYMBOLS:
        for year in YEARS:
            year_dir = RESULTS / "paired-observed/h5" / symbol / str(year)
            common = baseline_columns(baselines, symbol, year)
            cells = {(condition, model): validation_cell(year_dir, symbol, year, condition, model, common)
                     for condition in CONDITIONS for model in MODELS}
            validations.extend(cells.values())
            contrasts.extend(source_contrasts(year_dir, symbol, year, cells))
    # Publish only after every required fold and both sides of each contrast have been checked.
    out = ROOT / "research"
    write_csv(out / "development_validation.csv", list(validations[0]), validations)
    write_csv(out / "development_source_contrasts.csv", list(contrasts[0]), contrasts)
    print(f"{len(validations)} model validation rows and {len(contrasts)} matched source contrasts")


if __name__ == "__main__":
    main()
