"""Reconcile the daily-policy ledgers and publish every development seed and news contrast."""
from dataclasses import fields
from decimal import Decimal
from itertools import groupby
import json
from math import isclose, isfinite
from statistics import median

from src.execution import run_account
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.news_schema import CONDITIONS
from src.report import read
from src.rights import load_sessions
from src.server_train import RESULTS, SEEDS, YEARS, greedy
from src.source_comparison import SOURCE_PAIRS
from src.timing_benchmark import performance


def verified_cell(folder, sessions, symbol, year, seed, condition, reference):
    source = read(folder / "ledger.csv")
    if [r["day"] for r in source] != [s.day.isoformat() for s in sessions]:
        raise ValueError(f"Execution calendar mismatch: {folder}")
    targets = {}
    for r, session in zip(source, sessions, strict=True):
        q = float(r["q_cash"]), float(r["q_long"])
        if r["score"] or not all(map(isfinite, q)) or r["decision_day"] != session.previous_session.isoformat():
            raise ValueError(f"Invalid contemporaneous FQI values: {folder} on {session.day}")
        targets[session.previous_session] = greedy(q, int(r["prior_shares"]) > 0)
    replay = run_account(sessions, targets)
    for row, entry in zip(source, replay, strict=True):
        for field in fields(entry):
            value = getattr(entry, field.name)
            if row[field.name] != ("" if value is None else str(value)):
                raise ValueError(f"Replayed {field.name} mismatch: {folder} on {entry.day}")
    if not replay[-1].terminal or replay[-1].shares:
        raise ValueError(f"Final open was not liquidated: {folder}")
    ret, mdd = performance(replay)
    fills = sum(e.filled_qty > 0 for e in replay)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if not (isclose(ret, 100 * summary["book_return"], abs_tol=1e-10)
            and isclose(mdd, 100 * summary["book_max_drawdown"], abs_tol=1e-10)
            and (summary["trades"], summary["pending_end"], summary["execution_slippage_bps"]) ==
                (fills, replay[-1].pending_rights, 5)):
        raise ValueError(f"Account summary mismatch: {folder}")
    spells = [len(list(group)) for held, group in groupby(replay, key=lambda e: bool(e.shares)) if held]
    costs = sum((e.fee + e.sell_tax + e.slippage_cost for e in replay), Decimal(0))
    benchmarks = {key: float(reference[key]) for key in (
        "cash_return_pct", "buy_hold_return_pct", "ma20_return_pct", "cash_max_drawdown_pct",
        "buy_hold_max_drawdown_pct", "ma20_max_drawdown_pct")}
    return {
        "symbol": symbol, "validation_year": year, "condition": condition, "seed": seed,
        "sessions": len(replay), "booked_return_pct": ret, "booked_max_drawdown_pct": mdd,
        "trades": fills, "terminal_sell": int(replay[-1].order == "sell"),
        "holding_sessions": sum(spells), "holding_spells": len(spells),
        "median_spell_sessions": median(spells) if spells else "", "max_spell_sessions": max(spells, default=0),
        "spell_lengths": "|".join(map(str, spells)), "pending_rights": replay[-1].pending_rights,
        "total_trading_cost_krw": costs, **benchmarks,
        "logistic_return_pct": reference["booked_return_pct"],
        "logistic_max_drawdown_pct": reference["booked_max_drawdown_pct"],
        "return_minus_logistic_pp": ret - float(reference["booked_return_pct"]),
        "return_minus_buy_hold_pp": ret - benchmarks["buy_hold_return_pct"],
    }


def verified_pairs(year_dir, cells):
    records = read(year_dir / "source-comparison/fqi.csv")
    keys = {(int(r["seed"]), r["contrast"]) for r in records}
    expected = {(seed, name) for seed in SEEDS for name, _, _ in SOURCE_PAIRS}
    if keys != expected or len(records) != len(expected):
        raise ValueError(f"Incomplete paired source contrasts: {year_dir}")
    for r in records:
        seed = int(r["seed"])
        first = cells[r["etoday_condition"], seed]
        second = cells[r["union_condition"], seed]
        daily = read(year_dir / "source-comparison" / r["contrast"] / f"fqi-{seed}" / "daily.csv")
        changed = sum(x["filled_side_changed"] == "1" and x["forced_liquidation_day"] == "0" for x in daily)
        if ((r["symbol"], int(r["validation_year"]), r["model"], int(r["slippage_bps"])) !=
                (first["symbol"], first["validation_year"], f"fqi-{seed}", 5)
                or len(daily) != first["sessions"] or changed != int(r["filled_side_changed_nonterminal_days"])):
            raise ValueError(f"Account mismatch in source comparisons: {year_dir}")
        for field, key in (("net_return_delta_pp", "booked_return_pct"),
                           ("drawdown_delta_pp", "booked_max_drawdown_pct")):
            if not isclose(float(r[field]), second[key] - first[key], abs_tol=1e-9):
                raise ValueError(f"Source {field} disagrees with paired ledgers: {year_dir}")
    return records


def main():
    original = read(ROOT / "research/development_validation.csv")
    logistic = {(r["symbol"], int(r["validation_year"]), r["condition"]): r
                for r in original if r["model"] == "logistic"}
    rows, pairs = [], []
    for symbol in SYMBOLS:
        sessions = load_sessions(symbol)
        for year in YEARS:
            evaluation = [s for s in sessions if s.day.year == year]
            folder = RESULTS / "fqi-daily/paired-observed" / symbol / str(year)
            cells = {}
            for condition in CONDITIONS:
                reference = logistic[symbol, year, condition]
                if len(evaluation) != int(reference["forecast_days"]) + int(reference["horizon"]):
                    raise ValueError("Reference logistic and daily FQI calendars differ")
                for seed in SEEDS:
                    cells[condition, seed] = verified_cell(folder / condition / f"fqi-{seed}", evaluation,
                                                          symbol, year, seed, condition, reference)
            rows.extend(cells.values())
            pairs.extend(verified_pairs(folder, cells))
    write_csv(ROOT / "research/development_fqi.csv", list(rows[0]), rows)
    write_csv(ROOT / "research/development_fqi_sources.csv", list(pairs[0]), pairs)
    print(f"Replayed {len(rows)} FQI ledgers; reconciled {len(pairs)} paired news-source contrasts.")


if __name__ == "__main__":
    main()
