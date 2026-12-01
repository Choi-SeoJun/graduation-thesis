"""Reconcile 2025 server FQI ledgers and benchmark date choice at the same realized exposure."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.fqi_report import verified_cell, verified_pairs
from src.fqi_timing import benchmark_ledger
from src.holdout_market import DIVIDENDS, SNAPSHOT, market_rows, sessions_2025
from src.holdout_report import baselines
from src.holdout_test import COVERAGE, DAILY, OUT as SUPERVISED, YEAR, HORIZON, save_baselines
from src.news_schema import CONDITIONS
from src.report import read
from src.server_setup import MANIFEST, digest
from src.server_train import SEEDS
from src.timing_benchmark import DRAWS, reproduce_reference

PUBLIC = ROOT / "research"


def logistic_references(rows):
    selected = [r for r in rows if r["validation_year"] == str(YEAR) and r["model"] == "logistic"]
    indexed = {(r["symbol"],r["condition"]): r for r in selected}
    if set(indexed) != set(product(SYMBOLS, CONDITIONS)) or len(indexed) != len(selected):
        raise ValueError("Missing or duplicate 2025 logistic comparators")
    for reference in selected:
        if (int(reference["horizon"]), int(reference["slippage_bps"]), int(reference["forecast_days"])) != (5,5,237):
            raise ValueError("Incorrect calendar, forecast horizon or costs in 2025 logistic comparator")
    return indexed


def checked_references(symbol, sessions, references, verify_logistic):
    with TemporaryDirectory() as temporary:
        path = Path(temporary)
        save_baselines(path, market_rows(symbol), sessions)
        rebuilt = baselines(path)
    for tag in CONDITIONS:
        ref = references[symbol,tag]
        if len(sessions) != int(ref["forecast_days"]) + HORIZON:
            raise ValueError("2025 account and published logistic calendar mismatch")
        for key,value in rebuilt.items():
            if not isclose(float(ref[key]), float(value), rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"Rebuilt baseline for {symbol}/{tag} disagrees on {key}")
        if verify_logistic:
            stage = "market" if tag == "market" else "news"
            archive = SUPERVISED / symbol / stage / tag / "logistic/ledger.csv"
            reproduce_reference(sessions, archive, ref)


def account_tables(verify_logistic=False):
    from src.holdout_fqi import HOLDOUT_RUNS

    references = logistic_references(read(PUBLIC / "holdout_validation.csv"))
    rows, pairs = [], []
    for symbol in SYMBOLS:
        sessions = sessions_2025(symbol)
        checked_references(symbol, sessions, references, verify_logistic)
        folder = HOLDOUT_RUNS / symbol / str(YEAR)
        completion = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
        info = completion["inputs"]
        expected = dict(symbol=symbol, year=YEAR, method="fqi-daily", seeds=list(SEEDS),
                        conditions=list(CONDITIONS), sessions=242, training_sessions=1231,
                        first_training_execution="2020-01-02", training_reward_through="2024-12-30",
                        first_decision="2024-12-30", first_execution="2025-01-02", last_execution="2025-12-30",
                        input_sha256={p.name:digest(p) for p in (MANIFEST,SNAPSHOT,DIVIDENDS,COVERAGE,DAILY)})
        if any(info[k] != v for k,v in expected.items()):
            raise ValueError(f"FQI fold dates, seeds, features or inputs changed for {symbol}")
        checksums = {p.relative_to(folder).as_posix():digest(p) for p in folder.rglob("*")
                     if p.is_file() and p.name != "completed.json"}
        if checksums != completion["output_sha256"]:
            raise ValueError(f"Archived server result checksum failed for {symbol}")
        cells = {}
        for tag,seed in product(CONDITIONS, SEEDS):
            ref = references[symbol,tag]
            cell = verified_cell(folder / tag / f"fqi-{seed}", sessions, symbol, YEAR, seed, tag, ref)
            cell.update(logistic_trades=ref["trades"], logistic_holding_sessions=ref["holding_sessions"],
                        logistic_pending_rights=ref["pending_rights"], buy_hold_pending_rights=ref["buy_hold_pending_rights"],
                        ma20_pending_rights=ref["ma20_pending_rights"],
                        return_minus_cash_pp=cell["booked_return_pct"] - cell["cash_return_pct"],
                        return_minus_ma20_pp=cell["booked_return_pct"] - cell["ma20_return_pct"])
            cells[tag,seed] = cell
        rows.extend(cells.values())
        pairs.extend(verified_pairs(folder, cells))
    if (len(rows),len(pairs)) != (75,30):
        raise ValueError("Incomplete FQI accounts or per-seed news pairs")
    write_csv(PUBLIC / "holdout_fqi.csv", list(rows[0]), rows)
    write_csv(PUBLIC / "holdout_fqi_sources.csv", list(pairs[0]), pairs)
    print(f"Replayed {len(rows)} accounts, {sum(r['sessions'] for r in rows):,} daily records; reconciled {len(pairs)} news pairs")


def timing_cell(task):
    from src.holdout_fqi import HOLDOUT_RUNS

    symbol,seed = task
    folder = HOLDOUT_RUNS / symbol / str(YEAR)
    if not (folder / "completed.json").is_file():
        raise ValueError(f"Unfinished 2025 fit for {symbol}")
    return benchmark_ledger(symbol, YEAR, seed, sessions_2025(symbol), folder / "market" / f"fqi-{seed}/ledger.csv")


def timing_table(jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(timing_cell, product(SYMBOLS,SEEDS)))
    if len(rows) != 15 or any(r["draws"] != DRAWS or r["sessions"] != 242 for r in rows):
        raise ValueError("Incorrect number of held-out policy calendars")
    for r in rows:
        if r["possible_schedules"] == 1 and (
                r["return_ties"] != DRAWS or r["drawdown_ties"] != DRAWS):
            raise ValueError("A fixed date schedule must reproduce the observed account in every draw")
    write_csv(PUBLIC / "holdout_fqi_timing.csv", list(rows[0]), rows)
    print(f"Compared {len(rows)} market-only policies with {sum(r['draws'] for r in rows):,} calendars")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("accounts","timing","all"), default="all")
    parser.add_argument("--jobs", type=int, choices=range(1,16), default=5)
    parser.add_argument("--verify-logistic-ledgers", action="store_true",
                        help="Also replay the 15 original logistic ledgers; requires the private 2025 supervised archive.")
    args = parser.parse_args()
    if args.stage in ("accounts","all"):
        account_tables(args.verify_logistic_ledgers)
    if args.stage in ("timing","all"):
        timing_table(args.jobs)


if __name__ == "__main__":
    main()
