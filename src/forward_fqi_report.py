"""Reconcile frozen 2026 Q1–Q3 daily FQI accounts with the published supervised accounts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from datetime import date
from decimal import Decimal
from itertools import product
import json
from math import isclose, isfinite

from src.execution import run_account, sma20_target
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.forward_fqi import FORWARD_RUNS, TAGS, check_completed, prepare
from src.forward_market import price_panel, restore, sessions_for
from src.forward_test import MODELS, OUT as SUPERVISED, PUBLISHED, period_rows
from src.fqi_timing import benchmark_ledger
from src.report import read
from src.server_train import SEEDS, greedy, threshold
from src.timing_benchmark import DRAWS

PUBLIC = ROOT / "research"
BASELINES = ("cash", "buy_hold", "ma20")
PERIODS = {"Q1-Q3": (182,177), "Q1": (59,59), "Q2": (61,61), "Q3": (62,57)}
ACCOUNT_FIELDS = ("first_session", "last_session", "sessions", "start_booked_krw", "end_booked_krw",
                  "booked_return_pct", "booked_max_drawdown_pct", "trades", "holding_days", "fee_krw",
                  "sell_tax_krw", "slippage_krw", "total_cost_krw", "paid_gross_dividend_krw",
                  "pending_rights", "days_with_unpriced_rights")


def published_references(rows):
    expected = {(s,tag,name,p) for s,tag,name,p in product(SYMBOLS,TAGS,MODELS,PERIODS)}
    expected.update((s,"baseline",name,p) for s,name,p in product(SYMBOLS,BASELINES,PERIODS))
    refs = {(r["symbol"],r["condition"],r["strategy"],r["period"]):r for r in rows}
    if len(refs) != len(rows) or set(refs) != expected:
        raise ValueError("Missing, duplicate or unexpected published 2026 comparator")
    for (_,tag,_,period),r in refs.items():
        sessions,scored = PERIODS[period]
        if int(r["sessions"]) != sessions or (tag != "baseline" and
                (int(r["horizon"]),int(r["forecast_days"]),int(r["train_rows"])) != (5,scored,1467)):
            raise ValueError("Published period, training count or forecast coverage changed")
    return refs


def checked_replay(path, sessions, model):
    """Use archived decision scores and actual prior holdings to reconstruct every ledger field."""
    source = read(path)
    if [r["day"] for r in source] != [str(s.day) for s in sessions]:
        raise ValueError(f"Execution calendar mismatch in {path}")
    scores = {}
    for s,r in zip(sessions, source, strict=True):
        if r["decision_day"] != str(s.previous_session):
            raise ValueError(f"Shifted decision day in {path}")
        if model == "fqi":
            score = float(r["q_cash"]), float(r["q_long"])
            if r["score"] or not all(map(isfinite, score)):
                raise ValueError(f"Missing or invalid action values in {path}")
        else:
            score = float(r["score"])
            if not 0 <= score <= 1 or r["q_cash"] or r["q_long"]:
                raise ValueError(f"Invalid supervised prediction in {path}")
        scores[s.previous_session] = score
    policy = greedy if model == "fqi" else threshold
    ledger = run_account(sessions, lambda d,h: policy(scores[d], h))
    for entry,row in zip(ledger, source, strict=True):
        for field in fields(entry):
            value = getattr(entry, field.name)
            if row[field.name] != ("" if value is None else str(value)):
                raise ValueError(f"Replayed {field.name} mismatch on {entry.day} in {path}")
    return ledger


def check_comparator(ledger, symbol, tag, name, refs):
    for row in period_rows(symbol, tag, name, ledger, None):
        ref = refs[symbol,tag,name,row["period"]]
        for field in ACCOUNT_FIELDS:
            if str(row[field]) != ref[field]:
                raise ValueError(f"{symbol}/{tag}/{name}/{row['period']}: published {field} differs")


def check_references(symbol, sessions, refs, verify_supervised):
    prices = price_panel(symbol)
    closes = [r["close"] for r in prices]
    ma = {date.fromisoformat(r["date"]):sma20_target(closes[i-19:i+1])
          for i,r in enumerate(prices) if i >= 19}
    for name,targets in (("cash",{}), ("buy_hold",{sessions[0].previous_session:True}), ("ma20",ma)):
        check_comparator(run_account(sessions, targets), symbol, "baseline", name, refs)
    if verify_supervised:
        for tag,name in product(TAGS,MODELS):
            ledger = checked_replay(SUPERVISED / symbol / tag / name / "ledger.csv", sessions, name)
            check_comparator(ledger, symbol, tag, name, refs)


def account_rows(symbol, tag, seed, folder, sessions, refs):
    ledger = checked_replay(folder / "ledger.csv", sessions, "fqi")
    periods = period_rows(symbol, tag, "fqi", ledger, None)
    whole = periods[0]
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (not ledger[-1].terminal or ledger[-1].shares or
            not isclose(float(whole["booked_return_pct"]), 100 * summary["book_return"], abs_tol=1e-9) or
            not isclose(float(whole["booked_max_drawdown_pct"]), 100 * summary["book_max_drawdown"], abs_tol=1e-9) or
            (whole["trades"],whole["pending_rights"],whole["days_with_unpriced_rights"],5,5) !=
            (summary["trades"],summary["pending_end"],summary["unvalued_days"],
             summary["execution_slippage_bps"],summary["fqi_exploration_slippage_bps"])):
        raise ValueError(f"FQI account summary disagrees with its ledger in {folder}")
    result = []
    for row in periods:
        period = row["period"]
        out = dict(symbol=symbol, condition=tag, seed=seed, period=period)
        out.update({key: row[key] for key in ACCOUNT_FIELDS})
        for name in (*MODELS,*BASELINES):
            ref = refs[symbol,tag if name in MODELS else "baseline",name,period]
            if any(str(row[k]) != ref[k] for k in ("first_session","last_session","sessions")):
                raise ValueError(f"Calendar differs for {symbol}/{tag}/{period}/{name}")
            ref_return = Decimal(ref["booked_return_pct"])
            out[f"{name}_return_pct"] = ref_return
            out[f"{name}_max_drawdown_pct"] = ref["booked_max_drawdown_pct"]
            out[f"return_minus_{name}_pp"] = row["booked_return_pct"] - ref_return
        result.append(out)
    return result


def timing_cell(key):
    symbol,seed = key
    path = FORWARD_RUNS / symbol / "2026/market" / f"fqi-{seed}/ledger.csv"
    return benchmark_ledger(symbol, 2026, seed, sessions_for(symbol), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("accounts","timing","all"), default="all")
    parser.add_argument("--jobs", type=int, choices=range(1,16), default=5)
    parser.add_argument("--verify-supervised-ledgers", action="store_true",
                        help="Replay the 27 original supervised ledgers and compare all four periods.")
    args = parser.parse_args()
    restore()
    refs = published_references(read(PUBLISHED))
    rows = []
    for symbol in SYMBOLS:
        _,_,sessions,_,info = prepare(symbol)
        folder = FORWARD_RUNS / symbol / "2026"
        check_completed(folder, info)
        if list(TAGS) != info["conditions"] or list(SEEDS) != info["seeds"]:
            raise ValueError(f"2026 FQI inputs or seed list changed for {symbol}")
        if args.stage in ("accounts","all"):
            check_references(symbol, sessions, refs, args.verify_supervised_ledgers)
            for tag,seed in product(TAGS,SEEDS):
                rows.extend(account_rows(symbol, tag, seed, folder / tag / f"fqi-{seed}", sessions, refs))
    if rows:
        if len(rows) != 180:
            raise ValueError("Incomplete FQI account and quarter table")
        write_csv(PUBLIC / "forward_2026_fqi.csv", list(rows[0]), rows)
        print("Replayed 45 FQI accounts, 8,190 daily records and 180 period rows.")
    if args.stage in ("timing","all"):
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            timing = list(pool.map(timing_cell, product(SYMBOLS,SEEDS)))
        for row in timing:
            if row["sessions"] != 182 or row["draws"] != DRAWS or (row["possible_schedules"] == 1 and
                    (row["return_ties"],row["drawdown_ties"]) != (DRAWS,DRAWS)):
                raise ValueError("Invalid 2026 exposure-matched calendar")
        write_csv(PUBLIC / "forward_2026_fqi_timing.csv", list(timing[0]), timing)
        print(f"Compared {len(timing)} market-only policies with {sum(r['draws'] for r in timing):,} calendars.")


if __name__ == "__main__":
    main()
