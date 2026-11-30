"""Score the frozen five-session strategy on 2025, with separate market and news outputs."""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from src.execution import run_account, sma20_target
from src.fetch_market import ROOT, SYMBOLS, write_csv, write_json
from src.market_data import FEATURES
from src.news_schema import CONDITIONS, CONTRACT, EARNINGS, UNION_CONTRACT, earnings_values
from src.report import read
from src.server_setup import MANIFEST, digest, verify
from src.server_train import forecast_diagnostics, read_panel, record_result, replay_policy, supervised, threshold, values
from src.source_comparison import compare_runs


YEAR = 2025
HORIZON = 5
OUT = ROOT / "data/local/final-2025"
DAILY = ROOT / "research/holdout_news_daily.csv"
COVERAGE = ROOT / "research/holdout_news_coverage.json"
MODELS = ("logistic", "forest")


def audited_news(symbol, dates):
    coverage = json.loads(COVERAGE.read_text(encoding="utf-8"))
    if symbol not in coverage["ready_symbols"] or coverage["daily_sha256"] != digest(DAILY):
        raise ValueError(f"Full-year news coverage has not been verified for {symbol}")
    table = {}
    for row in read(DAILY):
        if row["symbol"] != symbol:
            continue
        day = row["date"]
        if day in table:
            raise ValueError(f"Duplicate news observation on {day}")
        counts = {name: int(row[name]) for name in (*CONTRACT, *UNION_CONTRACT)}
        if any(v < 0 for v in counts.values()):
            raise ValueError(f"Negative contract count on {day}")
        table[day] = {**counts, **earnings_values(row)}
    if set(table) != set(dates):
        raise ValueError(f"News and market calendars disagree for {symbol}")
    return table


def frozen_fold(past, price_rows, sessions, news=None):
    """Reuse exact training rows. Extend only the last close's evaluation dates and label."""
    train = [r for r in past if r["target_up_5"] != "" and r["label_end_date_5"] < "2025-01-01"]
    if len(train) != 1225 or len(past) != 1231:
        raise ValueError("Development sample differs from the frozen setup")
    by_date = {r["date"]: r for r in price_rows}
    dates = [s.day.isoformat() for s in sessions]
    expected = [past[-1]["date"], *dates]
    if (not dates or dates != sorted(set(dates)) or any(d[:4] != "2025" for d in dates)
            or expected[:-1] != [s.previous_session.isoformat() for s in sessions]
            or [r["date"] for r in price_rows] != [r["date"] for r in past] + dates):
        raise ValueError("Price and execution calendars are not continuous across the holdout boundary")
    for key in FEATURES:
        if float(by_date[expected[0]][key]) != float(past[-1][key]):
            raise ValueError(f"Last development decision changed: {key}")
    decisions = []
    for index, day in enumerate(expected[:-1]):
        row = dict(by_date[day])
        end = index + 1 + HORIZON
        if (row["next_open_date"] != expected[index + 1]
                or (row["label_end_date_5"] or "") != (expected[end] if end < len(expected) else "")):
            raise ValueError(f"Invalid forward dates on {day}")
        target = row["target_up_5"]
        row["target_up_5"] = "" if target in (None, "") else str(target)
        if row["target_up_5"] not in (("0", "1") if end < len(expected) else ("",)):
            raise ValueError(f"Unresolved or extra five-day target on {day}")
        if news is not None:
            source = past[-1] if index == 0 else news[day]
            row.update({name: source[name] for name in (*CONTRACT, *UNION_CONTRACT, *EARNINGS)})
        decisions.append(row)
    return train, decisions


def save_baselines(path, price_rows, sessions):
    closes = [r["close"] for r in price_rows]
    average_targets = {date.fromisoformat(r["date"]): sma20_target(closes[i-19:i+1])
                       for i, r in enumerate(price_rows) if i >= 19}
    strategies = {"cash": {}, "buy_hold": {sessions[0].previous_session: True}, "ma20": average_targets}
    for name, targets in strategies.items():
        ledger = run_account(sessions, targets)
        record_result(path / "baselines" / name, ledger, lambda day, held: None, 5)


def evaluate(symbol, stage, work, prices, sessions, past, news):
    train, decisions = frozen_fold(past, prices, sessions, news)
    fits = ("market",) if stage == "market" else tuple(c for c in CONDITIONS if c != "market")
    by_day = {date.fromisoformat(r["date"]): r for r in decisions}
    if stage == "market":
        save_baselines(work, prices, sessions)
    comparisons = []
    for model in MODELS:
        for tag in fits:
            cols = (*FEATURES, *CONDITIONS[tag])
            if any(values(r, cols) is None for r in decisions):
                raise ValueError(f"Missing input for {symbol} {tag}")
            scores = supervised(train, decisions, model, cols, HORIZON)
            dest = work / tag / model
            diagnostics = forecast_diagnostics(train, decisions, scores, YEAR, HORIZON)
            if diagnostics["n"] != len(sessions) - HORIZON:
                raise ValueError("Forecast sample size differs from the realized calendar")
            write_json(dest / "forecast-diagnostics.json", diagnostics)
            replay_policy(dest, sessions, lambda day, holding: scores.get(day), threshold, False)
        if stage == "news":
            comparisons.extend(compare_runs(work, symbol, YEAR, model, 11, by_day, False))
    if comparisons:
        write_csv(work / "source-comparison/supervised.csv", list(comparisons[0]), comparisons)
    return {"stock": symbol, "stage": stage, "protocol": "1cbb6c2", "train_rows": len(train),
            "train_last_label_end": max(r["label_end_date_5"] for r in train),
            "sessions": len(sessions), "first_session": str(sessions[0].day), "last_session": str(sessions[-1].day),
            "news_daily_sha256": digest(DAILY) if stage == "news" else None,
            "development_manifest_sha256": digest(MANIFEST),
            "evaluation_input_sha256": hashlib.sha256(json.dumps(
                [decisions, [str(s) for s in sessions]], default=str, sort_keys=True).encode()).hexdigest()}


def main():
    from src.holdout_market import market_rows, sessions_2025
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("market", "news"), required=True)
    parser.add_argument("--symbol", choices=SYMBOLS)
    args = parser.parse_args()
    if sklearn.__version__ != "1.7.2":
        raise ValueError("Use frozen scikit-learn 1.7.2")
    verify(json.loads(MANIFEST.read_text(encoding="utf-8")))
    for symbol in (args.symbol,) if args.symbol else SYMBOLS:
        result = OUT / symbol / args.stage
        if (result / "completed.json").is_file():
            print(f"{symbol} {args.stage} already completed; using stored results")
            continue
        sessions = sessions_2025(symbol)
        prices = market_rows(symbol)
        news = audited_news(symbol, [s.day.isoformat() for s in sessions]) if args.stage == "news" else None
        result.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=result.parent) as tmp:
            work = Path(tmp) / "result"
            meta = evaluate(symbol, args.stage, work, prices, sessions, read_panel(symbol, HORIZON), news)
            write_json(work / "completed.json", meta)
            work.rename(result)
        print(f"{symbol} {args.stage}: {meta['train_rows']} train rows, {meta['sessions']} evaluation sessions")


if __name__ == "__main__":
    main()
