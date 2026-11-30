"""Restore and verify the 2025 market inputs without fitting or evaluating a model."""
import argparse
import ast
import csv
import hashlib
import json
from bisect import bisect_right
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

from src.execution import Dividend, Session
from src.fetch_market import FIELDS, MARKET, ROOT, SYMBOLS, day_at, fetch, ts, write_csv
from src.market_data import load_bars, make_rows


HOLDOUT = ROOT / "data/local/holdout-2025/market"
SNAPSHOT = ROOT / "research/holdout_market_snapshot.json"
DIVIDENDS = ROOT / "research/holdout_market_dividends.psv"


def snapshot():
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore():
    """These canonical equity bars matched the pinned KRX archive on all five fields."""
    expected = snapshot()
    HOLDOUT.mkdir(parents=True, exist_ok=True)
    for symbol, digest in expected["ohlcv_sha256"].items():
        dest = HOLDOUT / (symbol + ".csv")
        if dest.is_file() and checksum(dest) == digest:
            continue
        params = {"symbol": symbol, "requestType": 1, "startTime": "20250101",
                  "endTime": "20251231", "timeframe": "day"}
        url = "https://api.finance.naver.com/siseJson.naver?" + urlencode(params)
        data = ast.literal_eval(fetch(url).decode("utf-8").strip())
        rows = []
        for raw in data[1:]:
            day = datetime.strptime(raw[0], "%Y%m%d").date()
            values = raw[1:6]
            if day.year != 2025 or len(values) != 5:
                raise ValueError(f"Invalid 2025 input for {symbol}")
            if symbol in SYMBOLS and any(not float(v).is_integer() for v in values):
                raise ValueError(f"Expected unadjusted integer stock data for {symbol}")
            if symbol in SYMBOLS:
                values = list(map(int, values))
            rows.append({"date": day.isoformat(), **dict(zip(FIELDS[1:], values))})
        with TemporaryDirectory(dir=HOLDOUT) as temp:
            candidate = Path(temp) / dest.name
            write_csv(candidate, FIELDS, sorted(rows, key=lambda r: r["date"]))
            if checksum(candidate) != digest:
                raise ValueError(f"The 2025 {symbol} source changed; recheck against the archived exchange input")
            candidate.replace(dest)


def test_year_bars(symbol):
    info = snapshot()
    path = HOLDOUT / (symbol + ".csv")
    if checksum(path) != info["ohlcv_sha256"][symbol]:
        raise ValueError(f"Unexpected 2025 snapshot for {symbol}")
    bars = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            d = date.fromisoformat(row["date"])
            bar = {k: float(row[k]) for k in FIELDS[1:]}
            if (d.year != 2025 or row["date"] in bars or bar["low"] <= 0 or bar["volume"] <= 0
                    or not bar["low"] <= min(bar["open"], bar["close"]) <= max(bar["open"], bar["close"]) <= bar["high"]):
                raise ValueError(f"Invalid or untradeable bar for {symbol} at {d}")
            bars[row["date"]] = bar
    if (len(bars), min(bars), max(bars)) != (info["sessions"], info["start"], info["end"]):
        raise ValueError(f"Incomplete holdout calendar for {symbol}")
    return bars


def market_rows(symbol):
    """Market feature and target dictionaries, including the 2024/2025 boundary."""
    if symbol not in SYMBOLS:
        raise ValueError("Unknown study stock")
    recent = test_year_bars(symbol)
    index = test_year_bars("KOSPI")
    if recent.keys() != index.keys() or snapshot()["split_count"][symbol]:
        raise ValueError(f"Review 2025 calendar or splits for {symbol}")
    bars = load_bars(MARKET / "exchange" / f"{symbol}.csv") | recent
    market = load_bars(MARKET / "raw/KOSPI.csv") | index
    return list(make_rows(symbol, bars, market))


def sessions_2025(symbol):
    """Only 2025 ex-date rights belong to a new account starting in cash."""
    bars = test_year_bars(symbol)
    dates = sorted(date.fromisoformat(d) for d in bars)
    ex_dates = snapshot()["dividend_ex_dates"][symbol]
    rights = {}
    with DIVIDENDS.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="|"):
            if row["symbol"] != symbol:
                continue
            record = date.fromisoformat(row["record_date"])
            ex = date.fromisoformat(row["ex_date"])
            if record.year != 2025 or ex != dates[bisect_right(dates, record)-2] or ex in rights:
                raise ValueError(f"Unverified distribution for {symbol} {record}")
            if not row["amount"]:
                if (symbol, record.isoformat()) != ("005930", "2025-12-31") or any(
                        row[k] for k in ("announced", "time_kst", "pay_date")):
                    raise ValueError("Unexpected unpriced dividend")
                rights[ex] = Dividend(None, None, None)
                continue
            published = date.fromisoformat(row["announced"])
            if row["time_kst"]:
                # SK hynix's downward correction was already public before the ex-day opening.
                if (symbol, published, row["time_kst"]) != ("000660", ex, "07:53"):
                    raise ValueError("Unexpected timed dividend amendment")
                known = ex
            else:
                known = dates[bisect_right(dates, published)]
            pay = date.fromisoformat(row["pay_date"])
            if not dates[0] <= published <= known <= pay <= dates[-1] or pay not in dates:
                raise ValueError("Invalid dividend availability or payment")
            rights[ex] = Dividend(Decimal(row["amount"]), pay, known)
    if [d.isoformat() for d in sorted(rights)] != ex_dates:
        raise ValueError(f"Corporate-action feed and 2025 rights differ for {symbol}")
    result = []
    previous = date(2024, 12, 30)
    for d in dates:
        bar = bars[d.isoformat()]
        result.append(Session(d, previous, Decimal(str(bar["open"])), Decimal(str(bar["close"])),
                              "open", True, dividends=(rights[d],) if d in rights else ()))
        previous = d
    return result


def audit_sources():
    """Optional independent KRX Parquet and dividend-date audit. Requires pyarrow."""
    import pyarrow.parquet as parquet

    info = snapshot()
    archive = HOLDOUT / "marcap-2025.parquet"
    if not archive.is_file():
        archive.write_bytes(fetch(info["marcap_url"]))
    if checksum(archive) != info["marcap_sha256"]:
        raise ValueError("Wrong KRX archive revision")
    fields = [k.title() for k in FIELDS[1:]]
    for symbol in SYMBOLS:
        table = parquet.read_table(archive, columns=["Date", "Market", *fields],
                                   filters=[("Code", "=", symbol)]).to_pylist()
        bars = test_year_bars(symbol)
        if len(table) != len(bars) or set(bars) != {r["Date"].date().isoformat() for r in table}:
            raise ValueError(f"Exchange calendar mismatch for {symbol}")
        for r in table:
            if r["Market"] != "KOSPI" or any(r[k] != bars[r["Date"].date().isoformat()][k.lower()] for k in fields):
                raise ValueError(f"KRX OHLCV disagreement for {symbol} {r['Date']}")
        params = urlencode({"period1": ts(date(2025, 1, 1)), "period2": ts(date(2025, 12, 31)) + 86400,
                            "interval": "1d", "events": "div,splits"})
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}.KS?" + params
        events = json.loads(fetch(url))["chart"]["result"][0].get("events", {})
        actual = sorted(day_at(r["date"]).isoformat() for r in events.get("dividends", {}).values())
        if actual != info["dividend_ex_dates"][symbol] or set(events) != {"dividends"}:
            raise ValueError(f"Corporate-action feed mismatch for {symbol}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--audit-sources", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        restore()
    if args.audit_sources:
        audit_sources()
    for symbol in SYMBOLS:
        sessions = sessions_2025(symbol)
        rows = market_rows(symbol)
        if len([r for r in rows if r["date"].startswith("2025")]) != len(sessions):
            raise ValueError("Inconsistent 2025 decision and execution calendars")
        print(f"{symbol}: verified {len(sessions)} holdout sessions, {sum(bool(s.dividends) for s in sessions)} ex-dates")


if __name__ == "__main__":
    main()
