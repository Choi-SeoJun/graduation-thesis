"""Restore and audit the 2026 Q1–Q3 market panel. No estimators or accounts run here."""
import argparse
import ast
import csv
import json
from bisect import bisect_right
from datetime import date, datetime, timedelta
from decimal import Decimal
from urllib.parse import urlencode

from src.execution import Dividend, Session
from src.fetch_market import FIELDS, MARKET, ROOT, SYMBOLS, day_at, fetch, ts, write_csv
from src.holdout_market import checksum, test_year_bars
from src.market_data import load_bars, make_rows

LOCAL = ROOT / "data/local/forward-2026/market"
SNAPSHOT = ROOT / "research/forward_2026_market.json"
DIVIDENDS = ROOT / "research/forward_2026_dividends.psv"
START, END = date(2026, 1, 1), date(2026, 9, 30)
ARCHIVE = ("https://raw.githubusercontent.com/FinanceData/marcap/"
           "3879bfce7a89bcedba3769e97ccf3c42c8913a00/data/marcap-2026.parquet")


def naver_bars(symbol):
    params = dict(symbol=symbol, requestType=1, startTime="20260101", endTime="20260930", timeframe="day")
    url = "https://api.finance.naver.com/siseJson.naver?" + urlencode(params)
    source = ast.literal_eval(fetch(url).decode().strip())[1:]
    rows = []
    for raw_day, *raw in source:
        day = datetime.strptime(raw_day, "%Y%m%d").date()
        o, h, l, c, volume = raw[:5]
        if not START <= day <= END or not 0 < l <= min(o,c) <= max(o,c) <= h or volume <= 0:
            raise ValueError(f"Invalid {symbol} bar on {day}")
        if symbol in SYMBOLS and any(v != int(v) for v in (o,h,l,c,volume)):
            raise ValueError(f"Expected unadjusted integer equity bars on {day}")
        rows.append(dict(zip(FIELDS, (day.isoformat(),o,h,l,c,volume), strict=True)))
    dates = [r["date"] for r in rows]
    if dates != sorted(set(dates)) or (len(rows), dates[0], dates[-1]) != (182, "2026-01-02", "2026-09-30"):
        raise ValueError("Incomplete or unordered forward-test calendar")
    return rows


def exchange_bars(symbol, manifest):
    import pyarrow.parquet as parquet
    path = LOCAL / "krx-oct02.parquet"
    if not path.exists():
        path.write_bytes(fetch(ARCHIVE))
    if checksum(path) != manifest["archive_sha256"]:
        raise ValueError("KRX archive hash mismatch")
    rows = []
    for raw in parquet.read_table(path, columns=["Date","Market",*(k.title() for k in FIELDS[1:])],
                                  filters=[("Code","=",symbol)]).to_pylist():
        day = raw["Date"].date()
        if START <= day <= END:
            values = [raw[k.title()] for k in FIELDS[1:]]
            o,h,l,c,v = values
            if (raw["Market"] != "KOSPI" or not 0 < l <= min(o,c) <= max(o,c) <= h or v <= 0
                    or any(int(value) != value for value in values)):
                raise ValueError(f"Invalid exchange OHLCV on {symbol}/{day}")
            rows.append(dict(zip(FIELDS, (day.isoformat(), *map(int, values)), strict=True)))
    return sorted(rows, key=lambda r: r["date"])


def restore():
    manifest = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    LOCAL.mkdir(parents=True, exist_ok=True)
    for symbol, expected in manifest["ohlcv_sha256"].items():
        path = LOCAL / f"{symbol}.csv"
        if not path.exists():
            rows = naver_bars(symbol) if symbol == "KOSPI" else exchange_bars(symbol, manifest)
            write_csv(path, FIELDS, rows)
        if checksum(path) != expected:
            raise ValueError(f"{symbol}: local/source OHLCV differs from frozen extraction")
    if checksum(DIVIDENDS) != manifest["dividends_sha256"]:
        raise ValueError("2026 dividend inventory changed")


def load_recent(symbol):
    with (LOCAL / f"{symbol}.csv").open(encoding="utf-8", newline="") as stream:
        return {r["date"]: {k:float(r[k]) for k in FIELDS[1:]} for r in csv.DictReader(stream)}


def price_panel(symbol):
    recent = load_recent(symbol)
    index = load_recent("KOSPI")
    if recent.keys() != index.keys():
        raise ValueError("Forward-test stock and index calendars differ")
    bars = load_bars(MARKET / "exchange" / f"{symbol}.csv") | test_year_bars(symbol) | recent
    market = load_bars(MARKET / "raw/KOSPI.csv") | test_year_bars("KOSPI") | index
    if bars.keys() != market.keys():
        raise ValueError("Combined training and evaluation calendars differ")
    return list(make_rows(symbol, bars, market))


def sessions_for(symbol):
    bars = load_recent(symbol)
    dates = [date.fromisoformat(d) for d in sorted(bars)]
    rights = {}
    with DIVIDENDS.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream, delimiter="|"):
            if r["symbol"] != symbol:
                continue
            ex = date.fromisoformat(r["ex_date"])
            record = date.fromisoformat(r["record_date"])
            if dates[bisect_right(dates, record)-2] != ex or ex in rights:
                raise ValueError(f"Unverified ex-date {symbol}/{ex}")
            if not r["amount"]:
                if (symbol, record, r["announced"], r["pay_date"]) != ("005930", END, "", ""):
                    raise ValueError("Unexpected unpriced dividend")
                rights[ex] = Dividend(None, None, None)
            else:
                announced = date.fromisoformat(r["announced"])
                pay = date.fromisoformat(r["pay_date"])
                known = dates[bisect_right(dates, announced)]
                if pay not in dates or pay < max(ex, known):
                    raise ValueError(f"Invalid payment history for {symbol} on {pay}")
                rights[ex] = Dividend(Decimal(r["amount"]), pay, known)
    manifest = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    if [d.isoformat() for d in sorted(rights)] != manifest["dividend_ex_dates"][symbol]:
        raise ValueError("Expected and verified dividend dates differ")
    return [Session(d, prev, Decimal(str(bars[str(d)]["open"])), Decimal(str(bars[str(d)]["close"])),
                    "open", True, dividends=(rights[d],) if d in rights else ())
            for d, prev in zip(dates, [date(2025,12,30), *dates[:-1]], strict=True)]


def audit_sources():
    manifest = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    for symbol in (*SYMBOLS, "KOSPI"):
        recent = load_recent(symbol)
        params = dict(period1=ts(START), period2=ts(END+timedelta(days=1)), interval="1d", events="div,splits")
        ticker = "%5EKS11" if symbol == "KOSPI" else symbol + ".KS"
        api = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?" + urlencode(params)
        chart = json.loads(fetch(api))["chart"]["result"][0]
        quotes = chart["indicators"]["quote"][0]
        closes = {str(day_at(t)):v for t,v in zip(chart["timestamp"],quotes["close"],strict=True)}
        if recent.keys() != closes.keys():
            raise ValueError(f"Independent calendar mismatch for {symbol}")
        discrepancies = sorted(d for d,v in closes.items() if abs(recent[d]["close"] - v) > .01)
        if discrepancies != manifest["yahoo_close_discrepancy_dates"][symbol]:
            raise ValueError(f"Independent closing price mismatch for {symbol}")
        if symbol == "KOSPI":
            continue
        alt = {r["date"]:r for r in naver_bars(symbol)}
        if alt.keys() != recent.keys():
            raise ValueError(f"Forward exchange calendars differ for {symbol}")
        differences = {k:[d for d,v in recent.items() if v[k]!=alt[d][k]] for k in FIELDS[1:]}
        if (any(d < "2026-09-14" for dates in differences.values() for d in dates)
                or {k:len(dates) for k,dates in differences.items()} != manifest["naver_field_differences"][symbol]):
            raise ValueError(f"Unexpected Naver vs KRX archive difference for {symbol}")
        events = chart.get("events", {})
        dates = sorted(str(day_at(e["date"])) for e in events.get("dividends",{}).values())
        if set(events) != {"dividends"} or dates != manifest["dividend_ex_dates"][symbol]:
            raise ValueError(f"Independent corporate-action record differs for {symbol}")
        print(f"{symbol}: 182 audited exchange bars, {len(discrepancies)} Yahoo close discrepancies, "
              f"{len(dates)} ex-dates, no stock splits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-sources",action="store_true")
    args = parser.parse_args()
    restore()
    for stock in SYMBOLS:
        print(stock, len(sessions_for(stock)), len(price_panel(stock)))
    if args.audit_sources:
        audit_sources()
