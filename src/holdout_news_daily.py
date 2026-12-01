"""Align audited 2025 contract editions and quarterly releases before the server news test."""
import csv
import json
import sqlite3
from contextlib import closing
from datetime import date, datetime

from src.contract_sources import Contract, daily_from_contracts, event_records, witness
from src.fetch_market import KST, ROOT, SYMBOLS, write_csv, write_json
from src.holdout_bigkinds import HOLDOUT, MANIFEST
from src.holdout_market import checksum, test_year_bars
from src.news_events import signal_day
from src.news_schema import earnings_values


PUBLIC = ROOT / "research"
LAST_DEV = date(2024, 12, 30)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="|"))


def combine(etoday, other):
    contracts = {}
    for source, rows in (("etoday", etoday), ("bigkinds", other)):
        for row in rows:
            key = row["symbol"], row["event_id"]
            definition = (row["report_id"], row["event_type"], row["role"])
            case = contracts.setdefault(key, Contract(*key, *definition))
            if (not all((*key, *definition)) or key[0] not in SYMBOLS or definition[1] not in {"signed", "terminated"}
                    or definition != (case.report_id, case.event_type, case.role) or getattr(case, source)):
                raise ValueError(f"Duplicate or inconsistent contract evidence: {source} {key}")
            if source == "etoday":
                w = witness(row["etoday_article_id"], row["etoday_url"], row["etoday_published_at"],
                            row["etoday_modified_at"], years=(2024, 2025))
                if w.available_at != row["etoday_available_at"]:
                    raise ValueError(f"EToday edition clock mismatch: {key}")
            else:
                aid = row["bigkinds_article_id"]
                sent = datetime.strptime(aid.split(".")[1][:14], "%Y%m%d%H%M%S").replace(tzinfo=KST)
                if sent != datetime.fromisoformat(row["transmitted_at"]) or row["publisher"].strip() in {"", "이투데이"}:
                    raise ValueError(f"Invalid member transmission or outlet: {key}")
                w = witness(aid, row["bigkinds_url"], row["published_at"], row["modified_at"],
                            row["transmitted_at"], years=(2024, 2025))
            setattr(case, source, w)
    return list(contracts.values())


def build(calendar, contracts, earnings):
    days = [LAST_DEV, *calendar]
    daily = daily_from_contracts(days, contracts, years=(2025, 2025))
    observed = {}
    for r in earnings:
        day = signal_day(r["available_at"], days)
        if day not in calendar or (r["symbol"], day.isoformat()) in observed:
            raise ValueError(f"Quarterly release outside calendar or repeated: {r['article_id']}")
        value = r["operating_profit_yoy_pct"]
        observed[r["symbol"], day.isoformat()] = (1, int(value is not None), value if value is not None else 0)
    result = []
    for (symbol, day), counts in sorted(daily.items()):
        release, reported, change = observed.get((symbol, day), (0, 0, 0))
        fields = earnings_values(dict(earnings_release=release, earnings_yoy_available=reported, earnings_op_yoy_pct=change))
        result.append(dict(date=day, symbol=symbol, **counts, **fields))
    return result


def verify_member_ids(rows, current, development):
    """Check public witness metadata against licensed local exports, including the year boundary."""
    for database, selected in ((current, [r for r in rows if r["transmitted_at"].startswith("2025")]),
                               (development, [r for r in rows if not r["transmitted_at"].startswith("2025")])):
        if not selected:
            continue
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            for r in selected:
                rec = con.execute("select day,outlet from articles where id=?",
                                  (r["bigkinds_article_id"],)).fetchone()
                if rec != (r["transmitted_at"][:10].replace("-", ""), r["publisher"]):
                    raise ValueError(f"Unmatched member witness: {r['bigkinds_article_id']}")


def coverage_by_stock(calendar, contracts):
    sessions = [LAST_DEV, *calendar]
    summary = {}
    for symbol in SYMBOLS:
        cases = [c for c in contracts if c.symbol == symbol]
        pairs = [c for c in cases if c.etoday and c.bigkinds]
        earlier = 0
        for c in pairs:
            et = signal_day(c.etoday.available_at, sessions)
            bk = signal_day(c.bigkinds.available_at, sessions)
            if bk in calendar and (et is None or bk < et):
                earlier += 1
        summary[symbol] = dict(etoday=sum(bool(c.etoday) for c in cases),
                               other_media=sum(bool(c.bigkinds) for c in cases),
                               matched=len(pairs), other_only=sum(c.etoday is None for c in cases),
                               union=len(cases), earlier_decision_close_among_matches=earlier)
    return summary


def main():
    from src.holdout_bigkinds import periods

    inventory = json.loads((HOLDOUT / "inventory.json").read_text(encoding="utf8"))
    verified = {(x["start"], x["end"]): x["sha256"] for x in inventory["verified"]}
    if not inventory["full_export_inventory"] or any(
            verified.get((r["start"], r["end"])) != r["sha256"] or not r["sha256"] for r in periods(MANIFEST)):
        raise ValueError("Verify the member exports for the entire 2025 calendar first")
    et_path = PUBLIC / "holdout_etoday_contract_events.psv"
    earnings_path = PUBLIC / "holdout_etoday_earnings.json"
    other_paths = [PUBLIC / f"holdout_bigkinds_{symbol}_events.psv" for symbol in SYMBOLS]
    others = []
    for symbol, path in zip(SYMBOLS, other_paths):
        rows = records(path)
        if not rows or any(r["symbol"] != symbol for r in rows):
            raise ValueError(f"Missing or misassigned reviewed sources: {path}")
        others.extend(rows)
    verify_member_ids(others, HOLDOUT / "members-2025.sqlite", HOLDOUT.parent / "members.sqlite")
    contracts = combine(records(et_path), others)
    earnings = json.loads(earnings_path.read_text(encoding="utf8"))
    expected = {(s, q) for s in SYMBOLS for q in ("2024Q4", "2025Q1", "2025Q2", "2025Q3")}
    if len(earnings) != 12 or {(r["symbol"], r["fiscal_quarter"]) for r in earnings} != expected:
        raise ValueError("Missing or repeated 2025 earnings announcement")
    calendar = sorted(map(date.fromisoformat, test_year_bars("KOSPI")))
    rows = build(calendar, contracts, earnings)
    if len(rows) != 3 * 242:
        raise ValueError("Missing stock sessions")
    ledger = sorted(event_records(contracts), key=lambda r: (r["symbol"], r["event_id"]))
    write_csv(PUBLIC / "holdout_news_events.psv", list(ledger[0]), ledger, delimiter="|")
    daily = PUBLIC / "holdout_news_daily.csv"
    write_csv(daily, list(rows[0]), rows)
    write_json(PUBLIC / "holdout_news_coverage.json", {
        "ready_symbols": list(SYMBOLS), "daily_sha256": checksum(daily), "rows": len(rows),
        "stock_evidence_counts": coverage_by_stock(calendar, contracts),
        "evidence_sha256": {p.name: checksum(p) for p in [MANIFEST, et_path, earnings_path, *other_paths]}})


if __name__ == "__main__":
    main()
