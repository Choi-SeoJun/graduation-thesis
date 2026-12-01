"""Verify 2025 member exports, create a private article review queue and look up prior events."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

from src.bigkinds_exports import LOCAL, ROOT, ingest, rows


MANIFEST = ROOT / "research/holdout_bigkinds_exports.psv"
HOLDOUT = LOCAL / "holdout"
ALIASES = {"005930": ("삼성전자",), "000660": ("하이닉스",), "035420": ("네이버", "naver")}
CONTRACT = re.compile("계약|수주|발주|납품|공급|낙찰|해지|해약|위탁생산|중계권|PPA", re.I)


def psv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="|"))


def symbols(text):
    folded = "".join(text.lower().split())
    return ",".join(symbol for symbol, aliases in ALIASES.items()
                    if any(alias in folded for alias in aliases))


def periods(manifest, start=date(2025,1,1), end=date(2025,12,31)):
    records = psv(manifest)
    next_day = start
    for record in records:
        lo, hi = (datetime.strptime(record[key], "%Y%m%d").date() for key in ("start", "end"))
        if lo != next_day or hi < lo or hi > end:
            raise ValueError(f"Overlapping, missing, or out-of-year period: {lo}, {hi}")
        next_day = hi + timedelta(days=1)
    if next_day != end + timedelta(days=1):
        raise ValueError(f"The manifest must list every date in {start}–{end}, including unavailable periods")
    return records


def queue(db, path):
    count = 0
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        report = csv.writer(stream, delimiter="|")
        report.writerow(("id", "day", "outlet", "title", "url", "title_symbols", "metadata_symbols",
                         "contract_word_in_title", "contract_word_in_metadata", "exclusion_field"))
        for aid, day, outlet, title, orgs, words, excerpt, url, excluded in db.execute(
                "select * from articles where trim(outlet) <> '이투데이' order by day, id"):
            metadata = " ".join((title, orgs, words, excerpt))
            report.writerow((aid, day, outlet, title, url, symbols(title), symbols(metadata),
                             int(bool(CONTRACT.search(title))), int(bool(CONTRACT.search(metadata))), excluded))
            count += 1
    return count


def index(manifest, folder, out, require_full, start=date(2025,1,1), end=date(2025,12,31)):
    records = periods(manifest,start,end)
    db_name = f"members-{start.year}.sqlite"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as directory:
        stage = Path(directory)
        verified, missing = [], []
        with closing(sqlite3.connect(stage / db_name)) as db:
            db.execute("create table articles (id text primary key, day text, outlet text, title text,"
                       "organizations text, keywords text, excerpt text, url text, exclusion text)")
            db.execute("create table exports (lo text, hi text, sha256 text, count integer, primary key(lo,hi))")
            for rec in records:
                lo, hi = rec["start"], rec["end"]
                path = folder / f"NewsResult_{lo}-{hi}.xlsx"
                if not path.is_file():
                    missing.append({"start": lo, "end": hi, "file_present": path.is_file(),
                                    "screen_count_present": bool(rec["screen_count"])})
                    continue
                screen = int(rec["screen_count"]) if rec["screen_count"] else None
                xlsx_rows = int(rec["xlsx_rows"]) if rec.get("xlsx_rows") else None
                count = screen if screen is not None else xlsx_rows
                if count is None:
                    count = sum(1 for _ in rows(path))
                if not 0 <= count <= 20000 or (count == 20000 and screen is None):
                    raise ValueError(f"{lo}–{hi}: split the interval and record each result count")
                if xlsx_rows is not None and xlsx_rows != count:
                    raise ValueError(f"{lo}–{hi}: expected XLSX row count differs from the screen")
                with path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                ingest(db, path, lo, hi, count, rec.get("sha256") or digest)
                verified.append(dict(start=lo, end=hi, screen_count=screen, xlsx_rows=count, sha256=digest))
            if require_full and missing:
                raise ValueError(f"Incomplete source inventory: {missing}")
            n = queue(db, stage / "member_review_queue.psv")
        summary = dict(verified=verified, missing=missing, full_export_inventory=not missing,
                       unique_verified_rows=sum(r["xlsx_rows"] for r in verified),
                       non_etoday_review_rows=n, event_review="pending")
        (stage / "inventory.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for name in (db_name, "member_review_queue.psv", "inventory.json"):
            (stage / name).replace(out / name)
    return summary


def prior_events(terms, symbol, database):
    ledger = psv(ROOT / "research/contract_source_events.psv")
    prior_et = json.loads((ROOT / "research/contract_events.json").read_text(encoding="utf-8"))
    et_notes = {(r["symbol"], r["id"]): r.get("note", "") for r in prior_et}
    folded_terms = ["".join(word.lower().split()) for word in terms]
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for row in ledger:
            if row["symbol"] != symbol:
                continue
            hit = db.execute("select title,organizations,keywords,excerpt from articles where id=?",
                             (row["bigkinds_article_id"],)).fetchone()
            note = et_notes.get((symbol, row["etoday_article_id"]), "")
            folded = "".join((" ".join(hit or ()) + " " + note).lower().split())
            if all(term in folded for term in folded_terms):
                yield {key: row[key] for key in ("event_id", "report_id", "event_type", "etoday_url",
                                                  "bigkinds_url", "etoday_available_at", "bigkinds_available_at")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_cmd = commands.add_parser("index", help="Validate member XLSX exports and list all non-EToday rows")
    ingest_cmd.add_argument("--manifest", type=Path)
    ingest_cmd.add_argument("--folder", type=Path)
    ingest_cmd.add_argument("--out", type=Path)
    ingest_cmd.add_argument("--forward-2026", action="store_true",
                            help="Index the Jan–Sep 2026 forward study under data/local/forward-2026/bigkinds")
    ingest_cmd.add_argument("--require-full", action="store_true")
    lookup = commands.add_parser("prior", help="Look for prior events using all supplied terms in local metadata")
    lookup.add_argument("symbol", choices=ALIASES)
    lookup.add_argument("terms", nargs="+")
    lookup.add_argument("--db", type=Path, default=LOCAL / "members.sqlite")
    args = parser.parse_args()
    if args.command == "index":
        if args.forward_2026:
            manifest = ROOT / "research/forward_2026_bigkinds_exports.psv"
            folder = ROOT / "data/local/forward-2026/bigkinds"
            first, last = date(2026,1,1), date(2026,9,30)
        else:
            manifest, folder = MANIFEST, HOLDOUT
            first, last = date(2025,1,1), date(2025,12,31)
        print(json.dumps(index(args.manifest or manifest, args.folder or folder / "exports",
                               args.out or folder, args.require_full, first, last),
                         ensure_ascii=False, indent=2))
    else:
        print(json.dumps(list(prior_events(args.terms, args.symbol, args.db)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
