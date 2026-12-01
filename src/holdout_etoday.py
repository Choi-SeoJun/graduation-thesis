"""Collect the 2025 EToday edition inventory without loading prices or labels."""
import argparse
import collections
import csv
import hashlib
import html
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial

from src.contract_review import inspect_doc, parse_body
from src.fetch_market import ROOT, SYMBOLS, write_csv, write_json
from src.news_archive import HOST, LINKS, batch, cached, get, get_article, get_day, get_month, read, save, title_match

FIRST, LAST = date(2025, 1, 1), date(2025, 12, 31)
CACHE = ROOT / "data/local/holdout/etoday"
DAYS = [FIRST + timedelta(days=i) for i in range((LAST - FIRST).days + 1)]
MONTHS = sorted({d.isoformat()[:7] for d in DAYS})
RESEARCH = ROOT / "research"
CORE_REVIEWS = ("hynix", "samsung_early", "samsung_mid", "samsung_late", "naver")
OTHER_REVIEWS = ("reverse_market", "roundup", "reverse_joint", "reverse_samsung_q1", "reverse_samsung_q2",
                 "reverse_samsung_q3", "reverse_samsung_q4")


def article_body(item):
    url = f"{HOST}/news/view/{item['id']}"
    return cached(CACHE / "bodies" / (item["id"] + ".json.gz"),
                  lambda: parse_body({**item, "url": url}, get(url), start=FIRST.isoformat(), end=LAST.isoformat()))


def inventory():
    days, day_errors = batch(DAYS, partial(get_day, root=CACHE))
    months, month_errors = batch(MONTHS, partial(get_month, root=CACHE))
    day_ids = {aid for row in days.values() for aid in row["ids"]}
    month_ids = {aid for row in months.values() for aid in row["ids"]}
    extras, extra_errors = batch(sorted(month_ids - day_ids), partial(get_article, root=CACHE, first=FIRST, last=LAST))
    cohort = {}
    for day, row in sorted(days.items()):
        for a in row["matches"]:
            cohort[a["id"]] = dict(id=a["id"], archive_date=day, symbols=a["instruments"], title=a["title"])
    for aid, meta in extras.items():
        if meta.get("outside_window"):
            continue
        a = title_match(aid, meta["headline"])
        if a:
            cohort[aid] = dict(id=aid, archive_date=meta["published_at"][:10],
                               symbols=a["instruments"], title=a["title"])
    audit = dict(expected_days=len(DAYS), read_days=len(days), expected_months=len(MONTHS),
                 read_months=len(months), unique_daily_ids=len(day_ids), unique_monthly_ids=len(month_ids),
                 monthly_only_ids=len(month_ids-day_ids), monthly_only_reviewed=len(extras),
                 title_cohort=len(cohort), day_errors=day_errors, month_errors=month_errors, extra_errors=extra_errors)
    save(CACHE / "cohort.json.gz", cohort)
    save(CACHE / "inventory.json", audit)
    print(audit, flush=True)
    return cohort


def all_titles(day):
    """Publisher titles for reverse searches by counterparty. Contents stay local."""
    def load():
        url = f"{HOST}/sitemap/?year={day.year}&month={day.month}&day={day.day}"
        markup = get(url).decode("utf-8")
        pairs = LINKS.findall(markup)
        reference = get_day(day, root=CACHE)
        if {aid for aid, _ in pairs} != set(reference["ids"]) or len(pairs) != reference["listed_records"]:
            raise ValueError(f"Archive has changed on {day}")
        return {aid: html.unescape(re.sub("<[^>]+>", "", title)).strip() for aid, title in pairs}
    return cached(CACHE / "full_days" / f"{day}.json.gz", load)


def reverse_index():
    result, errors = batch(DAYS, all_titles)
    if errors or len(result) != len(DAYS):
        raise ValueError(str(errors))
    print("Reverse-search index", len(result), "days")


def disclosure_roundups():
    """Find target-company contract lines in the publisher's daily disclosure digest."""
    from src.news_archive import STOCKS
    jobs = {}
    for day in DAYS:
        for aid, title in all_titles(day).items():
            if re.search(r"오늘의\s*주요\s*공시", title):
                jobs[aid] = dict(id=aid, title=title, archive_date=day.isoformat(), symbols=[])
    docs, errors = batch(jobs, lambda aid: article_body(jobs[aid]))
    if errors or len(docs) != len(jobs):
        raise ValueError(str(errors))
    hits = []
    for aid, doc in sorted(docs.items()):
        for line in re.split(r"[\n△▲]", doc["body"]):
            if not inspect_doc(line)[0]:
                continue
            for symbol, name in STOCKS.items():
                if re.search(name, line, re.I):
                    hits.append(dict(id=aid, date=doc["archive_date"], symbol=symbol, line=line.strip()))
    save(CACHE / "roundup_hits.json", hits)
    save(CACHE / "roundup_meta.json", {"article_ids": sorted(docs), "unavailable": [i for i,b in docs.items() if not b["body"]]})
    print("Disclosure roundups", len(jobs), "target contract lines", len(hits))


def digest_record(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def boundary():
    from src.contract_review import BODIES, PROJECT
    from src.news_archive import ROOT as development_archive
    old_gaps = read(PROJECT / "research/contract_gaps.json")
    late = {r["id"] for r in old_gaps if (r.get("modified_at") or "")[:4] == "2025"}
    ids = set(late)
    for day in ("2024-12-30", "2024-12-31"):
        ids.update(x["id"] for x in read(development_archive / "days" / (day + ".json.gz"))["matches"])
    result = []
    for aid in sorted(ids):
        row = read(BODIES / (aid + ".json.gz"))
        if row["available_at"] <= "2024-12-30T15:30:00+09:00":
            continue
        if aid in late:
            row = cached(CACHE / "bodies" / (aid + ".json.gz"), lambda: parse_body(
                row, get(row["url"]), start="2020-01-01", end=LAST.isoformat()))
        reasons = {"2431727": "시장 동향. 1월 8일 수정판 본문에 계약 단서 없음",
                   "2433643": "주식 양수·지배권 변경", "2433649": "주식 양수·지배권 변경",
                   "2433704": "지분 인수 거래와 회사 연혁"}
        if aid not in reasons:
            raise ValueError(f"Review carry-in article {aid}")
        result.append(dict(article_id=aid, available_at=row["available_at"], reason=reasons[aid],
                           body_sha256=row["body_sha256"]))
    return result


def finish(refresh=False):
    cohort = read(CACHE / "cohort.json.gz")
    inventory_audit = read(CACHE / "inventory.json")
    if (inventory_audit["read_days"], inventory_audit["read_months"]) != (365, 12) or any(
            inventory_audit[k] for k in ("day_errors", "month_errors", "extra_errors")) or read(CACHE / "body_errors.json"):
        raise ValueError("Incomplete archive or article inventory")
    expected = {(c["id"], s) for c in read(CACHE / "candidates.json.gz") for s in c["symbols"]}
    reviews = {}
    for name in ("holdout_etoday_roundup_filings.psv", "holdout_etoday_reverse_audit.psv",
                 "holdout_etoday_reverse_samsung_audit.psv"):
        reviews[name] = hashlib.sha256((RESEARCH / name).read_bytes()).hexdigest()
    core = []
    events = collections.defaultdict(list)
    local_docs = {}
    for group in (*CORE_REVIEWS, *OTHER_REVIEWS):
        path = RESEARCH / f"holdout_etoday_{group}_review.psv"
        reviews[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="|"):
                key = aid, sym = row["article_id"], row["symbol"]
                if group in CORE_REVIEWS:
                    core.append(key)
                if sym not in SYMBOLS or row["kind"] not in ("signed", "terminated", "exclude"):
                    raise ValueError(f"Invalid adjudication for {key}")
                if row["kind"] == "exclude":
                    continue
                if not all(row[k] for k in ("event_id", "report_id", "counterparty", "object", "reason")) or row["role"] not in ("buyer", "seller"):
                    raise ValueError(f"Missing contract identity for {key}")
                if aid not in local_docs:
                    p = CACHE / "bodies" / (aid + ".json.gz")
                    if p.exists():
                        doc = read(p)
                    else:
                        # Reverse-checked articles may have only a counterparty in the title.
                        item = dict(id=aid, archive_date="", symbols=[sym], title="")
                        doc = article_body(item)
                    if not doc["body"] or doc["available_at"] != (doc["modified_at"] or doc["published_at"]):
                        raise ValueError(f"Unusable positive edition {aid}")
                    local_docs[aid] = doc
                events[sym, row["event_id"]].append(row)
    if set(core) != expected:
        raise ValueError(f"Contract cohort mismatch: {set(core) ^ expected}")
    rows = []
    for (sym, event), witnesses in sorted(events.items()):
        if len({(r["report_id"], r["kind"], r["role"]) for r in witnesses}) != 1:
            raise ValueError(f"Conflicting contract direction or report cluster {event}")
        chosen = min(witnesses, key=lambda r: (local_docs[r["article_id"]]["available_at"], int(r["article_id"])))
        doc = local_docs[chosen["article_id"]]
        editions = sorted({r["article_id"] for r in witnesses})
        rows.append(dict(symbol=sym, event_id=event, report_id=chosen["report_id"], event_type=chosen["kind"],
                         role=chosen["role"], etoday_article_id=doc["id"], etoday_url=doc["url"],
                         etoday_available_at=doc["available_at"], etoday_published_at=doc["published_at"],
                         etoday_modified_at=doc["modified_at"] or "", body_sha256=doc["body_sha256"],
                         counterparty=chosen["counterparty"], object=chosen["object"], edition_ids=",".join(editions)))
    all_docs = [read(CACHE / "bodies" / (aid + ".json.gz")) for aid in sorted(cohort)]
    gaps = [dict(article_id=d["id"], symbols=d["symbols"], published_at=d["published_at"], modified_at=d["modified_at"])
            for d in all_docs if not d["body"]]
    audit = dict(inventory=inventory_audit, candidate_articles=len({i for i,s in expected}), candidate_pairs=len(expected),
                 candidate_pairs_by_symbol=dict(collections.Counter(s for i,s in sorted(expected))),
                 roundup_articles=len(read(CACHE / "roundup_meta.json")["article_ids"]),
                 roundup_company_contract_lines=len(read(CACHE / "roundup_hits.json")),
                 roundup_unavailable=read(CACHE / "roundup_meta.json")["unavailable"],
                 checked_2024_carry_in=boundary(), unavailable_cohort_editions=gaps, review_sha256=reviews,
                 annual_company_edition_digest=digest_record([(d["id"], d["published_at"], d["modified_at"], d["body_sha256"]) for d in all_docs]),
                 positive_edition_digest=digest_record([(aid, d["published_at"], d["modified_at"], d["body_sha256"]) for aid,d in sorted(local_docs.items())]),
                 etoday_confirmed_events=dict(collections.Counter(r["symbol"] for r in rows)),
                 event_rows_digest=digest_record(rows))
    audit_path = RESEARCH / "holdout_etoday_coverage.json"
    if audit_path.exists() and read(audit_path) != audit and not refresh:
        raise ValueError("Source edition or adjudication changed. Review version differences before --refresh-inputs.")
    write_csv(RESEARCH / "holdout_etoday_contract_events.psv", list(rows[0]), rows, delimiter="|")
    write_json(audit_path, audit)
    print("Confirmed EToday events", audit["etoday_confirmed_events"], "cohort edition gaps", len(gaps))


def collect():
    cohort = inventory()
    errors = {}
    def fetch(item):
        try:
            article_body(item)
        except (OSError, ValueError) as exc:
            return item["id"], str(exc)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for result in pool.map(fetch, cohort.values()):
            if result:
                errors[result[0]] = result[1]
    save(CACHE / "body_errors.json", errors)
    candidates = []
    for aid, item in sorted(cohort.items()):
        if aid in errors:
            continue
        row = read(CACHE / "bodies" / (aid + ".json.gz"))
        broad, direct = inspect_doc(row["body"])
        if broad:
            candidates.append({**item, "available_at": row["available_at"], "broad": broad, "direct": direct})
    save(CACHE / "candidates.json.gz", candidates)
    print("Bodies", len(cohort)-len(errors), "errors", len(errors), "contract candidates", len(candidates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("inventory", "collect", "reverse-index", "roundups", "finish"), default="collect", nargs="?")
    parser.add_argument("--refresh-inputs", action="store_true", help="Save intentionally reviewed source/adjudication changes")
    args = parser.parse_args()
    {"inventory": inventory, "collect": collect, "reverse-index": reverse_index,
     "roundups": disclosure_roundups, "finish": lambda: finish(args.refresh_inputs)}[args.step]()
