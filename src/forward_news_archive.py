"""Build local, edition-dated EToday review inputs for the 2026 nine-month forward test."""
import argparse
from datetime import date, timedelta
from functools import partial
from html import unescape
import hashlib
import re

from src.contract_review import inspect_doc, parse_body
from src.fetch_market import ROOT
from src.news_archive import HOST, LINKS, STOCKS, batch, cached, get, get_article, get_month, read, save


CACHE = ROOT / "data/local/forward-2026/etoday"
START, END = date(2026, 1, 1), date(2026, 9, 30)
DAYS = [START + timedelta(days=i) for i in range((END - START).days + 1)]
ROUNDUP = re.compile(r"오늘의\s*주요\s*공시")
TAG = re.compile("<[^>]+>")


def titles(day):
    def load():
        url = f"{HOST}/sitemap/?year={day.year}&month={day.month}&day={day.day}"
        raw = get(url)
        markup = raw.decode()
        if f"<h1>{day.year}년 {day.month}월 {day.day}일</h1>" not in markup:
            raise ValueError(f"Archive day mismatch: {day}")
        pairs = LINKS.findall(markup)
        if not pairs or len(pairs) != markup.count('class="t_reduce"'):
            raise ValueError(f"Partial/empty archive: {day}")
        return {"sha256": hashlib.sha256(raw).hexdigest(),
                "titles": {k: unescape(TAG.sub("", v)).strip() for k, v in pairs}}
    return cached(CACHE / "titles" / f"{day}.json.gz", load)


def body(row):
    aid = row["id"]
    url = f"{HOST}/news/view/{aid}"
    return cached(CACHE / "bodies" / f"{aid}.json.gz", lambda: parse_body(
        {**row, "url": url}, get(url), start=START.isoformat(), end=END.isoformat()))


def inventory():
    months = sorted({d.isoformat()[:7] for d in DAYS})
    month_rows, month_errors = batch(months, partial(get_month, root=CACHE))
    by_day, day_errors = batch(DAYS, titles)
    if month_errors or day_errors:
        raise ValueError((month_errors, day_errors))
    all_ids = {aid: (d, title) for d,row in sorted(by_day.items()) for aid,title in row["titles"].items()}
    in_daily = set(all_ids)
    in_monthly = {aid for row in month_rows.values() for aid in row["ids"]}
    extras, errors = batch(sorted(in_monthly - in_daily), partial(get_article, root=CACHE, first=START, last=END))
    if errors:
        raise ValueError(errors)
    for aid, row in extras.items():
        if not row.get("outside_window"):
            all_ids[aid] = row["published_at"][:10], row["headline"]
    queue = {}
    for aid, (d, title) in sorted(all_ids.items()):
        stocks = [s for s,pat in STOCKS.items() if re.search(pat, title, re.I)]
        roundup = bool(ROUNDUP.search(title))
        legal_title = bool(inspect_doc(title)[0])
        if stocks or roundup or legal_title:
            queue[aid] = dict(id=aid, archive_date=d, title=title, symbols=stocks,
                              roundup=roundup, contract_title=legal_title)
    save(CACHE / "queue.json.gz",queue)
    info = dict(days=len(by_day), months=len(month_rows), daily_unique=len(in_daily),
                monthly_unique=len(in_monthly), monthly_only=len(extras), eligible_titles=len(queue),
                company_titles=sum(bool(r["symbols"]) for r in queue.values()),
                roundup_titles=sum(r["roundup"] for r in queue.values()),
                contract_titles=sum(r["contract_title"] for r in queue.values()))
    save(CACHE / "inventory.json",info)
    print(info,flush=True)
    return queue


def collect():
    queue = inventory()
    jobs = sorted(queue, key=lambda i: (not bool(queue[i]["symbols"]), not queue[i]["roundup"], i))
    _, errors = batch(jobs, lambda aid: bool(body(queue[aid])))
    save(CACHE / "errors.json",errors)
    if errors:
        raise ValueError(errors)
    print(f"Checked {len(jobs)} article editions.", flush=True)


def review_queue(symbol):
    """Select a comparable company-title screen and a supplementary source-body screen."""
    import collections
    pattern = re.compile(STOCKS[symbol], re.I)
    records = []
    for path in sorted((CACHE / "bodies").glob("*.json.gz")):
        doc = read(path)
        broad, direct = inspect_doc(doc["body"])
        if not broad:
            continue
        if symbol in doc["symbols"]:
            origin, evidence = "company", broad
        elif doc["roundup"]:
            evidence = [line.strip() for line in re.split(r"[\n△▲]", doc["body"])
                        if pattern.search(line) and inspect_doc(line)[0]]
            if not evidence:
                continue
            origin = "roundup"
        elif doc["contract_title"] and pattern.search(doc["body"]):
            origin = "counterparty"
            evidence = [line for line in broad if pattern.search(line)] or broad
        else:
            continue
        records.append(dict(id=doc["id"], date=doc["archive_date"], title=doc["title"],
                            origin=origin, evidence=evidence, direct=direct))
    print(symbol, collections.Counter(row["origin"] for row in records), flush=True)
    save(CACHE / f"review-{symbol}.json.gz", records)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("inventory", "collect", "review"), default="collect", nargs="?")
    parser.add_argument("--symbol", choices=tuple(STOCKS))
    args = parser.parse_args()
    if args.step == "review":
        for symbol in [args.symbol] if args.symbol else STOCKS:
            review_queue(symbol)
    else:
        (inventory if args.step == "inventory" else collect)()
