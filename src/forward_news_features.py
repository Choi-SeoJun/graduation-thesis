"""Validate the point-in-time source ledgers and align eligible 2026 news inputs."""
import collections
import csv
import hashlib
import re
from datetime import date
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.earnings import expected_quarter
from src.fetch_market import ROOT, SYMBOLS, write_csv, write_json
from src.forward_news_archive import CACHE, END, ROUNDUP, START, review_queue, titles
from src.contract_review import inspect_doc, parse_body
from src.holdout_etoday import CACHE as PRIOR, digest_record
from src.news_archive import HOST, STOCKS, cached, get, get_article, read
from src.news_events import signal_day
from src.news_schema import CONTRACT, EARNINGS, UNION_CONTRACT

RESEARCH = ROOT / "research"
FORWARD = ROOT / "data/local/forward-2026"

# Each selected edition explicitly identifies operating profit for the reporting quarter.
# The published precision and any dated source disagreement are part of the observation.
RELEASES = (
    ("005930","20260108800001","2543419",200000,208.17,{"2543426":"forecast","2543421":"sales_only"}),
    ("005930","20260407800002","2573251",570000,775.0,{"2573244":"forecast"}),
    ("005930","20260707800004","2600854",894000,None,{"2600837":"forecast","2600841":"scheduled_release"}),
    ("000660","20260128800709","2550481",191696,None,{
        "2550035":"forecast","2550050":"holding_company","2550059":"market_summary","2550186":"forecast",
        "2550427":"market_share","2550434":"dividend","2550438":"buyback","2550450":"annual_profit_only",
        "2550454":"annual_sales_only","2550463":"annual_profit_only","2550465":"buyback",
        "2550480":"no_company_quarter_profit","2550345":"business_mix","2550498":"capital_structure"}),
    ("000660","20260423800001","2578257",376000,None,{
        "2578088":"market_summary","2578136":"market_summary","2578249":"scheduled_release"}),
    ("000660","20260729800013","2608530",605426,557,{
        "2608505":"scheduled_release","2608515":"scheduled_release","2608517":"quarter_not_stated",
        "2608521":"half_year_only"}),
    ("035420","20260206800014","2553816",6106,None,{}),
    ("035420","20260430800020","2580703",5418,7.2,{}),
    ("035420","20260807800026","2612071",5203,-0.2,{"2611963":"scheduled_release"}),
)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def earnings():
    cohort = read(CACHE / "queue.json.gz")
    records = []
    for symbol, filing, article, profit, yoy, rejected in RELEASES:
        day = date.fromisoformat(filing[:8])
        listing = dart_listing(symbol)
        same_quarter = [i for i, title in listing if title.startswith("연결재무제표기준영업(잠정)실적")
                        and expected_quarter(date.fromisoformat(i[:8])) == expected_quarter(day)]
        if not same_quarter or min(same_quarter) != filing:
            raise ValueError(f"First published DART release changed: {symbol} {filing}")
        candidates = [read(CACHE / "bodies" / (i + ".json.gz")) for i, r in cohort.items()
                      if r["archive_date"] == str(day) and symbol in r["symbols"]]
        chosen = next(r for r in candidates if r["id"] == article)
        key = lambda d: (d["available_at"], d["id"])
        earlier = {r["id"]: r for r in candidates if key(r) < key(chosen)}
        if set(earlier) != set(rejected) or not chosen["body"]:
            raise ValueError(f"Earnings editions require new review: {symbol} {filing}")
        rec = dict(symbol=symbol, fiscal_quarter=expected_quarter(day),official_release_date=str(day),
                   official_filing_url="https://dart.fss.or.kr/dsaf001/main.do?rcpNo=" + filing,
                   article_id=article, article_url=chosen["url"], article_body_sha256=chosen["body_sha256"],
                   operating_profit_100m_krw=profit, operating_profit_yoy_pct=yoy,
                   yoy_status="article_rate" if yoy is not None else "not_reported",
                   earlier_reviews={i:dict(reason=rejected[i], available_at=r["available_at"], body_sha256=r["body_sha256"])
                                    for i,r in earlier.items()})
        rec.update({k:chosen[k] for k in ("published_at","modified_at","available_at")})
        if article == "2573251":
            rec["source_discrepancy"] = "이투데이 최초판은 전년 대비 775%, DART 잠정공시는 755.01%. 매매 입력은 최초 기사 수치."
        records.append(rec)
    write_json(RESEARCH / "forward_2026_etoday_earnings.json", records)
    return records


def dart_listing(symbol):
    codes = {"005930": ("00126380","삼성전자"),"000660": ("00164779","SK하이닉스"),"035420": ("00266961","NAVER")}
    corp, name = codes[symbol]
    args = dict(currentPage=1,maxResults=100,maxLinks=10,sort="date",series="asc",startDate="20260101",
                endDate="20261231",textCrpCik=corp,textCrpNm=name,pageGubun="corp",publicType="I002")
    url = "https://dart.fss.or.kr/dsab001/search.ax?" + urlencode(args)
    def load():
        request = Request(url,headers={"User-Agent":"Mozilla/5.0","Referer":"https://dart.fss.or.kr/"})
        original = CACHE / "filings" / f"{symbol}-2026.html"
        if not original.exists():
            with urlopen(request,timeout=30) as response:
                original.parent.mkdir(parents=True,exist_ok=True)
                original.write_bytes(response.read())
        html = original.read_text(encoding="utf-8")
        if "[1/1]" not in html:
            raise ValueError("DART filing index was incomplete")
        return [(i,title) for i,title in re.findall(r'id="r_(\d+)" title="([^"]+)', html)
                if "20260101" <= i[:8] <= "20260930"]
    return cached(CACHE / "filings" / f"{symbol}-through-sep.json.gz", load)


def boundary():
    """Check archived EToday editions whose first usable timestamp follows the last 2025 close."""
    jobs = {}
    for day in ("2025-12-30","2025-12-31"):
        previous = PRIOR / "full_days" / f"{day}.json.gz"
        day_titles = read(previous) if previous.exists() else titles(date.fromisoformat(day))["titles"]
        for aid, title in day_titles.items():
            if (any(re.search(p,title,re.I) for p in STOCKS.values()) or inspect_doc(title)[0]
                    or ROUNDUP.search(title) or aid == "2540740"):
                jobs[aid] = dict(id=aid, archive_date=day, title=title)
    for r in read(RESEARCH / "holdout_etoday_coverage.json")["unavailable_cohort_editions"]:
        aid = r["article_id"]
        p = PRIOR / "bodies" / f"{aid}.json.gz"
        if p.exists():
            d = read(p)
            jobs[aid] = dict(id=aid, archive_date=d["archive_date"], title=d["title"])
        else:
            jobs[aid] = dict(id=aid,archive_date=r["published_at"][:10],title="")
    records = []
    for aid, item in sorted(jobs.items()):
        url = HOST + "/news/view/" + aid
        d = cached(CACHE / "boundary" / f"{aid}.json.gz",lambda:parse_body(
            dict(**item,url=url),get(url),start="2025-01-01",end=str(END)))
        if "2025-12-30T15:30:00+09:00" < d["available_at"] and d["available_at"][:10] <= str(END):
            records.append(d)
    return records


def lookup(aid):
    for area in ("bodies","reverse","boundary"):
        path = CACHE / area / (aid + ".json.gz")
        if path.exists():
            doc = read(path)
            if hashlib.sha256(doc["body"].encode()).hexdigest() != doc["body_sha256"]:
                raise ValueError(f"Edition checksum mismatch: {aid}")
            return doc
    meta = get_article(aid, root=CACHE, first=START, last=END)
    if meta.get("outside_window"):
        raise ValueError(f"Supplementary edition outside window: {aid}")
    url = HOST + "/news/view/" + aid
    return cached(CACHE / "reverse" / (aid + ".json.gz"), lambda:parse_body(
        dict(id=aid,archive_date=meta["published_at"][:10],title=meta["headline"],url=url),
        get(url),start=str(START),end=str(END)))


def trade_dates():
    days = [date.fromisoformat(r["date"]) for r in load_rows(FORWARD / "market/KOSPI.csv")
            if str(START) <= r["date"] <= str(END)]
    if len(days) != 182 or days != sorted(set(days)) or not (days[0] == date(2026,1,2) and days[-1] == END):
        raise ValueError("Market calendar does not cover the evaluation period")
    return days


def build():
    days = trade_dates()
    prior_editions = boundary()
    er = earnings()
    by_earn = {(r["symbol"],signal_day(r["available_at"],days)):r for r in er}
    if len(by_earn) != 9:
        raise ValueError("Expected nine separate stock-quarter releases")
    info = read(CACHE / "inventory.json")
    queue = read(CACHE / "queue.json.gz")
    if (info["days"],info["months"]) != (273,9) or read(CACHE / "errors.json") or any(
            not (CACHE / "bodies" / (i + ".json.gz")).exists() for i in queue):
        raise ValueError("Incomplete EToday archive")
    sources = {}
    events = []
    evidence = {}
    for symbol in SYMBOLS:
        study = review_queue(symbol)
        candidates = {r["id"] for r in study}
        base = RESEARCH / f"forward_2026_etoday_{symbol}_review.psv"
        extra = RESEARCH / f"forward_2026_etoday_{symbol}_reverse.psv"
        records = load_rows(base, "|")
        if candidates - {r["article_id"] for r in records}:
            raise ValueError(f"Unadjudicated candidates for {symbol}")
        sources[base.name] = digest(base)
        if extra.exists():
            records += load_rows(extra,"|")
            sources[extra.name] = digest(extra)
        if symbol == "005930":
            records += [dict(article_id=aid,event_id="SAM25-BMW-IX3",report_id="SAM25-BMW-IX3",
                        event_type="signed",role="seller",counterparty="BMW",object="뉴 iX3 차량용 엑시노스 오토 V720 공급",
                        reason="직전 종가 이후 열람 가능해진 연말 공급 확인 판본")
                        for aid in ("2540740","2540771")]
        groups = collections.defaultdict(list)
        for r in records:
            if not r["reason"].strip() or r["event_type"] not in ("exclude","signed","terminated"):
                raise ValueError(f"Unexplained decision: {r}")
            if r["event_type"] != "exclude":
                d = lookup(r["article_id"])
                if (not d["body"] or r["role"] not in ("buyer","seller") or
                        not all(r[k] for k in ("event_id","report_id","counterparty","object"))):
                    raise ValueError(f"Missing economic role or edition: {r}")
                groups[r["event_id"]].append((d["available_at"],d["id"],r,d))
        for event, group in sorted(groups.items()):
            if len({(r["report_id"],r["event_type"],r["role"]) for _,_,r,_ in group}) != 1:
                raise ValueError(f"Conflicting reports about {event}")
            timestamp, aid, r, doc = min(group,key=lambda t:(t[0],t[1]))
            events.append(dict(symbol=symbol,event_id=event,report_id=r["report_id"],event_type=r["event_type"],
                               role=r["role"],counterparty=r["counterparty"],object=r["object"],
                               etoday_article_id=aid,etoday_url=doc["url"],etoday_available_at=timestamp,
                               etoday_published_at=doc["published_at"],etoday_modified_at=doc["modified_at"] or "",
                               body_sha256=doc["body_sha256"],edition_ids=",".join(sorted({t[1] for t in group}))))
        evidence[symbol] = dict(candidates=dict(collections.Counter(r["origin"] for r in study)),
                                decisions=len(records),confirmed_events=len(groups))
    ledger = RESEARCH / "forward_2026_etoday_contract_events.psv"
    write_csv(ledger,list(events[0]),events,delimiter="|")
    aligned = collections.defaultdict(list)
    for r in events:
        day = signal_day(r["etoday_available_at"],days)
        if day is not None:
            aligned[(r["symbol"],day)].append(r)
    daily = []
    for day in days:
        for symbol in sorted(SYMBOLS):
            group = aligned[(symbol,day)]
            rel = by_earn.get((symbol,day))
            value = rel["operating_profit_yoy_pct"] if rel else None
            row = dict(date=str(day), symbol=symbol)
            row.update(dict(zip(CONTRACT,(
                sum(r["event_type"] == "signed" for r in group),sum(r["event_type"] == "terminated" for r in group),
                len({r["report_id"] for r in group})))))
            row.update(dict.fromkeys(UNION_CONTRACT,""))
            row.update(dict(zip(EARNINGS,(int(rel is not None),int(value is not None),value if value is not None else 0.0))))
            daily.append(row)
    out = RESEARCH / "forward_2026_news_daily.csv"
    write_csv(out,list(daily[0]),daily)
    gaps, editions = [], []
    for aid in sorted(queue):
        d = lookup(aid)
        editions.append((aid, d["published_at"], d["modified_at"], d["body_sha256"]))
        if not d["body"]:
            gaps.append(aid)
    carry = [dict(article_id=d["id"], available_at=d["available_at"],body_sha256=d["body_sha256"],
                  decision=("signed_BMW_iX3" if d["id"] in ("2540740","2540771")
                            else "previous_2025_SK25-DONGBU-DEC" if d["id"]=="2541130" else "no_new_target_contract"))
             for d in prior_editions]
    cov = dict(start=str(START),end=str(END),sessions=len(days),source_inventory=info,
               ready_conditions={s:["contracts","contracts-earnings"] for s in SYMBOLS},
               etoday=evidence,body_unavailable=gaps,boundary_editions=carry,review_file_sha256=sources,
               cohort_editions_sha256=digest_record(editions),
               earning_ledger_sha256=digest(RESEARCH / "forward_2026_etoday_earnings.json"),
               etoday_events_sha256=digest(ledger),daily_sha256=digest(out),
               period_status=[dict(symbol=s,quarter=f"2026Q{q}",etoday_contracts="reviewed",
                  etoday_earnings="reviewed",bigkinds_contracts="missing_member_export") for s in SYMBOLS for q in (1,2,3)])
    write_json(RESEARCH / "forward_2026_news_coverage.json",cov)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("earnings","build"))
    (earnings if parser.parse_args().step == "earnings" else build)()
