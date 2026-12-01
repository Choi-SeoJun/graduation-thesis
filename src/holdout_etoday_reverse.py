"""Build contemporaneous EToday review queues for transactions found in other media."""
import re
from datetime import date, timedelta
from html import unescape
from urllib.parse import urlencode

from src.fetch_market import ROOT, write_csv
from src.holdout_etoday import CACHE, DAYS, all_titles, article_body, read, save
from src.news_archive import HOST, batch, cached, get


# event, first date, last date, headline topic aliases, term that must occur in body
CASES = (
    ("NAV25-DABEEO", "2025-02-12", "2025-02-21", "다비오|실내지도|네이버.?지도", "다비오|Dabeeo"),
    ("NAV25-SOLAR-7MW", "2025-02-19", "2025-02-28", "신성이엔지|태양광|PPA|전력.?구매", "신성이엔지|7\\s*MW|태양광"),
    ("NAV25-KSOC", "2025-03-22", "2025-04-02", "대한체육회|팀.?코리아|공식.?파트너", "대한체육회|팀.?코리아"),
    ("NAV25-LCKCUP", "2025-01-01", "2025-01-26", "라이엇|LCK|롤챔|치지직|리그.?오브.?레전드", "LCK|롤챔"),
    ("SK25-TES-JAN", "2025-01-17", "2025-01-26", "테스(?!트|나|크|팅|라)", "테스"),
    ("SK25-TES-FEB", "2025-02-19", "2025-02-28", "테스(?!트|나|크|팅|라)", "테스"),
    ("SK25-VM-0306", "2025-03-01", "2025-03-11", "브이엠", "브이엠"),
    ("SK25-DIT-MAR", "2025-03-09", "2025-03-19", "디아이티", "디아이티"),
    ("SK25-NEXENSOR", "2025-01-30", "2025-02-09", "넥센서|엔엑스|nX-H1", "넥센서|nX-H1"),
    ("SK25-VM-0403", "2025-03-29", "2025-04-09", "브이엠", "브이엠"),
    ("SK25-SAP", "2025-04-17", "2025-04-27", "SAP|ERP|에스에이피|전사적.?자원", "SAP|ERP|에스에이피"),
    ("SK25-NEXTIN-0429", "2025-04-24", "2025-05-06", "넥스틴|크로키", "넥스틴|크로키"),
    ("SK25-NEXTIN-0522", "2025-05-17", "2025-05-28", "넥스틴|크로키", "넥스틴|크로키"),
    ("SK25-KWATER-PPA", "2025-05-25", "2025-06-07", "남강댐|수력발전|전력.?구매|수자원공사|PPA", "남강댐|수력발전|전력.?구매|PPA"),
    ("SK25-DONGBU-JUL", "2025-07-01", "2025-07-13", "동부건설|청주.?4.?캠퍼스", "동부건설"),
    ("SK25-INFINITESIMA", "2025-07-04", "2025-07-14", "인피니티시마|인피니테시마|Metron|메트론", "인피니티시마|인피니테시마|Metron|메트론"),
    ("SK25-VM-0721", "2025-07-16", "2025-07-27", "브이엠", "브이엠"),
    ("SK25-ISTE-AUG", "2025-08-02", "2025-08-13", "아이에스티이|ISTE", "아이에스티이|ISTE"),
    ("SK25-WITHTECH-AUG", "2025-08-03", "2025-08-14", "위드텍|환경.?모니터링", "위드텍"),
    ("SK25-PEMTRON", "2025-08-31", "2025-09-11", "펨트론", "펨트론"),
    ("SK25-TES-SEP", "2025-09-20", "2025-10-01", "테스(?!트|나|크|팅|라)", "테스"),
    ("SK25-DONGBU-DEC-DISCLOSURE", "2025-12-20", "2025-12-31", "동부건설|상생.?시설", "동부건설"),
    ("SK25-TES-0818", "2025-08-12", "2025-08-24", "테스(?!트|나|크|팅|라)", "테스"),
    ("NAV25-JTBC", "2025-09-04", "2025-09-16", "중앙그룹|JTBC|중계권|올림픽|월드컵", "올림픽|월드컵|중계권"),
    ("NAV25-MLB", "2025-05-25", "2025-06-06", "SPOTV|스포티비|중계권|메이저리그|MLB", "메이저리그|MLB|스포티비|SPOTV"),
    ("NAV25-MBC", "2025-02-01", "2025-02-28", "MBC|문화방송", "문화방송|MBC"),
    ("NAV25-HARBIN", "2025-01-29", "2025-02-18", "하얼빈|동계.?아시안게임|치지직", "치지직|네이버|NAVER"),
    ("NAV25-TEAM-STREAM", "2025-12-23", "2025-12-31", "농심.?레드포스|브리온|LCK|e스포츠|치지직", "레드포스|브리온"),
    ("SK25-QNITY", "2025-10-12", "2025-10-23", "큐니티|듀폰|CMP", "큐니티|듀폰|CMP"),
    ("SK25-WITHTECH-1107", "2025-11-02", "2025-11-13", "위드텍|가스모니터링", "위드텍"),
    ("SK25-WITHTECH-1110", "2025-11-04", "2025-11-16", "위드텍|가스모니터링", "위드텍"),
    ("SK25-ISTE-NOV", "2025-11-07", "2025-11-18", "아이에스티이|ISTE|PECVD", "아이에스티이|ISTE|PECVD"),
    ("SK25-HANMI-NOV", "2025-11-12", "2025-11-23", "한미반도체|TC.?본더", "한미반도체"),
    ("SK25-DAEYANG", "2025-11-21", "2025-12-02", "대양이엔아이|대양이앤아이", "대양이엔아이|대양이앤아이"),
    ("SK25-DIT-DEC", "2025-11-29", "2025-12-10", "디아이티", "디아이티"),
    ("SK25-SENKO", "2025-12-17", "2025-12-28", "센코|가스.?감지기", "센코"),
    ("SK25-DONGBU-DEC", "2025-12-24", "2025-12-31", "동부건설|상생.?시설", "동부건설"),
    ("SK25-TEMC", "2025-12-24", "2025-12-31", "티이엠씨|씨엔에스|TEMC", "티이엠씨|TEMC"),
)

# Actual reporting dates for the separate full-text search, also covering body-only articles.
NATIVE = {
    "NAV25-DABEEO": ("0217","다비오"), "NAV25-SOLAR-7MW": ("0224","신성이엔지"),
    "NAV25-KSOC": ("0327","대한체육회"), "NAV25-LCKCUP": ("0114","LCK"),
    "NAV25-JTBC": ("0909","중계권"), "NAV25-MLB": ("0530","치지직"),
    "NAV25-MBC": ("0217","치지직"), "NAV25-TEAM-STREAM": ("1230","치지직"),
    "NAV25-HARBIN": ("0206","치지직"),
    "SK25-TES-JAN": ("0122","테스"), "SK25-TES-FEB": ("0224","테스"),
    "SK25-VM-0306": ("0306","브이엠"), "SK25-DIT-MAR": ("0314","디아이티"),
    "SK25-NEXENSOR": ("0204","넥센서"), "SK25-VM-0403": ("0403","브이엠"),
    "SK25-SAP": ("0422","SAP"), "SK25-NEXTIN-0429": ("0429","넥스틴"),
    "SK25-NEXTIN-0522": ("0522","넥스틴"), "SK25-KWATER-PPA": ("0530","남강댐"),
    "SK25-DONGBU-JUL": ("0708","동부건설"), "SK25-INFINITESIMA": ("0709","인피니티시마"),
    "SK25-VM-0721": ("0721","브이엠"), "SK25-ISTE-AUG": ("0807","아이에스티이"),
    "SK25-TES-0818": ("0818","테스"), "SK25-QNITY": ("1017","큐니티"),
    "SK25-WITHTECH-AUG": ("0808","위드텍"), "SK25-PEMTRON": ("0905","펨트론"),
    "SK25-TES-SEP": ("0925","테스"), "SK25-DONGBU-DEC-DISCLOSURE": ("1224","동부건설"),
    "SK25-WITHTECH-1107": ("1107","위드텍"), "SK25-WITHTECH-1110": ("1110","위드텍"),
    "SK25-ISTE-NOV": ("1112","아이에스티이"), "SK25-HANMI-NOV": ("1117","한미반도체"),
    "SK25-DAEYANG": ("1126","대양이엔아이"), "SK25-DIT-DEC": ("1204","디아이티"),
    "SK25-SENKO": ("1222","센코"), "SK25-DONGBU-DEC": ("1229","동부건설"),
    "SK25-TEMC": ("1229","티이엠씨씨엔에스")
}


def native(case):
    stamp, term = NATIVE[case]
    day = date(2025, int(stamp[:2]), int(stamp[2:]))
    start, end = str(day - timedelta(days=1)), str(day + timedelta(days=1))
    def load():
        results = {}
        first_url = None
        for page in range(1, 101):
            url = HOST + "/search/?" + urlencode(dict(keyword=term, fldTermStart=start, fldTermEnd=end,
                                                       fldTermType=5, fldSort=1, page=page))
            first_url = first_url or url
            text = get(url).decode("utf8")
            if not re.search("검색결과 총", text) and re.search("검색 결과가 없습니다|검색결과가 없습니다", text):
                return {"url": first_url, "results": {}}
            if f'name="fldTermStart" value="{start}"' not in text or f'name="fldTermEnd" value="{end}"' not in text:
                raise ValueError(f"Dates not verified in native EToday search {url}")
            total = int(re.search(r"검색결과 총\s*<strong>([\d,]+)</strong>건", text)[1].replace(",", ""))
            pairs = re.findall(r'class="cluster_text_headline21 t_reduce"><a href="https?://www.etoday.co.kr/news/view/(\d+)"[^>]*>(.*?)</a></div>', text, re.S)
            for aid,title in pairs:
                results[aid] = unescape(re.sub("<[^>]+>", "", title))
            if len(results) == total:
                return dict(url=first_url, results=results)
            if not pairs:
                break
        raise ValueError(f"Partial search result {url}")
    return cached(CACHE / "native_search" / (case + ".json.gz"), load)

def build():
    cohort = read(CACHE / "cohort.json.gz")
    queue = {}
    candidates = {}
    native_queries, native_errors = batch(NATIVE, native)
    if native_errors:
        raise ValueError(str(native_errors))
    for case, start, end, aliases, content in CASES:
        symbol = "035420" if case.startswith("NAV") else "000660"
        company = "네이버|NAVER|치지직" if case.startswith("NAV") else "하이닉스|SK.?hynix"
        regex = re.compile(f"{company}|오늘의\\s*주요\\s*공시|{aliases}", re.I)
        population = {}
        for day in DAYS:
            if start <= str(day) <= end:
                population.update({i: dict(id=i, title=t, symbols=[symbol], archive_date=str(day)) for i,t in all_titles(day).items() if regex.search(t)})
        population.update({i:a for i,a in cohort.items() if start<=a["archive_date"]<=end and symbol in a["symbols"]})
        for aid,title in native_queries[case]["results"].items():
            population.setdefault(aid, dict(id=aid,title=title,symbols=[symbol],archive_date=""))
        for i, obj in population.items():
            queue.setdefault(i, obj)
        candidates[case] = population
    docs, errors = batch(queue, lambda aid: article_body(queue[aid]))
    if errors:
        raise ValueError(str(errors))
    audits = []
    for case, start, end, aliases, content in CASES:
        candidates_examined = sorted(candidates[case])
        matches = []
        for i in candidates_examined:
            b = docs[i]
            sentences = [s for s in re.split(r"[\n△▲]|(?<=다)\.\s+", b["body"]) if re.search(content,s,re.I)]
            if sentences:
                matches.append(dict(id=i,title=b["title"],available_at=b["available_at"],sentences=sentences))
        audits.append(dict(event_id=case, first_date=start, last_date=end, aliases=aliases, article_ids=candidates_examined,
                           native_url=native_queries[case]["url"], native_ids=sorted(native_queries[case]["results"]),
                           body_hits=matches, unavailable=[i for i in candidates_examined if not docs[i]["body"]]))
    save(CACHE / "reverse_all.json", audits)
    reasons = {
        "NAV25-DABEEO": "실내지도 공급 계약 또는 다비오 언급 미확인",
        "NAV25-SOLAR-7MW": "태양광 시장과 타사의 동향 기사. 발전사업자와 NAVER 계약 미확인",
        "NAV25-KSOC": "2458319는 KT스카이라이프 등과의 생활체육 협약",
        "NAV25-LCKCUP": "2435630·2436635는 대진·대회에 관한 기사. 치지직의 중계권 미언급",
        "SK25-TES-JAN": "테스트 등 부분문자열만 일치",
        "SK25-TES-FEB": "2447657에 테스와 92억 원 계약이 있으나 구매자 실명 없음",
        "SK25-VM-0306": "브이엠 또는 해당 계약 언급 미확인",
        "SK25-DIT-MAR": "디아이티 또는 해당 계약 언급 미확인",
        "SK25-NEXENSOR": "넥센서 또는 nX-H1 언급 미확인",
        "SK25-VM-0403": "2457657은 3월 31일 54억 원 주문이며 4월 주문과 별개",
        "SK25-SAP": "ERP 관련 후보는 타사 거래 또는 사업 소개",
        "SK25-NEXTIN-0429": "넥스틴 또는 크로키 해당 발주 미확인",
        "SK25-NEXTIN-0522": "넥스틴 또는 크로키 해당 발주 미확인",
        "SK25-KWATER-PPA": "2473452는 SK이터닉스 태양광 사업 전망",
        "SK25-DONGBU-JUL": "동부건설의 해당 청주 시설 공사 기사 미확인",
        "SK25-INFINITESIMA": "3D 계측 장비의 해당 공급자 미확인",
        "SK25-VM-0721": "2489433은 제이브이엠에 관한 분석",
        "SK25-ISTE-AUG": "8월 아이에스티이 해당 발주 미확인",
        "SK25-TES-0818": "2498681은 8월 20일 135억 원 주문으로 별개",
        "NAV25-JTBC": "체육 대회 기사와 올림픽대학원. 네이버·JTBC 권리 계약을 명시한 판본 미확인",
        "NAV25-MLB": "2475081 네이버와 SPOTV, MLB 유료 중계 제공 확인",
        "NAV25-MBC": "두 당사자가 해당 송출에 합의했다는 이투데이 원문 미확인",
        "NAV25-HARBIN": "네이버·치지직이 이 대회의 송출 권리를 확보했다는 이투데이 판본 미확인",
        "NAV25-TEAM-STREAM": "12월 30일 레드포스·브리온 각각의 스트리밍 권리 확보 보도 미확인",
        "SK25-QNITY": "해당 큐니티 패드 공급 확인 불가",
        "SK25-WITHTECH-1107": "11월 7일 위드텍 계약 미확인",
        "SK25-WITHTECH-1110": "11월 10일 위드텍 계약 미확인",
        "SK25-ISTE-NOV": "2523934는 제이아이테크의 인도 공장과 캐니스터",
        "SK25-HANMI-NOV": "2526559에 16억 원 HBM 장비 수주가 있으나 구매자 실명 없음",
        "SK25-DAEYANG": "대양이엔아이 대기설비 해당 계약 미확인",
        "SK25-DIT-DEC": "12월 디아이티 212억 원 계약 미확인",
        "SK25-SENKO": "센코의 가스감지기 발주 미확인",
        "SK25-DONGBU-DEC": "2540319 SK하이닉스 발주, 용인 상생시설 및 동부건설 수주 확인",
        "SK25-TEMC": "티이엠씨씨엔에스의 12월 해당 발주 미확인",
        "SK25-WITHTECH-AUG": "8월 8일 위드텍 주문 미확인", "SK25-PEMTRON": "펨트론 IR 일정뿐이며 장비 공급 확인 불가",
        "SK25-TES-SEP": "2510389에는 테스 127억 원의 구매자 미표기",
        "SK25-DONGBU-DEC-DISCLOSURE": "12월 24일 공시일도 재검색. 12월 29일 동부건설 발표 기사가 최초",
    }
    confirmed = {"NAV25-MLB": "2475081", "SK25-DONGBU-DEC": "2540319", "SK25-DONGBU-DEC-DISCLOSURE": "2540319"}
    public = []
    for a in audits:
        found = confirmed.get(a["event_id"], "")
        if found and found not in a["article_ids"]:
            raise ValueError(f"Missing accepted EToday witness {found}")
        public.append(dict(event_id=a["event_id"], start=a["first_date"], end=a["last_date"], title_aliases=a["aliases"],
                           etoday_text_search=a["native_url"], native_ids=",".join(a["native_ids"]),
                           inspected_edition_ids=",".join(a["article_ids"]), hit_ids=",".join(r["id"] for r in a["body_hits"]),
                           unavailable_ids=",".join(a["unavailable"]), confirmed_edition=found, reason=reasons[a["event_id"]]))
    write_csv(ROOT / "research/holdout_etoday_reverse_audit.psv", list(public[0]), public, delimiter="|")
    print([(r["event_id"], len(r["article_ids"]),len(r["body_hits"])) for r in audits])


if __name__ == "__main__":
    build()
