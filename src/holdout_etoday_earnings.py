"""Validate the first accessible quarterly operating-profit editions from the 2025 EToday cohort."""
from datetime import date

from src.earnings import expected_quarter
from src.fetch_market import ROOT, write_json
from src.holdout_etoday import CACHE, read


# The profit column is in 100m KRW. YoY follows the precision of the chosen article.
# Each first DART filing was selected from its company's 2025 I002 disclosure list.
DECISIONS = (
    ("005930", "20250108800024", "2435708", 65000, None, {}),
    ("005930", "20250408800003", "2459882", 66000, -0.15, {"2459879": "sales_only"}),
    ("005930", "20250708800003", "2485642", 46000, -55.9, {}),
    ("005930", "20251014800003", "2514331", 121000, 31, {"2514332": "sales_only"}),
    ("000660", "20250123800014", "2440382", 80828, 2235.8,
     {"2440135": "scheduled_release", "2440145": "annual_only", "2440222": "annual_profit_only",
      "2440191": "no_quarterly_profit", "2440206": "no_quarterly_profit", "2440250": "no_quarterly_profit",
      "2440235": "no_quarterly_profit", "2440221": "no_quarterly_profit", "2440216": "no_quarterly_profit",
      "2440563": "annual_profit_only"}),
    ("000660", "20250424800003", "2464841", 74405, 157.8, {"2464836": "scheduled_release"}),
    ("000660", "20250724800001", "2490643", 92129, 68, {"2490633": "scheduled_release"}),
    ("000660", "20251029800001", "2519389", 113834, 62, {"2519388": "scheduled_release"}),
    ("035420", "20250207800003", "2443116", 5420, 33.7, {"2443092": "scheduled_release"}),
    ("035420", "20250509800009", "2468869", 5053, 15, {}),
    ("035420", "20250808800015", "2495308", 5216, 10.3, {}),
    ("035420", "20251105800024", "2522179", 5706, 8.6, {}),
)


def validate():
    cohort = read(CACHE / "cohort.json.gz")
    records = []
    for symbol, filing, aid, profit, yoy, excluded in DECISIONS:
        release = date.fromisoformat(filing[:8])
        chosen = read(CACHE / "bodies" / (aid + ".json.gz"))
        if chosen["archive_date"] != release.isoformat() or not chosen["body"] or symbol not in chosen["symbols"]:
            raise ValueError(f"Invalid issue or company for {aid}")
        cutoff = date.fromisoformat(chosen["available_at"][:10])
        candidates = [item for item in cohort.values() if release.isoformat() <= item["archive_date"] <= cutoff.isoformat()
                      and symbol in item["symbols"]]
        earlier = {}
        for item in candidates:
            article = read(CACHE / "bodies" / (item["id"] + ".json.gz"))
            if (article["available_at"], int(article["id"])) < (chosen["available_at"], int(aid)):
                earlier[article["id"]] = {"available_at": article["available_at"], "body_sha256": article["body_sha256"],
                                          "reason": excluded.get(article["id"])}
        if set(earlier) != set(excluded):
            raise ValueError(f"Earlier articles changed for {symbol} {release}: {set(earlier)^set(excluded)}")
        records.append({"symbol": symbol, "fiscal_quarter": expected_quarter(release),
                        "official_release_date": release.isoformat(),
                        "official_filing_url": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={filing}",
                        "article_id": aid, "article_url": chosen["url"],
                        **{k: chosen[k] for k in ("published_at", "modified_at", "available_at")},
                        "article_body_sha256": chosen["body_sha256"], "operating_profit_100m_krw": profit,
                        "operating_profit_yoy_pct": yoy,
                        "yoy_status": "not_reported" if yoy is None else "article_rate",
                        "earlier_reviews": earlier})
    expected = {(s, q) for s in ("005930", "000660", "035420") for q in ("2024Q4", "2025Q1", "2025Q2", "2025Q3")}
    if {(r["symbol"], r["fiscal_quarter"]) for r in records} != expected or len(records) != len(expected):
        raise ValueError("Incomplete holdout earnings ledger")
    return records


if __name__ == "__main__":
    records = validate()
    path = ROOT / "research/holdout_etoday_earnings.json"
    if path.exists() and read(path) != records:
        raise ValueError("Quarterly release edition changed. Check the original profit and YoY before writing a new snapshot.")
    write_json(path, records)
    print(f"{len(records)} verified quarterly releases with {sum(len(r['earlier_reviews']) for r in records)} earlier exclusions")
