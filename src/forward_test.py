"""One frozen 2026 nine-month paper account per observable stock/condition/estimator."""
import argparse
import json
from datetime import date
from decimal import Decimal
from math import isclose

from src.execution import run_account, sma20_target
from src.fetch_market import ROOT, SYMBOLS, write_csv, write_json
from src.forward_market import END, SNAPSHOT, price_panel, restore, sessions_for
from src.holdout_market import market_rows
from src.holdout_test import audited_news
from src.market_data import FEATURES
from src.news_schema import CONDITIONS, CONTRACT, EARNINGS, UNION_CONTRACT, earnings_values
from src.report import read
from src.server_setup import MANIFEST, digest, verify
from src.server_train import forecast_diagnostics, read_panel, record_result, supervised, threshold, values

OUT = ROOT / "data/local/forward-2026/accounts"
DAILY = ROOT / "research/forward_2026_news_daily.csv"
COVERAGE = ROOT / "research/forward_2026_news_coverage.json"
PUBLISHED = ROOT / "research/forward_2026_results.csv"
MODELS = ("logistic", "forest", "boosting")
NEWS_COLS = (*CONTRACT, *UNION_CONTRACT, *EARNINGS)
FUND = Decimal(10_000_000)


def prepare_fold(symbol, prices, sessions, *, include_news=False):
    dev = read_panel(symbol, 5, price_only=not include_news)
    development = {r["date"]: r for r in dev}
    old_prices = market_rows(symbol)
    if include_news:
        dates25 = [r["date"] for r in old_prices if r["date"].startswith("2025")]
        past_news = audited_news(symbol, dates25)
        past_news.update({d: {k:r[k] for k in NEWS_COLS} for d,r in development.items()})
    before = [r for r in prices if r["date"] < "2026"]
    if [r["date"] for r in before] != [r["date"] for r in old_prices]:
        raise ValueError("Training calendar differs from the earlier experiment")
    for new, old in zip(before, old_prices, strict=True):
        for reference in (old, development.get(new["date"], {})):
            for key in FEATURES:
                if reference and float(reference[key]) != float(new[key]):
                    raise ValueError(f"Changed historical feature {key} on {new['date']}")
            if reference.get("target_up_5") not in (None, "") and (
                    int(reference["target_up_5"]) != new["target_up_5"]
                    or reference["label_end_date_5"] != new["label_end_date_5"]):
                raise ValueError(f"Changed historical five-day target on {new['date']}")
        if include_news:
            new.update(past_news[new["date"]])
    train = [r for r in before if r["label_end_date_5"] < "2026" and r["target_up_5"] is not None]
    if len(before) != 1473 or len(train) != 1467 or train[-1]["label_end_date_5"] != before[-1]["date"]:
        raise ValueError("Unexpected historical sample or maturity cutoff")
    decisions = [before[-1], *(r for r in prices if r["date"] >= "2026")][:-1]
    calendar = [str(s.day) for s in sessions]
    if [r["next_open_date"] for r in decisions] != calendar:
        raise ValueError("Decision and next-open calendar disagree")
    for i, row in enumerate(decisions):
        end = i + 5
        target = row["target_up_5"]
        if end < len(calendar):
            if row["label_end_date_5"] != calendar[end] or target not in (0,1):
                raise ValueError("Misaligned five-day direction")
            row["target_up_5"] = str(target)
        elif row["label_end_date_5"] is None and target is None:
            row["target_up_5"] = ""
        else:
            raise ValueError("Target beyond evaluation cutoff")
    return train, decisions


def attach_news(symbol, sessions, decisions):
    if not COVERAGE.is_file():
        print(f"{symbol}: no audited 2026 news coverage manifest")
        return []
    manifest = json.loads(COVERAGE.read_text(encoding="utf-8"))
    tags = manifest["ready_conditions"][symbol]
    if set(tags) - (CONDITIONS.keys() - {"market"}) or len(tags) != len(set(tags)):
        raise ValueError("Unknown or duplicate news condition")
    if not tags:
        print(f"{symbol}: no eligible news conditions")
        return []
    if digest(DAILY) != manifest["daily_sha256"]:
        raise ValueError("Forward news hash differs from coverage record")
    table = [r for r in read(DAILY) if r["symbol"] == symbol]
    if [r["date"] for r in table] != [str(s.day) for s in sessions]:
        raise ValueError("News and market calendars differ")
    fields = {k for tag in tags for k in CONDITIONS[tag] if k is not None}
    for record in table:
        if fields.intersection(EARNINGS):
            earnings_values(record)
        if any(int(record[k]) < 0 for k in fields.difference(EARNINGS)):
            raise ValueError("Missing or negative contract event count")
    for row, record in zip(decisions[1:], table[:-1], strict=True):
        if row["date"] != record["date"]:
            raise ValueError("News shifted away from decision close")
        row.update({k:record[k] for k in fields})
    return tags


def period_rows(symbol, tag, model, ledger, decisions, train=None, scores=None):
    result = []
    quarters = [(d.day.month-1)//3+1 for d in ledger]
    for part in (0,1,2,3):
        indices = [i for i,q in enumerate(quarters) if q == part or part == 0]
        first, last = indices[0], indices[-1]
        segment = ledger[first:last+1]
        start = ledger[first-1].booked_equity if first else FUND
        end = segment[-1].booked_equity
        peak, drawdown = start, Decimal(0)
        for entry in segment:
            peak = max(peak, entry.booked_equity)
            drawdown = max(drawdown, 1-entry.booked_equity/peak)
        metrics = dict.fromkeys(("n","training_up_rate","up_rate","majority_accuracy","accuracy",
                                 "balanced_accuracy","prevalence_brier","brier"))
        if scores is not None:
            metrics = forecast_diagnostics(train, decisions[first:last+1], scores, 2026, 5)
            # Parallel tree summation can differ by one floating-point unit across runs.
            metrics = {name: round(value, 12) if isinstance(value, float) else value
                       for name,value in metrics.items()}
        fees = sum(e.fee for e in segment)
        taxes = sum(e.sell_tax for e in segment)
        slip = sum(e.slippage_cost for e in segment)
        result.append(dict(symbol=symbol, condition=tag, strategy=model, period=f"Q{part}" if part else "Q1-Q3",
                           first_session=segment[0].day, last_session=segment[-1].day, sessions=len(segment),
                           horizon=5 if scores is not None else None, train_rows=len(train) if train else None,
                           forecast_days=metrics["n"], **{k:v for k,v in metrics.items() if k not in ("n","horizon")},
                           start_booked_krw=start, end_booked_krw=end, booked_return_pct=100*(end/start-1),
                           booked_max_drawdown_pct=100*drawdown, trades=sum(e.filled_qty>0 for e in segment),
                           holding_days=sum(e.shares>0 for e in segment), fee_krw=fees, sell_tax_krw=taxes,
                           slippage_krw=slip, total_cost_krw=fees+taxes+slip,
                           paid_gross_dividend_krw=sum(e.paid_dividend for e in segment),
                           pending_rights=segment[-1].pending_rights,
                           days_with_unpriced_rights=sum(e.equity is None for e in segment)))
    if not isclose(float(result[0]["booked_return_pct"])/100+1,
                   (1+float(result[1]["booked_return_pct"])/100) *
                   (1+float(result[2]["booked_return_pct"])/100) *
                   (1+float(result[3]["booked_return_pct"])/100), abs_tol=1e-12):
        raise ValueError("Three quarterly returns do not reconcile to the continuous account")
    if scores is not None and (result[0]["forecast_days"] != 177
            or sum(r["forecast_days"] for r in result[1:]) != 177):
        raise ValueError("Missing or duplicated scored prediction")
    return result


def evaluate(symbol, stage):
    prices, sessions = price_panel(symbol), sessions_for(symbol)
    train, decisions = prepare_fold(symbol, prices, sessions, include_news=stage == "news")
    tags = ["market"] if stage == "market" else attach_news(symbol, sessions, decisions)
    rows = []
    if stage == "market":
        closes = [r["close"] for r in prices]
        ma = {date.fromisoformat(r["date"]):sma20_target(closes[i-19:i+1])
              for i,r in enumerate(prices) if i >= 19}
        for name,targets in (("cash",{}), ("buy_hold",{sessions[0].previous_session:True}), ("ma20",ma)):
            ledger = run_account(sessions, targets)
            record_result(OUT / symbol / "baseline" / name, ledger, lambda d,h: None, 5)
            rows.extend(period_rows(symbol, "baseline", name, ledger, decisions))
    for tag in tags:
        columns = (*FEATURES, *CONDITIONS[tag])
        if any(values(r, columns) is None for r in [*train, *decisions]):
            raise ValueError(f"Missing {tag} input for {symbol}")
        for model in MODELS:
            scores = supervised(train, decisions, model, columns, 5)
            ledger = run_account(sessions, lambda d,h:threshold(scores[d], h))
            record_result(OUT / symbol / tag / model, ledger, lambda d,h:scores[d], 5)
            rows.extend(period_rows(symbol, tag, model, ledger, decisions, train, scores))
    print(f"{symbol}: {len(train)} matured training cases through {train[-1]['label_end_date_5']}, "
          f"{len(sessions)} sessions, {len(rows)//4} accounts")
    return rows


def main():
    import sklearn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("market","news","all"), default="all")
    args = parser.parse_args()
    if sklearn.__version__ != "1.7.2":
        raise ValueError("Use frozen scikit-learn 1.7.2")
    verify(json.loads(MANIFEST.read_text(encoding="utf-8")))
    restore()
    stages = ("market","news") if args.stage == "all" else (args.stage,)
    merged = []
    news_inputs = {p.name: digest(p) for p in (COVERAGE, DAILY) if p.exists()}
    news_receipt = OUT / "news-inputs.json"
    for stage in stages:
        rows = [r for symbol in SYMBOLS for r in evaluate(symbol, stage)]
        dest = OUT / f"{stage}.csv"
        if rows:
            write_csv(dest, list(rows[0]), rows)
            if stage == "news":
                write_json(news_receipt, news_inputs)
        elif dest.exists():
            raise ValueError("A previously eligible news condition lost its coverage")
        elif args.stage == "news":
            raise ValueError("No audited news conditions available for the requested stage")
    for stage in ("market","news"):
        dest = OUT / f"{stage}.csv"
        if dest.is_file():
            if stage == "news" and (not news_receipt.is_file() or
                    json.loads(news_receipt.read_text(encoding="utf-8")) != news_inputs):
                raise ValueError("Cached news accounts no longer match their audited inputs")
            merged.extend(read(dest))
    if not merged or not any(r["condition"] == "baseline" for r in merged):
        raise ValueError("Run the market stage before publishing")
    benchmark = {(r["symbol"],r["period"]):Decimal(r["booked_return_pct"]) for r in merged
                 if r["strategy"] == "buy_hold"}
    for r in merged:
        r["net_return_minus_buy_hold_pp"] = Decimal(r["booked_return_pct"]) - benchmark[r["symbol"],r["period"]]
    write_csv(PUBLISHED, list(merged[0]), merged)
    print(f"{len(merged)} period-level results; market snapshot {digest(SNAPSHOT)}; ends {END}")


if __name__ == "__main__":
    main()
