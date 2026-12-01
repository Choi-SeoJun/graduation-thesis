"""Reconcile the 2025 SK hynix contract-source accounts at each execution open."""
from datetime import date
from decimal import Decimal
from itertools import groupby
from math import isclose

from src.fetch_market import ROOT, write_csv
from src.report import read


CAPITAL = Decimal(10_000_000)
SOURCE = ROOT / "data/local/final-2025/000660/news"
RESEARCH = ROOT / "research"
CONDITIONS = ("contracts-earnings", "union-contracts-earnings")


def account_terms(ledger):
    """Value trading gains at unadjusted opens, with separate costs and dividends."""
    gross = sum(int(a["shares"]) * (Decimal(b["reference_open"]) - Decimal(a["reference_open"]))
                for a, b in zip(ledger, ledger[1:]))
    costs = sum(Decimal(r[c]) for r in ledger for c in ("fee", "sell_tax", "slippage_cost"))
    dividends = sum(Decimal(r["paid_dividend"]) for r in ledger) + Decimal(ledger[-1]["receivable"])
    closing_value = Decimal(ledger[-1]["booked_equity"])
    if (int(ledger[0]["prior_shares"]) or int(ledger[-1]["shares"]) or int(ledger[-1]["pending_rights"])
            or CAPITAL + gross - costs + dividends != closing_value):
        raise ValueError("Open-to-open gains, distributions and costs must reconcile to final equity")
    return closing_value, costs, dividends


def holding_periods(d, e):
    """Group by actual quantity after the open; the exit open belongs to the prior period."""
    if len(d) != 242 or len(e) != 242:
        raise ValueError("Expected a full 2025 ledger for each condition")
    for a, b in zip(d, e):
        if any(a[k] != b[k] for k in ("day", "decision_day", "reference_open", "terminal")):
            raise ValueError("D and E must share an execution calendar and market prices")
    periods = []
    indices = range(len(d) - 1)
    for (shares_d, shares_e), group in groupby(indices, lambda i: (int(d[i]["shares"]), int(e[i]["shares"]))):
        starts = list(group)
        left, right = d[starts[0]], d[starts[-1] + 1]
        op, end_op = Decimal(left["reference_open"]), Decimal(right["reference_open"])
        pnl = (shares_e - shares_d) * (end_op - op)
        periods.append({"from_open": left["day"], "to_open": right["day"], "open_intervals": len(starts),
                        "entry_open_krw": op, "exit_open_krw": end_op, "etoday_shares": shares_d,
                        "expanded_shares": shares_e, "price_pnl_difference_krw": pnl})
    return periods


def plot(ledger, periods):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic") if name in fonts), None)
    if font is None:
        raise RuntimeError("Install a Korean font (Noto Sans CJK KR, Malgun Gothic or NanumGothic) for the figure.")
    dates = [date.fromisoformat(r["day"]) for r in ledger]
    dark, dcolor, ecolor = "#1c2937", "#345a86", "#147467"
    with plt.rc_context({"font.family": font, "axes.unicode_minus": False, "font.size": 10}):
        fig, (price, positions) = plt.subplots(2, 1, figsize=(10.2, 5.4), sharex=True,
                                               gridspec_kw={"height_ratios": [2.7, 1]})
        fig.subplots_adjust(left=.16, right=.98, top=.80, bottom=.13, hspace=.16)
        fig.text(.045, .936, "SK하이닉스의 2025년 시가와 두 계좌의 보유 구간", size=16, weight="bold", color=dark)
        fig.text(.045, .873, "분기 실적은 양쪽 모두 이투데이 자료를 사용했다. 막대 안 숫자는 실제 보유 주식 수다.",
                 size=10, color=dark)
        price.plot(dates, [float(r["reference_open"])/10000 for r in ledger], color=dark, lw=1.7)
        price.set_ylabel("시가 (만 원)")
        price.yaxis.set_major_locator(MultipleLocator(10))
        price.grid(axis="y", lw=.5, color="#dbe1e6")
        price.tick_params(axis="x", which="both", length=0)
        for item in periods:
            start, end = (mdates.date2num(date.fromisoformat(item[k])) for k in ("from_open", "to_open"))
            counts = (item["etoday_shares"], item["expanded_shares"])
            if bool(counts[0]) != bool(counts[1]):
                price.axvspan(start, end, color=dcolor if counts[0] else ecolor, lw=0, alpha=.16)
                price.plot(start, float(item["entry_open_krw"])/10000, "o", color=dcolor if counts[0] else ecolor, ms=4)
            for (level, color), qty in zip(((1, dcolor), (0, ecolor)), counts):
                if qty:
                    positions.broken_barh([(start, end - start)], (level-.26, .52), facecolors=color)
                    if end-start >= 11:
                        positions.text((start+end)/2, level, str(qty), ha="center", va="center", color="white",
                                       size=8.5, weight="bold")
        positions.set_ylim(-.55, 1.55)
        positions.set_yticks([1, 0], ["이투데이 계약", "다매체 계약"])
        positions.xaxis.set_major_locator(mdates.MonthLocator())
        positions.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{mdates.num2date(x).month}월"))
        positions.set_xlim(date(2024,12,31), dates[-1])
        for axis in (price, positions):
            axis.spines[["top", "right", "left"]].set_visible(False)
            axis.spines["bottom"].set_color("#c9d2d9")
            axis.tick_params(axis="both", length=0, colors=dark)
        fig.text(.16, .042, "위 차트의 음영은 한 계좌만 보유한 기간이다. 보유 구간은 시작 시가부터 종료 시가 직전까지다.",
                 size=9, color=dark)
        fig.savefig(ROOT / "docs/holdout-hynix-case.png", dpi=180, facecolor="white")
        plt.close(fig)


def main():
    d, e = [read(SOURCE / c / "logistic/ledger.csv") for c in CONDITIONS]
    d_equity, d_costs, d_div = account_terms(d)
    e_equity, e_costs, e_div = account_terms(e)
    periods = holding_periods(d, e)
    gross_diff = sum(p["price_pnl_difference_krw"] for p in periods)
    net_diff = gross_diff + d_costs - e_costs + e_div - d_div
    changes = [(a["decision_day"], a["day"]) for a, b in zip(d, e)
               if a["terminal"] == "False" and a["order"] != b["order"]]
    public_changes = [(r["decision_close"], r["execution_open"]) for r in read(RESEARCH / "holdout_execution_changes.csv")
                      if r["symbol"] == "000660" and r["model"] == "logistic"]
    public = next(r for r in read(RESEARCH / "holdout_source_contrasts.csv")
                  if r["symbol"] == "000660" and r["model"] == "logistic" and r["contrast"] == "with-earnings")
    if (len(changes) != 6 or changes != public_changes or net_diff != e_equity - d_equity
            or not isclose(float(100 * net_diff / CAPITAL), float(public["net_return_delta_pp"]), abs_tol=1e-10)):
        raise ValueError("Case must reproduce the six public fills and the annual return difference")
    write_csv(RESEARCH / "holdout_hynix_periods.csv", list(periods[0]), periods)
    plot(d, periods)
    print(f"Price P&L {gross_diff} + cost savings {d_costs-e_costs} + dividends {e_div-d_div} = {net_diff} KRW")


if __name__ == "__main__":
    main()
