"""Plot and reconcile the 2026 market-only FQI and reference equity paths."""
from datetime import date
from decimal import Decimal

from src.fetch_market import ROOT, SYMBOLS
from src.forward_fqi import FORWARD_RUNS
from src.forward_market import END, sessions_for
from src.forward_test import FUND, OUT, PUBLISHED
from src.report import read
from src.server_train import SEEDS


def account_path(path, calendar, published):
    ledger = read(path)
    dates = [date.fromisoformat(row["day"]) for row in ledger]
    if dates != calendar or dates[-1] != END or len(dates) != 182:
        raise ValueError(f"Unexpected dates in {path}")
    equity = [FUND, *(Decimal(row["booked_equity"]) for row in ledger)]
    returns = [(value / FUND - 1) * 100 for value in equity]
    if returns[-1] != Decimal(published):
        raise ValueError(f"Last observed return disagrees with the published account in {path}")
    return list(map(float, returns))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    fonts = {f.name for f in fontManager.ttflist}
    family = next((f for f in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic") if f in fonts), None)
    if family:
        plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})
    names = ("삼성전자", "SK하이닉스", "NAVER") if family else ("Samsung Electronics", "SK hynix", "NAVER")
    title = "세 종목의 일별 누적수익률" if family else "Daily cumulative returns by stock"
    subtitle = ("2026년 1~3분기  ·  뉴스 없는 시장 변수 계좌  ·  거래비용 차감 후 장부수익률 (%)" if family
                else "January–September 2026   ·   Market inputs only   ·   Net booked returns (%)")
    labels = (("강화학습 (학습 5회, 각 1개 선)", "로지스틱 회귀", "매수 후 보유") if family
              else ("Fitted Q iteration (5 training runs)", "Logistic regression", "Buy and hold"))
    reference = {(r["symbol"],r["strategy"]): r["booked_return_pct"] for r in read(PUBLISHED)
                 if r["period"] == "Q1-Q3" and r["condition"] in ("baseline", "market")}
    fqi = {(r["symbol"],int(r["seed"])): r["booked_return_pct"]
           for r in read(ROOT / "research/forward_2026_fqi.csv")
           if r["period"] == "Q1-Q3" and r["condition"] == "market"}
    ink, teal, orange = "#27384a", "#127c80", "#bb4f26"
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 8.0), sharex=True)
    fig.subplots_adjust(left=.105, right=.965, bottom=.073, top=.805, hspace=.43)
    fig.text(.105, .968, title, fontsize=18, weight="bold", color=ink, va="top")
    fig.text(.105, .917, subtitle, fontsize=10.3, color="#405160", va="top")
    handles = [Line2D([], [], color=teal, lw=1.3), Line2D([], [], color=orange, ls="--", lw=1.9),
               Line2D([], [], color=ink, lw=1.8)]
    fig.legend(handles, labels, bbox_to_anchor=(.10, .882), loc="upper left", ncol=3, borderaxespad=0,
               frameon=False, handlelength=2.7, columnspacing=2.1, fontsize=10)
    for ax, symbol, name in zip(axes, SYMBOLS, names, strict=True):
        sessions = sessions_for(symbol)
        calendar = [s.day for s in sessions]
        dates = [sessions[0].previous_session, *calendar]
        for qend in (date(2026,3,31), date(2026,6,30)):
            ax.axvline(qend, color="#b9c1c5", lw=.7, ls=":", zorder=0)
        ax.axhline(0, color="#899399", lw=.9, zorder=1)
        for seed in SEEDS:
            path = FORWARD_RUNS / symbol / "2026/market" / f"fqi-{seed}/ledger.csv"
            returns = account_path(path, calendar, fqi[symbol,seed])
            ax.plot(dates, returns, color=teal, lw=1.2, alpha=.74, zorder=2)
        for tag, strategy, color, style in (("baseline", "buy_hold", ink, "-"),
                                            ("market", "logistic", orange, "--")):
            path = OUT / symbol / tag / strategy / "ledger.csv"
            returns = account_path(path, calendar, reference[symbol,strategy])
            ax.plot(dates, returns, color=color, lw=1.65, ls=style, zorder=3)
        ax.set_title(name, loc="left", fontsize=11, weight="bold", color=ink, pad=5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.grid(axis="y", color="#e4e8e9", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bdc6c9")
        ax.tick_params(axis="both", length=0, labelsize=9, labelcolor="#42505a", pad=5)
        ax.set_xlim(dates[0], dates[-1])
    ticks = [date(2026,m,1) for m in range(1,10)]
    axes[-1].set_xticks(ticks, [f"{m}월" if family else d.strftime("%b") for m,d in enumerate(ticks,1)])
    fig.savefig(ROOT / "docs/forward-2026-fqi-equity.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
