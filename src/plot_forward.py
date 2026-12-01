"""Draw the three sealed 2026 market-only paper accounts from their execution ledgers."""
from datetime import date

from src.forward_test import FUND, OUT, PUBLISHED
from src.fetch_market import ROOT, SYMBOLS
from src.report import read


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager

    available = {f.name for f in fontManager.ttflist}
    font = next((f for f in ("Malgun Gothic","Noto Sans CJK KR","NanumGothic") if f in available), None)
    if font:
        plt.rcParams.update({"font.family":font, "axes.unicode_minus":False})
    names = ("삼성전자", "SK하이닉스", "NAVER") if font else ("Samsung Electronics", "SK hynix", "NAVER")
    labels = ("매수 후 보유", "시장변수 로지스틱 회귀") if font else ("Buy and hold", "Market-only logistic regression")
    reported = {(r["symbol"],r["strategy"]):float(r["booked_return_pct"]) for r in read(PUBLISHED)
                if r["period"]=="Q1-Q3" and r["condition"] in ("baseline","market")}
    fig, axes = plt.subplots(3, 1, figsize=(8.7,7.9), sharex=True)
    fig.subplots_adjust(left=.11,right=.98,bottom=.07,top=.88,hspace=.31)
    fig.suptitle("매수 후 보유와 시장변수 모델의 일별 누적수익률" if font else
                 "Daily cumulative booked return, January–September 2026", x=.11,ha="left",fontsize=15,weight="bold")
    for ax, symbol, name in zip(axes,SYMBOLS,names,strict=True):
        for (tag, strategy), color, style, label in zip(
                (("baseline","buy_hold"),("market","logistic")), ("#40698b","#a53f1b"),
                ("-","--"), labels, strict=True):
            ledger = read(OUT/symbol/tag/strategy/"ledger.csv")
            dates = [date(2025,12,30), *(date.fromisoformat(r["day"]) for r in ledger)]
            returns = [0, *(100*(float(r["booked_equity"])/float(FUND)-1) for r in ledger)]
            if len(dates) != 183 or abs(returns[-1]-reported[symbol,strategy]) > 1e-8:
                raise ValueError(f"Plot ledger disagrees with published account: {symbol}/{strategy}")
            ax.plot(dates,returns,linestyle=style,color=color,lw=1.6,label=label)
        ax.axhline(0,color="#53626d",lw=.7)
        for qend in (date(2026,3,31), date(2026,6,30)):
            ax.axvline(qend,color="#9ba4a9",linestyle=":",lw=.9)
        ax.set_title(name,loc="left",fontsize=11,weight="bold",pad=3)
        ax.set_ylabel("%")
        ax.grid(axis="y",alpha=.27)
        ax.spines[["right","top"]].set_visible(False)
    axes[-1].set_xticks([date(2026,m,1) for m in range(1,10)], [f"{m}월" if font else f"{m:02d}" for m in range(1,10)])
    axes[-1].set_xlim(date(2025,12,30),date(2026,9,30))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",bbox_to_anchor=(.10,.945),
               frameon=False,ncol=2)
    fig.savefig(ROOT/"docs/forward-2026-equity.png", dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
