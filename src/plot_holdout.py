"""Compare annual return differences from the frozen logistic-regression accounts."""
from src.fetch_market import ROOT, SYMBOLS
from src.report import read


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager

    kr_font = next((name for name in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic")
                    if any(f.name == name for f in fontManager.ttflist)), None)
    if kr_font:
        plt.rcParams.update({"font.family": kr_font, "axes.unicode_minus": False})
    stocks = ("삼성전자", "SK하이닉스", "NAVER") if kr_font else ("Samsung Electronics", "SK hynix", "NAVER")
    labels = (("시장 모델 - 매수 후 보유", "다매체 계약 - 이투데이 계약") if kr_font else
              ("Market model minus buy-and-hold", "Expanded minus EToday contracts"))
    comparisons = ("market_minus_buy_hold", "expanded_minus_etoday")
    records = {(r["symbol"], r["comparison"]): r for r in read(ROOT / "research/holdout_comparison.csv")
               if r["model"] == "logistic"}
    fig, axes = plt.subplots(2, 3, figsize=(10.1, 6.7), sharey="row")
    fig.subplots_adjust(left=.09, right=.98, bottom=.1, top=.81, hspace=.47, wspace=.12)
    fig.text(.052, .943, "매수·매도 전략의 연간 순수익률 차이" if kr_font else "Annual net return differences",
             weight="bold", fontsize=17)
    fig.text(.052, .892, ("5거래일 로지스틱 회귀   |   회색은 개발 검증, 진한 색은 2025년 최종 시험" if kr_font else
                           "Five-day logistic regression   |   Gray: development, color: final test"), fontsize=10)
    fields = [f"development_{y}_pp" for y in (2022, 2023, 2024)] + ["final_2025_pp"]
    for i, comparison in enumerate(comparisons):
        panel = [[float(records[s, comparison][key]) for key in fields] for s in SYMBOLS]
        lo, hi = min(0, min(map(min, panel))), max(0, max(map(max, panel)))
        pad = max(1, (hi - lo) * .21)
        for j, (values, ax) in enumerate(zip(panel, axes[i])):
            ax.set_ylim(lo-pad, hi+pad)
            ax.grid(axis="y", color="#dde2e7", linewidth=.65)
            ax.set_axisbelow(True)
            ax.bar(range(4), values, color=["#aab6c1"] * 3 + [("#284f79", "#17675c")[i]], width=.64)
            ax.axhline(0, color="#515e67", linewidth=.8)
            ax.set_xticks(range(4), ["22", "23", "24", "25"])
            ax.spines[["left", "right", "top"]].set_visible(False)
            ax.spines["bottom"].set_color("#b8c1ca")
            ax.tick_params(length=0, labelsize=9)
            if i == 0:
                ax.set_title(stocks[j], weight="bold", fontsize=11)
            if j == 0:
                ax.set_ylabel(labels[i] + " (%p)", fontsize=10)
            above = values[-1] >= 0
            ax.annotate(f"{values[-1]:+.2f}", (3, values[-1]), xytext=(0, 5 if above else -5),
                        textcoords="offset points", ha="center", va="bottom" if above else "top", fontsize=9)
    fig.savefig(ROOT / "docs/holdout-2025-results.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
