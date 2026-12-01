"""Plot the observed accounts against their conditional timing distributions."""
from src.fetch_market import ROOT, SYMBOLS
from src.report import read
from src.server_train import YEARS


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    rows = read(ROOT / "research/timing_benchmark.csv")
    keys = [(r["symbol"], int(r["validation_year"])) for r in rows]
    if keys != [(symbol, year) for symbol in SYMBOLS for year in YEARS]:
        raise ValueError("Expected nine stock-year comparisons in published order")
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Malgun Gothic", "Noto Sans CJK KR", "NanumGothic") if f in fonts), None)
    if not font:
        raise RuntimeError("Install a Korean font to render the timing benchmark figure.")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})
    names = {"005930": "삼성전자", "000660": "SK하이닉스", "035420": "NAVER"}
    y = [0, 1, 2, 3.8, 4.8, 5.8, 7.6, 8.6, 9.6]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.6), sharey=True)
    fig.subplots_adjust(top=.78, left=.225, right=.98, bottom=.19, wspace=.15)
    fig.text(.035, .94, "같은 기간을 보유할 때 모델의 매매 날짜는 얼마나 유리했나?", weight="bold", fontsize=18)
    fig.text(.035, .885, "뉴스 없는 로지스틱 회귀 · 같은 보유 구간 길이와 체결 횟수 · 종목과 연도별 무작위 비교 계좌 2,000개",
             color="#354654", fontsize=10)
    for ax, metric, title in zip(axes, ("return", "drawdown"), ("연간 순수익률 (%)", "연간 최대낙폭 (%)")):
        def values(stat):
            return [float(r[f"{metric}_{stat}_pct"]) for r in rows]
        ax.set_title(title, loc="left", fontsize=11, pad=9, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#d9e1e5", linewidth=.65)
        if metric == "return":
            ax.axvline(0, color="#849099", linewidth=.85, zorder=1)
        ax.hlines(y, values("p05"), values("p95"), color="#a3b6c1", linewidth=4, zorder=2)
        ax.scatter(values("median"), y, color="#364e5b", marker="|", s=115, zorder=3)
        ax.scatter(values("observed"), y, color="#ae4d22", marker="D", s=33, zorder=4)
        if metric == "drawdown":
            ax.set_xlim(left=0)
        ax.tick_params(axis="both", length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_yticks(y, [f"{names[symbol]}   {year}" if year == YEARS[0] else str(year)
                           for symbol, year in keys], fontsize=9)
    axes[0].set_ylim(y[-1] + .65, -.65)
    handles = [Line2D([], [], color="#a3b6c1", lw=4, label="비교 계좌 5~95백분위"),
               Line2D([], [], color="#364e5b", marker="|", markersize=11, linestyle="", label="비교 계좌 중앙값"),
               Line2D([], [], color="#ae4d22", marker="D", markersize=6, linestyle="", label="실제 모델 계좌")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5,.03), fontsize=9)
    fig.savefig(ROOT / "docs/timing-benchmark.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
