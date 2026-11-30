"""Plot the prespecified five-day logistic comparisons from published development tables."""
from src.fetch_market import ROOT, SYMBOLS
from src.report import read
from src.server_train import YEARS


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    research = ROOT / "research"
    market = {(row["symbol"], int(row["validation_year"])): float(row["net_return_minus_buy_hold_pp"])
              for row in read(research / "development_validation.csv")
              if row["model"] == "logistic" and row["condition"] == "market"}
    news = {(row["symbol"], int(row["validation_year"])): float(row["net_return_delta_pp"])
            for row in read(research / "development_source_contrasts.csv")
            if row["model"] == "logistic" and row["contrast"] == "with-earnings"}
    keys = [(symbol, year) for symbol in SYMBOLS for year in YEARS]
    if set(keys) != market.keys() or set(keys) != news.keys():
        raise ValueError("Both panels require all nine stock-year pairs")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    fig.subplots_adjust(left=.224, right=.98, bottom=.17, top=.79, wspace=.13)
    fig.text(.027, .937, "Annual net return differences", fontsize=18, weight="bold")
    fig.text(.027, .885, "Five-day logistic regression forecasts  |  Development validation, 2022–2024",
             fontsize=10, color="#374151")
    panels = [
        (axes[0], market, "Market signals minus buy-and-hold", "#294f83", (-100, 55), [-80, -40, 0, 40]),
        (axes[1], news, "Expanded minus single-source contracts", "#12655e", (-9.3, 8.1), [-8, -4, 0, 4, 8]),
    ]
    positions = [0, 1, 2, 3.65, 4.65, 5.65, 7.3, 8.3, 9.3]
    for ax, data, title, color, limits, ticks in panels:
        ax.set_title(title, fontsize=10.8, weight="bold", loc="left", pad=13)
        ax.set_xlim(limits)
        ax.set_xticks(ticks)
        ax.set_xlabel("Percentage points", fontsize=9, color="#374151")
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.6, color="#e2e8ed")
        ax.axvline(0, color="#6b7280", linewidth=1)
        for boundary in (2.82, 6.47):
            ax.axhline(boundary, color="#d7dde2", linewidth=.65)
        for pos, key in zip(positions, keys):
            value = data[key]
            ax.hlines(pos, min(0, value), max(0, value), linewidth=2.4, color=color)
            ax.plot(value, pos, "o", color=color, markersize=4)
            offset = 5 if value >= 0 else -5
            label = "0.00" if value == 0 else f"{value:+.2f}"
            ax.annotate(label, (value, pos), xytext=(offset, 0), textcoords="offset points",
                        ha="left" if value >= 0 else "right", va="center", fontsize=8.2)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#9ca3af")
        ax.tick_params(axis="both", length=0, labelsize=8.5, pad=5)
    axes[0].set_ylim(9.9, -.6)
    axes[0].set_yticks(positions, [str(y) for _, y in keys])
    names = ("Samsung Electronics", "SK hynix", "NAVER")
    for name, pos in zip(names, positions[1::3]):
        axes[0].text(-.145, pos, name, transform=axes[0].get_yaxis_transform(), ha="right",
                     va="center", fontsize=9.5, weight="bold")
    fig.text(.027, .044, "Both news conditions include EToday earnings. Expanded coverage adds BIGKinds contract reports. "
             "Panels use different scales.", fontsize=8.5, color="#374151")
    fig.savefig(ROOT / "docs/development-validation.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
