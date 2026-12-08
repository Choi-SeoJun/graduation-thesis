"""Market-only FQI sensitivity. Run python -m src.robust_seeds --train --workers 8.

Each stock-year starts in cash. Use the original paired-observed market
specification, including the six masked constant columns. Keep all newly
trained ledgers separate from the five-seed study.
Use --plot-only to regenerate the figure from the published 450 rows.
Use --verify-windows to check the published raw data against Git revision 14c7923.
Without options, replay the local ledgers, publish CSVs and redraw the figure.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import lru_cache
import json
import os
from statistics import mean, median, quantiles, stdev

from src import forward_fqi, holdout_fqi
from src.execution import run_account
from src.fetch_market import ROOT, SYMBOLS, write_csv, write_json
from src.forward_fqi_report import checked_replay
from src.fqi_repeat import runtime
from src.market_data import FEATURES
from src.news_schema import CONDITIONS
from src.report import read
from src.rights import load_sessions
from src.server_setup import MANIFEST, verify
from src.server_train import (SEEDS, YEARS, exploration, greedy, panel_fold, q_scores,
                              read_panel, replay_policy)
from src.timing_benchmark import performance

ALL_SEEDS = (*SEEDS, *range(101, 126))
FOLDS = (2025, 2026, *YEARS)
WORK = ROOT / "data/local/robust-seeds"
PUBLIC = ROOT / "research"
YEARS_ORDERED = sorted(FOLDS)


@lru_cache(maxsize=3)
def fold(symbol, year):
    if year == 2026:
        return forward_fqi.prepare(symbol)[:4]
    past = read_panel(symbol, None)
    history = load_sessions(symbol)
    training = {date.fromisoformat(r["date"]): r for r in past}
    if [s.day for s in history] != list(training):
        raise ValueError(f"Panel calendar differs from execution sessions for {symbol}")
    if year == 2025:
        sessions = holdout_fqi.sessions_2025(symbol)
        news = holdout_fqi.audited_news(symbol, [str(s.day) for s in sessions])
        decisions = holdout_fqi.decision_rows(past, holdout_fqi.market_rows(symbol), sessions, news)
    else:
        _, decisions = panel_fold(past, year, None)
        sessions = [s for s in history if s.day.year == year]
        history = [s for s in history if s.day.year < year]
        training = {d: r for d, r in training.items() if d.year < year}
    return history, training, sessions, decisions


def account(symbol, year, seed):
    return WORK / symbol / str(year) / f"fqi-{seed}"


def fit(key):
    symbol, year, seed = key
    history, training, sessions, decisions = fold(symbol, year)
    transitions = exploration(history, training, seed, price_only=year == 2026)
    if len(transitions) != len(history) - 2 or len(decisions) != len(sessions):
        raise ValueError(f"Incomplete market fold for {key}")
    qs = q_scores(history, training, transitions, decisions, (*FEATURES, *CONDITIONS["market"]), seed)
    replay_policy(account(*key), sessions, lambda d, held: qs[d, held], greedy, False)
    return key


def train(workers):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import sklearn
    if sklearn.__version__ != "1.7.2":
        raise ValueError("Use the original scikit-learn 1.7.2 environment")
    verify(json.loads(MANIFEST.read_text(encoding="utf-8")))
    write_json(WORK / "runtime.json", runtime())
    jobs = [(s, y, k) for y in FOLDS for k in ALL_SEEDS for s in SYMBOLS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, key in enumerate(pool.map(fit, jobs), 1):
            if i % 15 == 0:
                print(f"Trained {i}/{len(jobs)} through {key}", flush=True)


def references():
    refs = {}
    for name in ("development_fqi", "holdout_fqi", "forward_2026_fqi"):
        for r in read(PUBLIC / f"{name}.csv"):
            if r["condition"] == "market" and r.get("period", "Q1-Q3") == "Q1-Q3":
                key = r["symbol"], int(r.get("validation_year", 2026)), int(r["seed"])
                if key in refs:
                    raise ValueError(f"Duplicate published policy {key}")
                refs[key] = r
    expected = {(s, y, k) for s in SYMBOLS for y in FOLDS for k in SEEDS}
    if set(refs) != expected:
        raise ValueError("Incomplete original market accounts")
    return refs


def distribution(name, values):
    # Inclusive interpolation is the convention used for the box plots.
    q1, q2, q3 = quantiles(values, n=4, method="inclusive")
    stats = dict(mean=mean(values), median=q2, sd=stdev(values), q1=q1, q3=q3,
                 min=min(values), max=max(values))
    return {f"{name}_{k}_pct": v for k, v in stats.items()}


def summary(rows, comparisons):
    r = rows[0]
    returns = [x["booked_return_pct"] for x in rows]
    draws = [x["booked_max_drawdown_pct"] for x in rows]
    wins = sum(x["beats_buy_hold"] for x in rows)
    return dict(symbol=r["symbol"], validation_year=r["validation_year"], period=r["period"],
                training_os=r["training_os"], n=len(rows), **distribution("return", returns),
                **distribution("mdd", draws), buy_hold_return_pct=r["buy_hold_return_pct"],
                buy_hold_max_drawdown_pct=r["buy_hold_max_drawdown_pct"], wins_vs_buy_hold=wins,
                ties_vs_buy_hold=returns.count(r["buy_hold_return_pct"]),
                win_rate_vs_buy_hold_pct=100*wins/len(rows), logistic_return_pct=r["logistic_return_pct"],
                wins_vs_logistic=sum(x["booked_return_pct"] > r["logistic_return_pct"] for x in rows),
                ubuntu5_median_pct=median(x["ubuntu_return_pct"] for x in comparisons),
                rerun5_median_pct=median(x["rerun_return_pct"] for x in comparisons),
                changed_returns_vs_ubuntu5=sum(x["return_changed"] for x in comparisons))


def report():
    refs = references()
    machine = json.loads((WORK / "runtime.json").read_text(encoding="utf-8"))["system"]
    raw, checks, stats = [], [], []
    for symbol in SYMBOLS:
        for year in YEARS_ORDERED:
            sessions = fold(symbol, year)[2]
            # The development CSV rounds its benchmark to four decimals.
            # Replay full precision to keep identical buy-and-hold paths tied.
            bh, bh_dd = performance(run_account(sessions, {sessions[0].previous_session: True}))
            ref = refs[symbol, year, SEEDS[0]]
            if (abs(bh - float(ref["buy_hold_return_pct"])) > .000051 or
                    abs(bh_dd - float(ref["buy_hold_max_drawdown_pct"])) > .000051):
                raise ValueError(f"Buy-and-hold reference changed in {symbol}/{year}")
            for seed in ALL_SEEDS:
                key = symbol, year, seed
                folder = account(*key)
                ledger = checked_replay(folder / "ledger.csv", sessions, "fqi")
                ret, mdd = performance(ledger)
                trades = sum(e.filled_qty > 0 for e in ledger)
                saved = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
                if ((ret, mdd, trades) != (100*saved["book_return"], 100*saved["book_max_drawdown"], saved["trades"])
                        or not ledger[-1].terminal or ledger[-1].shares):
                    raise ValueError(f"Summary or terminal position changed for {key}")
                raw.append(dict(symbol=symbol, validation_year=year, period="Q1-Q3" if year == 2026 else "FY",
                                condition="market", training_os=machine, seed=seed, original_seed=int(seed in SEEDS),
                                sessions=len(ledger), booked_return_pct=ret, booked_max_drawdown_pct=mdd,
                                trades=trades, holding_sessions=sum(e.shares > 0 for e in ledger),
                                pending_rights=ledger[-1].pending_rights,
                                buy_hold_return_pct=bh, buy_hold_max_drawdown_pct=bh_dd,
                                return_minus_buy_hold_pp=ret-bh, beats_buy_hold=int(ret > bh),
                                logistic_return_pct=float(ref["logistic_return_pct"])))
                if key in refs:
                    old = refs[key]
                    prior = float(old["booked_return_pct"])
                    prior_dd = float(old["booked_max_drawdown_pct"])
                    checks.append(dict(symbol=symbol, validation_year=year, seed=seed, rerun_os=machine,
                                       ubuntu_return_pct=prior, rerun_return_pct=ret, return_delta_pp=ret-prior,
                                       return_changed=int(abs(ret-prior) > 1e-9), ubuntu_mdd_pct=prior_dd,
                                       rerun_mdd_pct=mdd, mdd_delta_pp=mdd-prior_dd,
                                       ubuntu_trades=old["trades"], rerun_trades=trades))
            stats.append(summary(raw[-len(ALL_SEEDS):], checks[-len(SEEDS):]))
    for tag, data in (("", raw), ("_comparison", checks), ("_summary", stats)):
        write_csv(PUBLIC / f"robust_seeds{tag}.csv", list(data[0]), data)
    print(f"Replayed {len(raw)} accounts, compared {len(checks)} published accounts, "
          f"{sum(x['return_changed'] for x in checks)} returns changed.")


def verify_windows():
    """Compare like-for-like retraining against the archived Windows evaluation."""
    import csv
    import subprocess
    old = subprocess.check_output(["git", "show", "14c7923:research/development_fqi.csv"], cwd=ROOT)
    archived = [r for r in csv.DictReader(old.decode("utf-8-sig").splitlines()) if r["condition"] == "market"]
    rerun = read(PUBLIC / "robust_seeds.csv")

    def key(row):
        return row["symbol"], int(row["validation_year"]), int(row["seed"])

    expected = {(s, y, k) for s in SYMBOLS for y in YEARS for k in SEEDS}
    current = {key(r): r for r in rerun if key(r) in expected and r["training_os"] == "Windows"}
    if len(archived) != len(expected) or set(map(key, archived)) != expected or set(current) != expected:
        raise ValueError("Missing original Windows development accounts")
    for original in archived:
        new = current[key(original)]
        for field in ("booked_return_pct", "booked_max_drawdown_pct", "trades", "holding_sessions", "sessions"):
            if abs(float(new[field]) - float(original[field])) > 1e-9:
                raise ValueError(f"Historical Windows comparison failed for {key(original)}: {field}")
    print(f"Matched {len(expected)} historical Windows development accounts at 14c7923.")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    rows = read(PUBLIC / "robust_seeds.csv")
    ink, edge, fill, accent = "#202c36", "#14616a", "#b6dcd9", "#a53d16"
    fig, axes = plt.subplots(3, 1, figsize=(3.55, 4.65), sharex=True)
    fig.subplots_adjust(left=.122, right=.985, top=.874, bottom=.088, hspace=.41)
    fig.text(.125, .984, "Net return (%)", va="top", fontsize=9, weight="bold", color=ink)
    handles = [Patch(facecolor=fill, edgecolor=edge, lw=.8),
               Line2D([], [], marker="D", markersize=4, color=accent, lw=0)]
    fig.legend(handles, ["FQI (30 seeds)", "Buy and hold"], frameon=False, fontsize=7.5,
               loc="upper left", bbox_to_anchor=(.12, .949), ncol=2, columnspacing=1.3,
               handlelength=1.4, handletextpad=.55, borderaxespad=0)
    names = ("Samsung Electronics", "SK hynix", "NAVER")
    for ax, symbol, name in zip(axes, SYMBOLS, names, strict=True):
        groups, benchmarks = [], []
        for year in YEARS_ORDERED:
            block = [r for r in rows if r["symbol"] == symbol and int(r["validation_year"]) == year]
            if sorted(int(r["seed"]) for r in block) != sorted(ALL_SEEDS):
                raise ValueError(f"Missing or duplicated seeds in {symbol}/{year}")
            groups.append([float(r["booked_return_pct"]) for r in block])
            benchmarks.append(float(block[0]["buy_hold_return_pct"]))
        ax.boxplot(groups, widths=.53, patch_artist=True,
                   boxprops=dict(facecolor=fill, edgecolor=edge, linewidth=.8),
                   medianprops=dict(color=ink, linewidth=1.2),
                   whiskerprops=dict(color=edge, linewidth=.75),
                   capprops=dict(color=edge, linewidth=.75),
                   flierprops=dict(marker="o", markersize=2.4, markerfacecolor="white",
                                   markeredgewidth=.65, markeredgecolor=edge))
        ax.scatter([i+.34 for i in range(1, 6)], benchmarks, marker="D", s=13,
                   facecolor=accent, edgecolor="white", linewidth=.35, zorder=5)
        ax.set_title(name, loc="left", fontsize=8, pad=2, weight="bold", color=ink)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#8b949a", linewidth=.7, zorder=0)
        ax.grid(axis="y", color="#d4dadc", linewidth=.45)
        ax.tick_params(length=0, pad=3, labelsize=7.3, labelcolor=ink)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.spines[:].set_visible(False)
        ax.set_xlim(.5, 5.61)
        ax.margins(y=.1)
    axes[-1].set_xticks(range(1, 6), ["2022", "2023", "2024", "2025", "2026\nQ1–Q3"])
    out = ROOT / "논문/그림/강화학습-시드분포.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=450, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--plot-only", action="store_true")
    mode.add_argument("--verify-windows", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.verify_windows:
        verify_windows()
    else:
        if args.train:
            train(args.workers)
        if not args.plot_only:
            report()
        plot()
