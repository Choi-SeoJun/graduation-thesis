"""Build the frozen daily FQI fold for 2025. Only --train fits and replays policies."""
import argparse
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.fetch_market import SYMBOLS, write_csv, write_json
from src.holdout_market import DIVIDENDS, SNAPSHOT, market_rows, sessions_2025
from src.holdout_test import COVERAGE, DAILY, OUT, YEAR, audited_news
from src.market_data import FEATURES
from src.news_schema import CONDITIONS, CONTRACT, EARNINGS, UNION_CONTRACT
from src.rights import load_sessions
from src.server_setup import MANIFEST, digest, verify
from src.server_train import SEEDS, exploration, greedy, observable, q_scores, read_panel, replay_policy, values
from src.source_comparison import compare_runs, summarize_seeds


HOLDOUT_RUNS = OUT / "server-runs/fqi-daily/paired-observed"
NEWS_COLUMNS = (*CONTRACT, *UNION_CONTRACT, *EARNINGS)


def decision_rows(past, prices, sessions, news):
    """Project only observations at the previous close, including the December carry-in."""
    dates = [s.day.isoformat() for s in sessions]
    prior = [r["date"] for r in past]
    if (not prior or not dates or prior != sorted(set(prior)) or prior[-1][:4] != "2024"
            or dates != sorted(set(dates)) or any(d[:4] != str(YEAR) for d in dates)
            or [s.previous_session.isoformat() for s in sessions] != [prior[-1], *dates[:-1]]
            or [r["date"] for r in prices] != prior + dates or set(news) != set(dates)):
        raise ValueError("Discontinuous 2024/2025 decision-, price- or news-session sequence")
    carry = prices[len(past) - 1]
    if values(carry, FEATURES) != values(past[-1], FEATURES):
        raise ValueError("Recomputed December close differs from the frozen development market state")
    decisions = []
    for price in prices[len(past) - 1:-1]:
        day = price["date"]
        edition = past[-1] if day == prior[-1] else news[day]
        row = {"date": day, **{k: price[k] for k in FEATURES}, **{k: edition[k] for k in NEWS_COLUMNS}}
        if values(row, (*FEATURES, *NEWS_COLUMNS)) is None:
            raise ValueError(f"Missing FQI input on {day}")
        decisions.append(row)
    return decisions


def fit_accounts(work, symbol, history, training, sessions, decisions):
    observed = {date.fromisoformat(r["date"]): r for r in decisions}
    eligible = sum(observable(r) for r in list(training.values())[:-2])
    pairs = []
    for seed in SEEDS:
        transitions = exploration(history, training, seed)
        if len(transitions) != eligible:
            raise ValueError("Training action count differs from the frozen development calendar")
        name = f"fqi-{seed}"
        for condition, news_columns in CONDITIONS.items():
            scores = q_scores(history, training, transitions, decisions, (*FEATURES, *news_columns), seed)
            replay_policy(work / condition / name, sessions, lambda day, held: scores[day, held], greedy, False)
        pairs.extend(compare_runs(work, symbol, YEAR, name, seed, observed, False))
    comparison = work / "source-comparison"
    write_csv(comparison / "fqi.csv", list(pairs[0]), pairs)
    summary = summarize_seeds(pairs, SEEDS)
    write_csv(comparison / "fqi-seeds.csv", list(summary[0]), summary)


def run_stock(symbol, train):
    past = read_panel(symbol, None)
    history = load_sessions(symbol)
    training = {date.fromisoformat(r["date"]): r for r in past}
    if [s.day for s in history] != list(training) or any(not 2020 <= s.day.year <= 2024 for s in history):
        raise ValueError("Training sessions and the verified 2020–2024 panel differ")
    sessions = sessions_2025(symbol)
    news = audited_news(symbol, [s.day.isoformat() for s in sessions])
    decisions = decision_rows(past, market_rows(symbol), sessions, news)
    info = {
        "symbol": symbol, "year": YEAR, "method": "fqi-daily", "seeds": list(SEEDS),
        "conditions": list(CONDITIONS), "training_sessions": len(history),
        "training_decisions": sum(observable(r) for r in past[:-2]),
        "first_training_execution": str(history[0].day), "training_reward_through": str(history[-1].day),
        "first_decision": decisions[0]["date"], "first_execution": str(sessions[0].day),
        "last_execution": str(sessions[-1].day), "sessions": len(sessions),
        "input_sha256": {p.name: digest(p) for p in (MANIFEST, SNAPSHOT, DIVIDENDS, COVERAGE, DAILY)},
    }
    print(f"{symbol}: {info['training_decisions']} historical actions; first decision {info['first_decision']}; "
          f"{len(sessions)} execution sessions; {len(CONDITIONS) * len(SEEDS)} policies", flush=True)
    if not train:
        return
    dest = HOLDOUT_RUNS / symbol / str(YEAR)
    if dest.exists():
        marker = json.loads((dest / "completed.json").read_text(encoding="utf-8"))
        if marker["inputs"] != info or any(digest(dest / p) != h for p, h in marker["output_sha256"].items()):
            raise ValueError(f"Existing result or its inputs changed: {dest}")
        print(f"{symbol}: verified existing completed run", flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "result"
        fit_accounts(work, symbol, history, training, sessions, decisions)
        hashes = {p.relative_to(work).as_posix(): digest(p) for p in sorted(work.rglob("*")) if p.is_file()}
        write_json(work / "completed.json", {"inputs": info, "output_sha256": hashes})
        work.rename(dest)
    print(f"{symbol}: published complete accounts under {dest}", flush=True)


def main(argv=None):
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=SYMBOLS)
    parser.add_argument("--train", action="store_true", help="Fit all 5 seeds and replay all 5 conditions")
    args = parser.parse_args(argv)
    if sklearn.__version__ != "1.7.2":
        raise ValueError("Use the frozen scikit-learn 1.7.2 environment")
    verify(json.loads(MANIFEST.read_text(encoding="utf-8")))
    for symbol in (args.symbol,) if args.symbol else SYMBOLS:
        run_stock(symbol, args.train)


if __name__ == "__main__":
    main()

