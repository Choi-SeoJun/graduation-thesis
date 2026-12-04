"""Apply the frozen daily FQI policy to independent 2026 Q1–Q3 paper accounts."""
import argparse
from dataclasses import replace
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src import forward_market, forward_test, holdout_market, holdout_test
from src.execution import Dividend
from src.fetch_market import ROOT, SYMBOLS, write_json
from src.market_data import FEATURES
from src.news_schema import CONDITIONS, NEWS
from src.rights import load_sessions
from src.server_setup import MANIFEST, digest, verify
from src.server_train import SEEDS, exploration, greedy, q_scores, read_panel, replay_policy, values

FORWARD_RUNS = ROOT / "data/local/forward-2026/server-runs/fqi-daily/paired-observed"
TAGS = ("market", "contracts", "contracts-earnings")


def input_hashes():
    files = (MANIFEST, holdout_market.SNAPSHOT, holdout_market.DIVIDENDS,
             holdout_test.COVERAGE, holdout_test.DAILY, forward_market.SNAPSHOT,
             forward_market.DIVIDENDS, forward_test.COVERAGE, forward_test.DAILY)
    return {p.name: digest(p) for p in files}


def training_rights(symbol, history):
    """Settle the 2024 Samsung entitlement only as information arrived in 2025."""
    if symbol != "005930":
        return history
    calendar = [s.day for s in history]
    ex_day, announced, pay = date(2024,12,27), date(2025,1,31), date(2025,4,18)
    index = calendar.index(ex_day)
    known = calendar[calendar.index(announced) + 1]
    if (known != date(2025,2,3) or pay not in calendar
            or history[index].dividends != (Dividend(None, None, None),)):
        raise ValueError("The frozen Samsung FY2024 training entitlement or dates changed")
    result = list(history)
    result[index] = replace(history[index], dividends=(Dividend(Decimal(363), pay, known),))
    return result


def observations(history, sessions, development, old_prices, prices, holdout_news):
    """Keep features and event counts as of each close, omitting all future targets."""
    combined = [*history, *sessions]
    days = [s.day for s in combined]
    if (days != sorted(set(days)) or [s.previous_session for s in combined[1:]] != days[:-1]
            or [r["date"] for r in prices] != [str(d) for d in days]
            or [r["date"] for r in old_prices] != [str(s.day) for s in history]
            or [r["date"] for r in development] != [str(s.day) for s in history if s.day.year < 2025]
            or set(holdout_news) != {str(s.day) for s in history if s.day.year == 2025}):
        raise ValueError("Historical, evaluation and news calendars differ")

    editions = {r["date"]: r for r in development} | holdout_news
    training = {}
    for bar, row, original in zip(history, prices[:len(history)], old_prices, strict=True):
        edition = editions[row["date"]]
        market = values(row, FEATURES)
        if (market is None or values(original, FEATURES) != market
                or (bar.day.year < 2025 and values(edition, FEATURES) != market)
                or values(edition, NEWS) is None):
            raise ValueError(f"Changed historical features or missing EToday data on {bar.day}")
        training[bar.day] = {"date": str(bar.day), **{k: row[k] for k in FEATURES},
                             **{k: edition[k] for k in NEWS}}

    decisions = [dict(training[history[-1].day])]
    decisions.extend({"date": r["date"], **{k: r[k] for k in FEATURES}}
                     for r in prices[len(history):-1])
    return training, decisions


def prepare(symbol):
    past = read_panel(symbol, None)
    previous = holdout_market.sessions_2025(symbol)
    history = training_rights(symbol, load_sessions(symbol) + previous)
    sessions = forward_market.sessions_for(symbol)
    if (len(history), history[0].day, history[-1].day, len(sessions), sessions[0].day, sessions[-1].day) != (
            1473, date(2020,1,2), date(2025,12,30), 182, date(2026,1,2), date(2026,9,30)):
        raise ValueError(f"Unexpected frozen 2020–2026 evaluation calendar for {symbol}")
    news = holdout_test.audited_news(symbol, [str(s.day) for s in previous])
    training, decisions = observations(history, sessions, past, holdout_market.market_rows(symbol),
                                       forward_market.price_panel(symbol), news)
    ready = forward_test.attach_news(symbol, sessions, decisions)
    if not set(TAGS[1:]).issubset(ready):
        raise ValueError(f"Missing audited 2026 EToday condition for {symbol}")
    if any(values(r, (*FEATURES, *NEWS)) is None for r in decisions):
        raise ValueError(f"Missing evaluation inputs for {symbol}")
    info = dict(symbol=symbol, year=2026, method="fqi-daily", seeds=list(SEEDS), conditions=list(TAGS),
                training_sessions=len(history), training_decisions=len(history)-2, sessions=len(sessions),
                first_training_execution=str(history[0].day), training_reward_through=str(history[-1].day),
                first_decision=decisions[0]["date"], first_execution=str(sessions[0].day),
                last_execution=str(sessions[-1].day), input_sha256=input_hashes())
    return history, training, sessions, decisions, info


def fit_accounts(work, history, training, sessions, decisions):
    for seed in SEEDS:
        # All EToday inputs are present on this same calendar; exploration needs only the market state.
        transitions = exploration(history, training, seed, price_only=True)
        if len(transitions) != len(history)-2 or transitions[-1].end is not None:
            raise ValueError("Training transitions do not end at the frozen 2025 boundary")
        for tag in TAGS:
            qs = q_scores(history, training, transitions, decisions, (*FEATURES, *CONDITIONS[tag]), seed)
            replay_policy(work / tag / f"fqi-{seed}", sessions, lambda day, held: qs[day,held], greedy, False)


def output_hashes(folder):
    expected = {f"{tag}/fqi-{seed}/{name}" for tag in TAGS for seed in SEEDS
                for name in ("ledger.csv", "summary.json")}
    paths = {p.relative_to(folder).as_posix():p for p in folder.rglob("*")
             if p.is_file() and p != folder / "completed.json"}
    if set(paths) != expected:
        raise ValueError(f"Missing or unexpected 2026 account files under {folder}")
    return {name: digest(paths[name]) for name in sorted(paths)}


def check_completed(folder, info):
    marker = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
    if marker != {"inputs": info, "output_sha256": output_hashes(folder)}:
        raise ValueError(f"2026 execution code inputs or stored ledgers changed under {folder}")


def run_stock(symbol, train):
    history, training, sessions, decisions, info = prepare(symbol)
    print(f"{symbol}: {info['training_decisions']} training actions, rewards through "
          f"{info['training_reward_through']}; {len(sessions)} execution sessions, "
          f"{len(TAGS)*len(SEEDS)} policies", flush=True)
    if not train:
        return
    dest = FORWARD_RUNS / symbol / "2026"
    if dest.exists():
        check_completed(dest, info)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "result"
        fit_accounts(work, history, training, sessions, decisions)
        write_json(work / "completed.json", {"inputs": info, "output_sha256": output_hashes(work)})
        try:
            work.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            check_completed(dest, info)
            if output_hashes(dest) != output_hashes(work):
                raise ValueError("Concurrent runs produced different results")
    print(f"{symbol}: verified completed accounts under {dest}", flush=True)


def main(argv=None):
    import sklearn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", choices=SYMBOLS)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args(argv)
    if sklearn.__version__ != "1.7.2":
        raise ValueError("Use frozen scikit-learn 1.7.2")
    verify(json.loads(MANIFEST.read_text(encoding="utf-8")))
    forward_market.restore()
    for symbol in (args.symbol,) if args.symbol else SYMBOLS:
        run_stock(symbol, args.train)


if __name__ == "__main__":
    main()
