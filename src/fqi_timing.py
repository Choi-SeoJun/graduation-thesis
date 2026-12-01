"""Apply the exposure-matched timing diagnostic to each frozen market-only FQI policy."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from hashlib import sha256
from itertools import product

from src.execution import run_account
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.report import read
from src.rights import load_sessions
from src.server_train import RESULTS, SEEDS, YEARS, greedy
from src.timing_benchmark import SEED, matched_schedules


def benchmark_ledger(symbol, year, seed, sessions, path):
    recorded = read(path)
    if [r["day"] for r in recorded] != [s.day.isoformat() for s in sessions]:
        raise ValueError(f"FQI calendar mismatch in {path}")
    q = {s.previous_session: (float(r["q_cash"]), float(r["q_long"]))
         for s, r in zip(sessions, recorded, strict=True)}
    observed = run_account(sessions, lambda day, held: greedy(q[day], held))
    for entry, archived in zip(observed, recorded, strict=True):
        for field in fields(entry):
            value = getattr(entry, field.name)
            if ("" if value is None else str(value)) != archived[field.name]:
                raise ValueError(f"FQI {field.name} mismatch on {entry.day} in {path}")
    metrics = matched_schedules(sessions, observed, f"{SEED}:fqi:{symbol}:{year}:{seed}")
    return {"symbol": symbol, "validation_year": year, "condition": "market", "policy_seed": seed,
            "reference_ledger_sha256": sha256(path.read_bytes()).hexdigest(), **metrics}


def evaluate(task):
    symbol, year, seed = task
    path = RESULTS / "fqi-daily/paired-observed" / symbol / str(year) / "market" / f"fqi-{seed}" / "ledger.csv"
    sessions = [s for s in load_sessions(symbol) if s.day.year == year]
    return benchmark_ledger(symbol, year, seed, sessions, path)


def main():
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(evaluate, product(SYMBOLS, YEARS, SEEDS)))
    write_csv(ROOT / "research/fqi_timing.csv", list(rows[0]), rows)
    print(f"{len(rows)} policy accounts, {sum(r['draws'] for r in rows):,} exposure-matched schedules")


if __name__ == "__main__":
    main()
