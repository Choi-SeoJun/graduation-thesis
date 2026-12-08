"""Explain realized FQI decisions for the original seed set in the Windows rerun.

Run python -m src.explain_fqi --workers 3 after src.robust_seeds --train.
The separate NAVER counterfactual is retained only if both scores match the
Ubuntu archive for every realized state. No terminal liquidation is treated
as a learned exit. Contributions are in discounted log-reward units.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.fqi_divergence import CASE, decimal_log
from src.market_data import FEATURES
from src.news_schema import CONDITIONS
from src.report import read
from src.robust_bootstrap import ledger_paths
from src.robust_seeds import account, fold
from src.server_train import SEEDS, exploration, fit_action_values, greedy, values
from src.tree_attribution import tree_shap

INPUTS = (*FEATURES, *CONDITIONS["market"])
NAMES = (*FEATURES, "prior_holding")


def explain(key):
    import numpy as np

    symbol, year, seed, version = key
    history, training, sessions, decisions = fold(symbol, year)
    if version == "windows":
        ledger = read(account(symbol, year, seed) / "ledger.csv")
        transitions = exploration(history, training, seed, price_only=year == 2026)
    else:
        if (symbol, year, seed) != CASE or version != "decimal_case":
            raise ValueError(key)
        ledger = read(ledger_paths(symbol, year)[f"fqi-{seed}"])
        transitions = exploration(history, training, seed, price_only=True, reward_log=decimal_log)
    forests = fit_action_values(history, training, transitions, INPUTS, seed)
    states = []
    for session, decision, entry in zip(sessions, decisions, ledger, strict=True):
        if str(session.day) != entry["day"] or decision["date"] != entry["decision_day"]:
            raise ValueError("Misaligned FQI decision")
        states.append((*values(decision, INPUTS), int(int(entry["prior_shares"]) > 0)))
    qs = np.column_stack([model.predict(states) for model in forests])
    archived = np.array([[float(a["q_cash"]), float(a["q_long"])] for a in ledger])
    if not np.array_equal(qs, archived):
        raise ValueError(f"{key} refit differs from archived scores. Check the training environment.")
    (b0, p0), (b1, p1) = [tree_shap(forest, states) for forest in forests]
    phi, base = p1 - p0, b1 - b0
    errors = abs(base + phi.sum(axis=1) - (qs[:, 1] - qs[:, 0]))
    if not np.isfinite(errors).all() or max(errors) > 1e-12 or np.any(phi[:, len(FEATURES):-1]):
        raise ValueError(f"Invalid decomposition for {key}")
    rows = []
    for a, state, q, parts in zip(ledger, states, qs, phi, strict=True):
        if a["terminal"] == "True":
            continue
        holding = bool(state[-1])
        target = greedy(q, holding)
        expected = "hold" if target == holding else "buy" if target else "sell"
        if expected != a["order"] or target != (int(a["shares"]) > 0):
            raise ValueError(f"Order mismatch in {key} on {a['day']}")
        rows.append(dict(symbol=symbol, validation_year=year, seed=seed, version=version,
                         decision_day=a["decision_day"], day=a["day"], order=expected,
                         prior_holding=state[-1], q_cash=q[0], q_long=q[1], gap=q[1]-q[0],
                         base_gap=base, **{f"phi_{k}": v for k, v in
                                          zip(NAMES, (*parts[:len(FEATURES)], parts[-1]), strict=True)}))
    return rows, dict(symbol=symbol, validation_year=year, seed=seed, version=version,
                      verified_q_pairs=len(ledger), verified_decisions=len(rows),
                      fills=sum(a["order"] != "hold" for a in rows), max_abs_residual=max(errors))


def summarize(rows):
    for symbol in SYMBOLS:
        for year in (2025, 2026, "pooled"):
            for order in ("buy", "sell", "both"):
                group = [r for r in rows if r["symbol"] == symbol and r["version"] == "windows"
                         and (year == "pooled" or r["validation_year"] == year)
                         and r["order"] != "hold" and (order == "both" or r["order"] == order)]
                for name in NAMES:
                    parts = [r[f"phi_{name}"] for r in group]
                    yield dict(symbol=symbol, validation_year=year, order=order, fills=len(group),
                               feature=name, mean_abs_phi=mean(map(abs, parts)) if parts else "",
                               mean_phi=mean(parts) if parts else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    tasks = [(s, y, k, "windows") for s in SYMBOLS for y in (2025, 2026) for k in SEEDS]
    tasks.insert(0, (*CASE, "decimal_case"))
    rows, audits = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group, audit in pool.map(explain, tasks):
            rows.extend(group)
            audits.append(audit)
            print(len(audits), "/", len(tasks), flush=True)
    for suffix, data in [("", rows), ("_audit", audits), ("_summary", list(summarize(rows)))]:
        write_csv(ROOT / f"research/fqi_explanations{suffix}.csv", list(data[0]), data)


if __name__ == "__main__":
    main()
