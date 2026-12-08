"""Compare the archived Ubuntu and Windows market FQI accounts.

Run python -m src.fqi_divergence --workers 4 in the original Windows environment.
The log experiment refits both versions locally. The decimal calculation is a
counterfactual and is not a claim about the algorithm used by the Ubuntu libm.
No archived score, order, training input or published return is overwritten.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from decimal import Decimal, localcontext
from hashlib import sha256
import json
from math import isclose, ulp
import os

from src.execution import run_account
from src.fetch_market import write_csv
from src.forward_fqi_report import checked_replay
from src.fqi_repeat import runtime
from src.market_data import FEATURES
from src.news_schema import CONDITIONS
from src.report import read
from src.robust_bootstrap import FUND, ledger_paths
from src.robust_seeds import PUBLIC, WORK, account, fold, references
from src.server_train import exploration, fit_action_values, greedy, q_scores, values


CASE = ("035420", 2026, 23)
COLUMNS = (*FEATURES, *CONDITIONS["market"])


def decimal_log(ratio):
    """Keep the original binary64 equity ratio. Change only the logarithm."""
    with localcontext(prec=28):
        return float(Decimal.from_float(ratio).ln())


def holding(row):
    return bool(int(row["prior_shares"]))


def pair(row):
    return float(row["q_cash"]), float(row["q_long"])


def compare(ubuntu, windows):
    """Compare Q and policy only where both observed the same binary holding.

    Orders, fills and equity follow each policy's own entire path. The terminal
    Q pair and greedy target are recorded even though liquidation overrides it.
    """
    matched, q_diff, flips, orders, qty, equity = [], [], [], [], [], []
    for a, b in zip(ubuntu, windows, strict=True):
        if (a["day"], a["decision_day"]) != (b["day"], b["decision_day"]):
            raise ValueError("Account calendars differ")
        if holding(a) == holding(b):
            matched.append((a, b))
            if pair(a) != pair(b):
                q_diff.append((a, b))
            if greedy(pair(a), holding(a)) != greedy(pair(b), holding(b)):
                flips.append((a, b))
        if a["order"] != b["order"]:
            orders.append((a, b))
        if int(a["filled_qty"]) != int(b["filled_qty"]):
            qty.append(a["day"])
        if Decimal(a["booked_equity"]) != Decimal(b["booked_equity"]):
            equity.append(a["day"])
    result = dict(sessions=len(ubuntu), same_state_days=len(matched), q_diff_days=len(q_diff),
                  greedy_diff_days=len(flips), order_diff_days=len(orders), fill_qty_diff_days=len(qty),
                  equity_diff_days=len(equity))
    for event, rows in (("first_q", q_diff), ("first_greedy", flips)):
        result[f"{event}_decision"] = rows[0][0]["decision_day"] if rows else None
        result[f"{event}_held"] = holding(rows[0][0]) if rows else None
        for i, name in enumerate(("ubuntu", "windows")):
            q = pair(rows[0][i]) if rows else None
            result[f"{event}_{name}_cash"] = q[0] if q else None
            result[f"{event}_{name}_long"] = q[1] if q else None
            result[f"{event}_{name}_gap"] = q[1] - q[0] if q else None
    result["first_order_day"] = orders[0][0]["day"] if orders else None
    for i, name in enumerate(("ubuntu", "windows")):
        result[f"first_order_{name}"] = orders[0][i]["order"] if orders else None
        result[f"first_order_{name}_qty"] = int(orders[0][i]["filled_qty"]) if orders else None
        result[f"{name}_return_pct"] = 100 * (Decimal((ubuntu, windows)[i][-1]["booked_equity"]) / FUND - 1)
    result["first_equity_diff_day"] = equity[0] if equity else None
    result["windows_minus_ubuntu_pp"] = result["windows_return_pct"] - result["ubuntu_return_pct"]
    return result


def q_errors(scores, reference):
    """Evaluate the refit at each archived state, even after order paths diverge."""
    errors = [abs(x - y) for row in reference
              for x, y in zip(scores[date.fromisoformat(row["decision_day"]), holding(row)], pair(row), strict=True)]
    return sum(d != 0 for d in errors), max(errors)


def identity(key):
    return dict(symbol=key[0], validation_year=key[1], seed=key[2])


def split_changes(native, decimal):
    """First different preorder node for each changed tree, zero-based."""
    changes = []
    for tree, (a, b) in enumerate(zip(native, decimal, strict=True)):
        # A different node count implies an earlier leaf/branch difference.
        for node, (x, y) in enumerate(zip(zip(a.feature, a.threshold), zip(b.feature, b.threshold))):
            if x != y:
                changes.append((tree, node))
                break
    return changes


def trace_case():
    """Track the two local fits on both holdings at every evaluation close."""
    history, training, _, decisions = fold(*CASE[:2])
    states = [(*values(r, COLUMNS), held) for r in decisions for held in (0, 1)]
    names = (*COLUMNS, "holding")

    def trace(**options):
        snapshots = {}

        def save(iteration, models):
            for action, model in zip(("cash", "long"), models, strict=True):
                snapshots[iteration, action] = model.predict(states), [t.tree_ for t in model.estimators_]

        transitions = exploration(history, training, CASE[2], price_only=True, **options)
        fit_action_values(history, training, transitions, COLUMNS, CASE[2], on_iteration=save)
        return snapshots

    native, decimal = trace(), trace(reward_log=decimal_log)
    rows = []
    for key, (p, left) in native.items():
        q, right = decimal[key]
        changes = split_changes(left, right)
        tree, node = changes[0] if changes else (None, None)
        row = dict(**identity(CASE), iteration=key[0], action=key[1], trees=len(left),
                   trees_with_changed_splits=len(changes), evaluation_states=len(states),
                   q_cells_different=int((p != q).sum()), max_abs_q_diff=max(abs(p - q)),
                   first_tree_index=tree, first_node_index=node,
                   first_node_samples=int(left[tree].n_node_samples[node]) if changes else None)
        for name, trees in (("native", left), ("decimal", right)):
            feature = trees[tree].feature[node] if changes else None
            row[f"{name}_feature"] = None if not changes else "leaf" if feature < 0 else names[feature]
            row[f"{name}_threshold"] = trees[tree].threshold[node] if changes and feature >= 0 else None
        rows.append(row)
    return rows


def evaluate(job):
    key, digest, published = job
    symbol, year, seed = key
    history, training, sessions, decisions = fold(symbol, year)
    paths = ledger_paths(symbol, year)[f"fqi-{seed}"], account(*key) / "ledger.csv"
    if sha256(paths[0].read_bytes()).hexdigest() != digest:
        raise ValueError(f"Ubuntu reference hash mismatch for {key}")
    for path in paths:
        checked_replay(path, sessions, "fqi")
    ubuntu, windows = map(read, paths)
    summary = {**identity(key), **compare(ubuntu, windows)}
    for name, field in (("ubuntu", "ubuntu_return_pct"), ("windows", "rerun_return_pct")):
        if not isclose(summary[f"{name}_return_pct"], float(published[field]), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{name} archive return mismatch for {key}")

    native = exploration(history, training, seed, price_only=year == 2026)
    decimal = exploration(history, training, seed, price_only=year == 2026, reward_log=decimal_log)
    changed = [i for i, (a, b) in enumerate(zip(native, decimal, strict=True)) if a.reward != b.reward]
    diffs = [abs(native[i].reward - decimal[i].reward) for i in changed]
    experiment = dict(**identity(key), transitions=len(native), changed_rewards=len(changed),
                      max_abs_reward_change=max(diffs, default=0))

    def fit(transitions):
        scores = q_scores(history, training, transitions, decisions, COLUMNS, seed)
        ledger = run_account(sessions, lambda d, h: greedy(scores[d, h], h))
        return scores, ledger

    def against_ubuntu(scores, ledger):
        cells, largest = q_errors(scores, ubuntu)
        return dict(ubuntu_q_cells_different=cells, max_abs_ubuntu_q_diff=largest,
                    ubuntu_order_days_different=sum(e.order != r["order"] for e, r in zip(ledger, ubuntu, strict=True)),
                    refit_return_pct=100 * (ledger[-1].booked_equity / FUND - 1))

    scores, ledger = fit(native)
    if q_errors(scores, windows)[0] or ledger[-1].booked_equity != Decimal(windows[-1]["booked_equity"]):
        raise ValueError(f"Native refit does not reproduce the archived Windows account for {key}")
    experiment["native_windows_q_cells_different"] = 0
    refit = fit(decimal) if changed else (scores, ledger)
    experiment.update(against_ubuntu(*refit))
    singles = []
    if key == CASE:
        for i in changed:
            variant = native.copy()
            variant[i] = decimal[i]
            old, new = native[i].reward, decimal[i].reward
            singles.append(dict(**identity(key), training_day=history[native[i].start].day,
                                native_reward=old, decimal_reward=new, delta_ulp=(new-old)/ulp(old),
                                **against_ubuntu(*fit(variant))))
    return summary, experiment, singles


def jobs():
    digests = {(r["symbol"], int(r["validation_year"]), int(r["policy_seed"])): r["reference_ledger_sha256"]
               for table in ("fqi_timing", "holdout_fqi_timing", "forward_2026_fqi_timing")
               for r in read(PUBLIC / f"{table}.csv") if r["condition"] == "market"}
    rows = read(PUBLIC / "robust_seeds_comparison.csv")
    published = {(r["symbol"], int(r["validation_year"]), int(r["seed"])): r for r in rows}
    if set(digests) != set(references()) or set(published) != set(digests) or len(rows) != len(published):
        raise ValueError("Expected all 75 published market pairs")
    return [(key, digests[key], published[key]) for key in sorted(digests)]


def main(workers):
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    saved = json.loads((WORK / "runtime.json").read_text(encoding="utf-8"))
    current = runtime()
    if saved["system"] != "Windows" or any(
            saved[k] != current[k] for k in ("system", "python", "python_compiler", "packages")):
        raise ValueError("Run the log diagnostic in the archived Windows training environment")
    comparisons, experiments, singles = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for summary, experiment, cases in pool.map(evaluate, jobs(), chunksize=5):
            comparisons.append(summary)
            experiments.append(experiment)
            singles.extend(cases)
            if len(comparisons) % 15 == 0:
                print(f"Compared and refitted {len(comparisons)} accounts", flush=True)
    for suffix, rows in (("", comparisons), ("_log", experiments), ("_single", singles), ("_trace", trace_case())):
        write_csv(PUBLIC / f"fqi_divergence{suffix}.csv", list(rows[0]), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
