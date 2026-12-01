"""Conditional timing benchmark for the archived market-only logistic development accounts."""
import hashlib
import random
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, fields
from itertools import groupby, pairwise
from math import comb, isclose
from statistics import quantiles

from src.execution import run_account
from src.fetch_market import ROOT, SYMBOLS, write_csv
from src.report import read
from src.rights import load_sessions
from src.server_train import RESULTS, YEARS, threshold

DRAWS = 2000
SEED = 20261201


@dataclass(frozen=True)
class HoldingSpells:
    """Positions after each open, excluding the final compulsory flat position."""
    days: int
    lengths: tuple
    first_long: bool
    last_long: bool

    @classmethod
    def from_positions(cls, positions):
        if not positions:
            raise ValueError("At least one eligible holding session is required")
        lengths = tuple(sum(group) for held, group in groupby(positions) if held)
        return cls(len(positions), lengths, positions[0], positions[-1])

    def placements(self):
        """Uniformly extend mandatory cash gaps with a weak composition."""
        if not self.lengths:
            return [self.days], (), 0
        gaps = [int(not self.first_long), *([1] * (len(self.lengths) - 1)), int(not self.last_long)]
        # Zero edge gaps are fixed so first-open entry and compulsory sale flags match.
        variable = tuple(i for i, gap in enumerate(gaps) if gap)
        spare = self.days - sum(self.lengths) - sum(gaps)
        if spare < 0 or (spare and not variable):
            raise ValueError("Inconsistent spell lengths and boundary states")
        return gaps, variable, spare

    def possible_schedules(self):
        _, variable, spare = self.placements()
        return comb(spare + len(variable) - 1, len(variable) - 1) if variable else 1

    def sample(self, rng):
        gaps, variable, spare = self.placements()
        if variable:
            end = spare + len(variable) - 1
            cuts = sorted(rng.sample(range(end), len(variable) - 1))
            for i, (left, right) in zip(variable, pairwise([-1, *cuts, end]), strict=True):
                gaps[i] += right - left - 1
        positions = [False] * gaps[0]
        for length, gap in zip(self.lengths, gaps[1:], strict=True):
            positions.extend([True] * length)
            positions.extend([False] * gap)
        return positions


def performance(ledger):
    peak = 10_000_000.
    drawdown = 0.
    for entry in ledger:
        equity = float(entry.booked_equity)
        peak = max(peak, equity)
        drawdown = max(drawdown, 1 - equity / peak)
    return 100 * (float(ledger[-1].booked_equity) / 10_000_000 - 1), 100 * drawdown


def distribution(observed, draws, lower_is_better=False):
    ordered = sorted(draws)
    cutoffs = quantiles(ordered, n=100, method="inclusive")
    low, high = bisect_left(ordered, observed), bisect_right(ordered, observed)
    rank = 100 * (low + (high - low) / 2) / len(draws)
    return {
        "observed_pct": observed, "p05_pct": cutoffs[4], "median_pct": cutoffs[49],
        "p95_pct": cutoffs[94], "observed_minus_median_pp": observed - cutoffs[49],
        "favorable_percentile": 100 - rank if lower_is_better else rank,
        "ties": high - low,
    }


def reproduce_reference(sessions, path, published):
    archive = read(path)
    if [str(s.day) for s in sessions] != [r["day"] for r in archive] or len(sessions) != int(published["forecast_days"]) + 5:
        raise ValueError(f"Reference calendar mismatch for {path}")
    scores = {s.previous_session: float(r["score"]) for s, r in zip(sessions, archive, strict=True)}
    observed = run_account(sessions, lambda d, holding: threshold(scores[d], holding))
    for e, original in zip(observed, archive, strict=True):
        for field in fields(e):
            value = getattr(e, field.name)
            if ("" if value is None else str(value)) != original[field.name]:
                raise ValueError(f"Original {field.name} not reproduced at {e.day} in {path}")
    ret, drawdown = performance(observed)
    for key, value in (("booked_return_pct", ret), ("booked_max_drawdown_pct", drawdown),
                       ("trades", sum(e.filled_qty > 0 for e in observed)),
                       ("holding_sessions", sum(e.shares > 0 for e in observed)),
                       ("pending_rights", observed[-1].pending_rights)):
        if not isclose(value, float(published[key]), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"Published {key} not reproduced for {path}")
    return observed


def matched_schedules(sessions, original, rng_key):
    """Compare one verified policy ledger to calendars with its own exposure pattern."""
    if original[-1].shares or not original[-1].terminal:
        raise ValueError("Reference must liquidate at the final open")
    spells = HoldingSpells.from_positions([e.shares > 0 for e in original[:-1]])
    n_fills = sum(e.filled_qty > 0 for e in original)
    rng = random.Random(rng_key)
    returns, drawdowns = [], []
    unresolved = 0
    decisions = [s.previous_session for s in sessions[:-1]]
    for _ in range(DRAWS):
        positions = spells.sample(rng)
        targets = dict(zip(decisions, positions, strict=True))
        ledger = run_account(sessions, targets)
        if [e.shares > 0 for e in ledger] != positions + [False] or sum(e.filled_qty > 0 for e in ledger) != n_fills:
            raise ValueError(f"Realized comparator exposure or fills disagree for {rng_key}")
        ret, drawdown = performance(ledger)
        returns.append(ret)
        drawdowns.append(drawdown)
        unresolved += ledger[-1].pending_rights > 0
    actual_return, actual_drawdown = performance(original)
    return {
        "first_open": sessions[0].day, "terminal_open": sessions[-1].day,
        "sessions": len(sessions), "holding_sessions": sum(spells.lengths), "fills": n_fills,
        "long_spell_lengths": "|".join(map(str, spells.lengths)), "first_open_long": int(spells.first_long),
        "terminal_forced_sale": int(spells.last_long), "possible_schedules": spells.possible_schedules(),
        "draws": DRAWS, "rng_seed": rng_key,
        "observed_pending_rights": original[-1].pending_rights, "draws_with_pending_rights": unresolved,
        **{f"return_{k}": v for k, v in distribution(actual_return, returns).items()},
        **{f"drawdown_{k}": v for k, v in distribution(actual_drawdown, drawdowns, lower_is_better=True).items()},
    }


def benchmark(sessions, symbol, year, published):
    path = RESULTS / "paired-observed/h5" / symbol / str(year) / "market/logistic/ledger.csv"
    original = reproduce_reference(sessions, path, published)
    metrics = matched_schedules(sessions, original, f"{SEED}:{symbol}:{year}")
    # Preserve the published column order for the original supervised study.
    extra = {"reference_ledger_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "buy_hold_return_pct": published["buy_hold_return_pct"],
             "buy_hold_max_drawdown_pct": published["buy_hold_max_drawdown_pct"]}
    row = {"symbol": symbol, "validation_year": year, "model": "logistic", "condition": "market", "horizon": 5}
    for key, value in metrics.items():
        row[key] = value
        if key == "rng_seed":
            row.update(extra)
    return row


def run_stock(symbol):
    sessions = load_sessions(symbol)
    reference = [r for r in read(ROOT / "research/development_validation.csv")
                 if (r["symbol"], r["condition"], r["model"]) == (symbol, "market", "logistic")]
    if sorted(int(r["validation_year"]) for r in reference) != list(YEARS):
        raise ValueError(f"Missing or duplicate published reference for {symbol}")
    rows = []
    for row in sorted(reference, key=lambda r: r["validation_year"]):
        year = int(row["validation_year"])
        rows.append(benchmark([s for s in sessions if s.day.year == year], symbol, year, row))
    return rows


def main():
    with ProcessPoolExecutor(max_workers=len(SYMBOLS)) as pool:
        rows = [row for stock in pool.map(run_stock, SYMBOLS) for row in stock]
    write_csv(ROOT / "research/timing_benchmark.csv", list(rows[0]), rows)
    print(f"Verified {len(rows)} original accounts and evaluated {len(rows) * DRAWS:,} matched accounts.")


if __name__ == "__main__":
    main()
