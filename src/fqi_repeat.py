"""Compare two independent development FQI runs without extracting or changing their archives."""
import argparse
from collections import Counter
import csv
from datetime import date
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import product
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys
import tarfile


ROOT = "data/local/server-runs/contract-sources-v1/fqi-daily/paired-observed"
SYMBOLS = ("005930", "000660", "035420")
YEARS = (2022, 2023, 2024)
CONDITIONS = ("market", "contracts", "contracts-earnings", "union-contracts", "union-contracts-earnings")
SEEDS = (11, 23, 37, 53, 71)
AGGREGATES = ("research/development_fqi.csv", "research/development_fqi_sources.csv", "research/fqi_timing.csv")
LEDGER = ("day", "decision_day", "prior_shares", "target", "terminal", "order", "reference_open", "filled_qty",
          "fill_price", "fee", "sell_tax", "slippage_cost", "shares", "cash", "mark", "receivable", "paid_dividend",
          "pending_rights", "booked_equity", "equity", "locked_days", "score", "q_cash", "q_long")
Q_FIELDS = {"q_cash", "q_long"}
ACTION_FIELDS = {"target"}
EXECUTION_FIELDS = {"order", "filled_qty", "fill_price", "shares"}
CALENDARS = {
    2022: ("2021-12-30", "2022-01-03", "2022-12-29", 246),
    2023: ("2022-12-29", "2023-01-02", "2023-12-28", 245),
    2024: ("2023-12-28", "2024-01-02", "2024-12-30", 244),
}


def expected_files():
    names = set(AGGREGATES)
    for symbol, year in product(SYMBOLS, YEARS):
        location = f"{ROOT}/{symbol}/{year}"
        for tag, seed, basename in product(CONDITIONS, SEEDS, ("ledger.csv", "summary.json")):
            names.add(f"{location}/{tag}/fqi-{seed}/{basename}")
        for group, seed in product(("contracts-only", "with-earnings"), SEEDS):
            names.add(f"{location}/source-comparison/{group}/fqi-{seed}/daily.csv")
        names.update(f"{location}/source-comparison/{base}" for base in ("fqi.csv", "fqi-seeds.csv"))
    return names


def snapshot(path):
    required = expected_files()
    log_names = {"remote.log", "repeat.log"}
    if path.is_dir():
        files = {p.relative_to(path).as_posix(): p.read_bytes() for p in (path / ROOT).rglob("*") if p.is_file()}
        for name in AGGREGATES:
            if (path / name).is_file():
                files[name] = (path / name).read_bytes()
        logs = {n:(path / n).read_bytes() for n in log_names if (path / n).is_file()}
    else:
        files = {}
        logs = {}
        with tarfile.open(path, "r|*") as archive:
            for item in archive:
                if not item.isfile():
                    continue
                name = str(PurePosixPath(item.name))
                if name in log_names:
                    if name in logs:
                        raise ValueError(f"Duplicate log member: {name}")
                    logs[name] = archive.extractfile(item).read()
                    continue
                if name not in required and not name.startswith(ROOT + "/"):
                    continue
                if name in files:
                    raise ValueError(f"Duplicate archive member: {name}")
                files[name] = archive.extractfile(item).read()
    missing = sorted(required - files.keys())
    extra = sorted(files.keys() - required)
    if missing or extra:
        raise ValueError(f"{path.name}: incomplete or unexpected files: missing={missing}, extra={extra}")
    return files, log_evidence(path,logs)


def log_evidence(path, logs):
    evidence = {"container_type":"directory" if path.is_dir() else "archive", "archive_sha256":None,
                "logs":{}, "recorded_training_environment":None, "logged_verified_input_count":None}
    if not path.is_dir():
        evidence["archive_sha256"] = sha256(path.read_bytes()).hexdigest()
    for name, data in sorted(logs.items()):
        text = data.decode("utf-8")
        evidence["logs"][name] = sha256(data).hexdigest()
        hit = re.search(r"^Verified (\d+) input SHA-256 values\.$",text,re.M)
        if hit:
            evidence["logged_verified_input_count"] = int(hit[1])
        # The repeat runner printed sys.version, platform.platform(), then numpy, scipy, sklearn.
        env = re.search(r"^(\d+\.\d+\.\d+) \([^\n]+\) \[([^\]]+)\] (Linux-\S+) "
                        r"(\d+\.\d+\.\d+) (\d+\.\d+\.\d+) (\d+\.\d+\.\d+)$",text,re.M)
        if env:
            evidence["recorded_training_environment"] = dict(zip(
                ("python","python_compiler","platform","numpy","scipy","scikit_learn"),
                (v.strip() for v in env.groups())))
    return evidence


def parse_ledger(content, account):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    if tuple(reader.fieldnames or ()) != LEDGER:
        raise ValueError(f"{account}: unexpected ledger schema")
    rows = list(reader)
    previous, first, last, count = CALENDARS[account[1]]
    if len(rows) != count or rows[0]["day"] != first or rows[-1]["day"] != last:
        raise ValueError(f"{account}: incomplete calendar")
    for index, r in enumerate(rows):
        day = r["day"]
        if (None in r or None in r.values() or r["decision_day"] != previous or previous >= day
                or date.fromisoformat(day).year != account[1] or r["score"] != ""
                or r["terminal"] != str(index == count - 1) or r["target"] not in ("True", "False")
                or any(not math.isfinite(float(r[k])) for k in Q_FIELDS)):
            raise ValueError(f"{account}: invalid ledger on {day}")
        previous = day
    return rows


def audit_digest(hashes):
    data = "".join(f"{name}\t{hashes[name]}\n" for name in sorted(hashes))
    return sha256(data.encode()).hexdigest()


def compare_ledgers(left, right, account):
    fields = Counter()
    changed_days = Counter()
    first = {}
    calendar = [(r["day"], r["decision_day"]) for r in left]
    if calendar != [(r["day"], r["decision_day"]) for r in right]:
        raise ValueError(f"{account}: execution/decision date sequences differ")
    for lrow, rrow in zip(left, right, strict=True):
        changed = {k for k in LEDGER if lrow[k] != rrow[k]}
        fields.update(changed)
        for label, relevant in (("ledger", changed), ("q", changed & Q_FIELDS),
                                ("target", changed & ACTION_FIELDS), ("execution", changed & EXECUTION_FIELDS),
                                ("booked_equity", changed & {"booked_equity"})):
            if relevant:
                changed_days[label] += 1
            if relevant and label not in first:
                first[label] = {
                    "day": lrow["day"], "decision_day": lrow["decision_day"],
                    "field_differences": {k: [lrow[k], rrow[k]] for k in sorted(relevant)},
                    "first_run": {k:lrow[k] for k in ("prior_shares","q_cash","q_long","target","order","shares")},
                    "repeat_run": {k:rrow[k] for k in ("prior_shares","q_cash","q_long","target","order","shares")},
                }
    return fields, first, changed_days


def compare(left_path, right_path):
    left, first_run = snapshot(left_path)
    right, repeat_run = snapshot(right_path)
    hashes = [{k:sha256(v).hexdigest() for k,v in files.items()} for files in (left, right)]
    diff = sorted(k for k in left if left[k] != right[k])
    accounts = []
    totals = Counter()
    day_totals = Counter()
    field_totals = Counter()
    earliest = {}
    calendars = {}
    rows_checked = 0
    for account in product(sorted(SYMBOLS), YEARS, CONDITIONS, SEEDS):
        symbol, year, tag, seed = account
        name = f"{ROOT}/{symbol}/{year}/{tag}/fqi-{seed}/ledger.csv"
        a, b = (parse_ledger(run[name], account) for run in (left, right))
        days = tuple(r["day"] for r in a)
        if calendars.setdefault(year, days) != days:
            raise ValueError(f"{account}: calendar differs across accounts")
        rows_checked += len(a)
        fields, first, changed_days = compare_ledgers(a,b,account)
        day_totals.update(changed_days)
        if first:
            field_totals.update(fields)
            totals.update(first.keys())
            key = dict(symbol=symbol,year=year,condition=tag,seed=seed)
            accounts.append({**key, "changed_cells_by_field":dict(fields), "first_difference":first})
            for kind, item in first.items():
                if kind not in earliest or item["day"] < earliest[kind]["day"]:
                    earliest[kind] = {**key, **item}
    dimensions = ("ledger","q","target","execution","booked_equity")
    return dict(first_run=first_run, repeat_run=repeat_run, files_checked=len(left),
                accounts_checked=len(SYMBOLS)*len(YEARS)*len(CONDITIONS)*len(SEEDS), account_days_checked=rows_checked,
                aggregate_sha256={n:[h[n] for h in hashes] for n in AGGREGATES},
                content_manifest_sha256=[audit_digest(h) for h in hashes],
                byte_identical=not diff, differing_files=diff,
                accounts_with_difference={k:totals[k] for k in dimensions},
                account_days_with_difference={k:day_totals[k] for k in dimensions},
                changed_cells_by_field=dict(sorted(field_totals.items())), earliest_difference=earliest,
                divergent_accounts=accounts)


def runtime():
    packages = {}
    for name in ("scikit-learn","numpy","scipy","joblib","threadpoolctl"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), interpreter=platform.python_implementation(),
                python_compiler=platform.python_compiler(), system=platform.system(), release=platform.release(),
                architecture=platform.machine(), cpu_count=os.cpu_count(), packages=packages,
                thread_settings={k:os.environ.get(k) for k in (
                    "OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
                    "PYTHONHASHSEED")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("runtime", help="Print evidence of the currently invoked interpreter and environment")
    cmd = commands.add_parser("compare", help="Compare two complete run checkout directories or tar archives")
    cmd.add_argument("first", type=Path)
    cmd.add_argument("repeat", type=Path)
    cmd.add_argument("--output", type=Path, help="Write JSON to a NEW report file instead of stdout")
    cmd.add_argument("--verify-inputs", type=Path, metavar="PROJECT_ROOT",
                     help="Also hash the independent audit checkout against its published input manifest")
    args = parser.parse_args()
    if args.action == "runtime":
        print(json.dumps(runtime(), indent=2))
        return 0
    result = compare(args.first, args.repeat)
    if args.verify_inputs:
        manifest = "docs/input-fingerprints.json"
        entries = json.loads((args.verify_inputs / manifest).read_text(encoding="utf-8"))
        for name, expected in entries.items():
            if sha256((args.verify_inputs / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Input in audit checkout differs from published manifest: {name}")
        result["audit_checkout_inputs"] = dict(manifest=manifest, verified=len(entries),
                                               sorted_input_manifest_sha256=audit_digest(entries))
    report = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        with args.output.open("x",encoding="utf-8",newline="\n") as stream:
            stream.write(report)
    else:
        sys.stdout.write(report)
    return 0 if result["byte_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
