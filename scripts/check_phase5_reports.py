"""Check the aggregate release and quantify score changes that do not change predictions."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
WIDTHS = {"T3": 4, "T5": 2, "T6": 2, "T7": 0, "T8": 3, "T9": 3,
          "T10": 3, "F2": 2, "F3": 3}


def read(path):
    return json.loads(path.read_bytes())


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Hash mismatch {path.name}")


def grade(literal, measured, table):
    # Integer distance in last-place units, after removing float noise.
    width = WIDTHS[table]
    paper = Decimal(literal)
    observed = Decimal(str(round(measured, 12)))
    unit = Decimal(10) ** max(width, -paper.as_tuple().exponent)
    rounded = (observed * unit).to_integral_value(rounding=ROUND_HALF_UP) == paper * unit
    literal_match = observed.quantize(paper, rounding=ROUND_HALF_UP) == paper
    delta = abs(measured - float(paper))
    if delta < 1e-12:
        status = "exact"
    elif rounded:
        status = "rounded"
    elif table not in {"T6", "T7", "T10"} and delta <= .01 + 1e-12:
        status = "approximate"
    else:
        status = "mismatch"
    return status, literal_match


def check_runs(runs):
    """Check each group against the manifest, including empty versus numeric seeds."""
    with (ROOT / "configs/experiment_manifest.csv").open(encoding="utf-8") as f:
        plan = list(csv.DictReader(f))
    grid = {r["id"]: r for r in plan}
    if len(plan) != 357 or len(grid) != 357:
        raise ValueError("Invalid primary manifest")
    corrected = {key for key, r in grid.items() if r["dataset"] in {"1", "2", "6"}
                 and r["model"] in {"RF", "AdaB", "NB"} and r["setting"] in {"70", "10"}
                 and r["protocol"] != "screen"}
    repeat = {key for key, r in grid.items() if r["dataset"] == "1" and (
        (r["setting"] == "10" and r["model"] in {"RF", "GB", "AdaB", "DT", "XGB"})
        or (r["model"] == "SVM" and (r["protocol"], r["setting"]) in
            {("cv", "10"), ("holdout", "70")}))}
    expected = {"A": set(grid), "B": set(grid), "corrected": corrected,
                "repeat101": repeat, "repeat202": repeat, "repeat303": repeat}
    if {(r["group"], r["id"]) for r in runs} != {
            (g, key) for g, keys in expected.items() for key in keys}:
        raise ValueError("Unexpected study group or experiment ID")
    for row in runs:
        for field, value in grid[row["id"]].items():
            actual = row[field]
            if field.endswith("_seed") and value and actual:
                if Decimal(value) == Decimal(actual):
                    continue
            if value != actual:
                raise ValueError(f"Manifest mismatch {row['id']} {field}")


def location(source, metric):
    """Map protocol and metric to the printed location independently of the exporter."""
    protocol = source["protocol"]
    if protocol == "screen" and metric == "error":
        return "T3", 4, "fraction"
    if protocol in {"cv", "holdout"}:
        if metric == "accuracy":
            return ("F2", 6, "fraction") if protocol == "cv" else ("F3", 9, "fraction")
        if metric == "auc":
            return ("T5", 7, "fraction") if protocol == "cv" else ("T9", 12, "fraction")
        if metric in {"train_seconds", "test_seconds"}:
            if protocol == "cv":
                return "T6", 8, "seconds"
            continued = source["dataset"] == "7" and source["model"] != "RF"
            return "T10", 13 if continued else 12, "seconds"
    if protocol == "holdout":
        if metric in {"tp", "fn", "tn", "fp"}:
            return "T7", 10, "count"
        if metric in {"recall", "fnr", "specificity", "fpr"}:
            return "T8", 11, "fraction"
    raise ValueError(f"Unexpected metric {protocol} {metric}")


def read_bounds(path):
    """Reconcile the per-fold maxima with the ceilings used for the published comparisons."""
    folds = {"holdout-70": 1, "holdout-80": 1, "holdout-90": 1,
             "cv-10": 10, "cv-20": 20, "cv-30": 30}
    expected = {(str(d), split, i) for d in range(1, 8)
                for split, count in folds.items() for i in range(1, count + 1)}
    values = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["dataset"], row["split"], int(row["fold"])
            if key not in expected:
                raise ValueError("Unexpected or duplicated fold bound")
            expected.remove(key)
            for metric in ("accuracy", "auc"):
                value = float(row["max_" + metric])
                if not .5 <= value <= 1:
                    raise ValueError("Invalid maximum " + metric)
                values[key[0], key[1], metric].append(value)
    if expected:
        raise ValueError("Incomplete fold bounds")
    return {k: fmean(v) for k, v in values.items()}


def check_comparison(row, primary, ceilings):
    key, metric = row["id"], row["metric"]
    source = primary[key]
    observed = float(source[metric])
    paper = float(row["published"])
    delta = float(row["absolute"])
    if not all(map(math.isfinite, [observed, paper, delta])):
        raise ValueError("Nonfinite comparison " + key)
    if any(row[k] != source[k] for k in ("model", "dataset", "setting")):
        raise ValueError("Mislabeled comparison " + key)
    table, page, unit = location(source, metric)
    if (row["table"], row["page"], row["unit"]) != (table, str(page), unit):
        raise ValueError("Wrong reference or unit " + key)
    if unit == "fraction":
        points = (observed - paper) * 100
        if (not 0 <= observed <= 1 or not 0 <= paper <= 1
                or not math.isclose(float(row["points"]), points, rel_tol=0, abs_tol=1e-10)
                or not math.isclose(float(row["absolute_points"]), abs(points), rel_tol=0, abs_tol=1e-10)):
            raise ValueError("Invalid percentage points " + key)
    elif row["points"] or row["absolute_points"]:
        raise ValueError("Unexpected percentage points " + key)
    above = False
    if metric in {"accuracy", "auc"}:
        split = source["protocol"] + "-" + row["setting"]
        limit = ceilings[row["dataset"], split, metric]
        if (not math.isclose(float(row["ceiling"]), limit, rel_tol=0, abs_tol=1e-12)
                or observed > limit + 1e-10):
            raise ValueError("Inconsistent feature bound " + key)
        above = paper > limit + .5 * 10**(-WIDTHS[table]) + 1e-12
    if (metric not in {"accuracy", "auc"} and row["ceiling"]) or row["above_bound"] != str(above):
        raise ValueError("Invalid bound metadata " + key)
    status, literal = grade(row["published"], observed, row["table"])
    if (float(row["reproduced"]) != observed or abs(delta-abs(paper-observed)) > 1e-12
            or not math.isclose(float(row["signed"]), observed-paper, rel_tol=0, abs_tol=1e-12)
            or row["status"] != status or row["literal_agreement"] != str(literal)
            or row["agreement"] != str(status in ("exact", "rounded"))):
        raise ValueError("Inconsistent paper comparison " + key)


def public_check(out):
    manifest = read(out / "inventory.json")
    files = manifest["outputs"]
    if set(files) | {"inventory.json"} != {p.name for p in out.iterdir()}:
        raise ValueError("Missing or unexpected export")
    for name, sha in files.items():
        verify(out / name, sha)
    forbidden = {"scores", "truth", "predictions", "rows", "row_id", "train_index",
                 "test_index", "name", "age", "patient", "patient_id"}
    for file in out.glob("*.csv"):
        with file.open(encoding="utf-8") as f:
            if forbidden.intersection(next(csv.reader(f))):
                raise ValueError("Review row-level fields")
    with (out / "aggregates.csv").open(encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    if (len(runs) != 768 or len({(r["group"], r["id"]) for r in runs}) != 768
            or sum(int(r["fits"]) for r in runs) != 7866):
        raise ValueError("Incomplete aggregate report")
    check_runs(runs)
    ceilings = read_bounds(out / "bounds.csv")
    with (out / "comparisons.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2415 or len({(r["id"],r["metric"]) for r in rows}) != 2415:
        raise ValueError("Incomplete comparisons")
    primary = {r["id"]:r for r in runs if r["group"] == "A"}
    if len(primary) != 357 or set(primary) != {r["id"] for r in rows}:
        raise ValueError("Incomplete primary comparison grid")
    for r in rows:
        check_comparison(r, primary, ceilings)
    return manifest


def sensitivity(study, manifest):
    verify(study/"plan.json", manifest["plan"])
    matched = changed = 0
    differences = defaultdict(list)
    for key in read(study/"plan.json")["ids"]["A"]:
        groups = []
        for name in ("A", "B"):
            folder = study/name
            marker = read(folder/(key+".done.json"))
            verify(folder/marker["file"],marker["sha256"])
            groups.append(read(folder/marker["file"])["folds"])
        for a,b in zip(*groups,strict=True):
            if any(a[k] != b[k] for k in ("rows","truth","score_type")):
                raise ValueError("Unaligned predictions")
            changed += sum(x!=y for x,y in zip(a["predictions"],b["predictions"],strict=True))
            for x,y in zip(a["scores"],b["scores"],strict=True):
                matched += 1
                if x != y:
                    differences[key.split("-")[-1], a["score_type"]].append(abs(x-y))
    print("Paired predictions",matched,"changed labels",changed,
          "nonidentical scores",sum(map(len,differences.values())))
    for key, v in sorted(differences.items()):
        print(key, "changed",len(v),"max absolute change",max(v))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    manifest = public_check(ROOT/"reports"/args.output)
    print("Aggregate hashes, keys, totals, field names and paper deltas verified")
    if args.private:
        study = ROOT/"results/phase5"/manifest["study"]
        verify(study/("folds_"+args.output+".csv"),manifest["private_folds_sha256"])
        sensitivity(study,manifest)
