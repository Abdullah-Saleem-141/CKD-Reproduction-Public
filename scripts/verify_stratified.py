"""Verify the approved stratified supplement and export only aggregate measurements."""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from discrepancy_ledger import ceiling
from run_phase5 import result
from run_stratified import BASE, ROOT, FOLDS, digest, grid, prepare, read
from verify_phase5 import audit_result, check_ids, require


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_parts(parts, y, k):
    require(len(parts) == k, "Wrong fold count")
    tests = []
    universe = set(range(len(y)))
    for part in parts:
        a, b = (part[side]["rows"] for side in ("train", "test"))
        require(sorted(a + b) == sorted(universe), "Overlap or missing records")
        tests.extend(b)
        for side in ("train", "test"):
            counts = np.bincount(y.iloc[part[side]["rows"]], minlength=2).tolist()
            require(counts == part[side]["counts"], "Incorrect class support")
        for label, total in enumerate((150, 250)):
            observed = part["test"]["counts"][label]
            require(total // k <= observed <= (total+k-1) // k, "Wrong stratification")
    require(sorted(tests) == sorted(universe), "Test coverage")


def bounds(frame, y, part):
    cells = {}
    for i in part["test"]["rows"]:
        pair = tuple(frame.iloc[i])
        cells.setdefault(pair, [0, 0])[1-int(y.iloc[i])] += 1
    acc, auc = ceiling(list(cells.values()))
    return dict(accuracy=float(acc), auc=float(auc))


def verify(study, target):
    plan = read(study/"plan.json")
    frames, y, splits = prepare(study, plan["features"], True)
    require(splits == read(study/"splits.json"), "Split regeneration failed")
    folder = study/"stratified"
    check_ids([row["id"] for row in grid()],
              [p.name.removesuffix(".done.json") for p in folder.glob("*.done.json")])
    limits = {}
    for k in FOLDS:
        parts = splits[f"cv-{k}"]
        validate_parts(parts, y, k)
        limits[k] = [bounds(frames[6], y, part) for part in parts]
    summaries, folds = [], []
    for row in grid():
        key, k, d = row["id"], row["setting"], row["dataset"]
        value = result(folder, row)
        np.random.RandomState().set_state(tuple(value["numpy_initial"]))
        parts = splits[f"cv-{k}"]
        records = audit_result(value, row, "stratified", parts, frames[d], y)
        for i, (rec, part) in enumerate(zip(records, parts, strict=True)):
            n, p = part["test"]["counts"]
            folds.append(dict(id=key, fold=i+1, negatives=n, positives=p, **rec))
            if d == 6:
                for metric, bound in limits[k][i].items():
                    require(rec[metric] <= bound + 1e-12, key + " impossible " + metric)
        summary = dict(**row, warnings=len(value["warnings"]), seconds=value["elapsed_seconds"],
                       checkpoint_sha256=read(folder/(key+".done.json"))["sha256"])
        for metric, data in value["aggregate"].items():
            summary[metric] = data["mean"]
            summary[metric+"_sd"] = data["std"]
        for metric in ("accuracy", "auc"):
            summary[metric+"_limit"] = fmean(b[metric] for b in limits[k]) if d == 6 else ""
        summaries.append(summary)
    require(Counter(r["setting"] for r in summaries) == {k: 49 for k in FOLDS}
            and len(folds) == 3675, "Incomplete supplement")
    target.mkdir(parents=True)
    write_table(target/"stratified.csv", summaries)
    write_table(target/"stratified_folds.csv", folds)
    info = dict(study=study.name, plan=digest(study/"plan.json"), code=plan["code"],
                environment=plan["environment"], inputs=plan["inputs"], hashes=plan["hashes"],
                design=plan["design"], configurations=len(summaries), fits=len(folds),
                warnings=sum(r["warnings"] for r in summaries),
                failures=len(list(folder.glob("*.failure.json"))),
                partial=len(list(folder.glob("*.partial.json"))),
                outputs={p.name: digest(p) for p in sorted(target.glob("*.csv"))})
    (target/"inventory.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print("Verified configurations, fits, warnings, failure logs, partial logs",
          *(info[k] for k in ("configurations", "fits", "warnings", "failures", "partial")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("output")
    args = parser.parse_args()
    if not all(re.fullmatch("[a-z][a-z0-9_]{0,31}", s) for s in (args.study, args.output)):
        parser.error("Use lowercase study and output identifiers")
    verify(BASE/args.study, ROOT/"reports"/args.output)
