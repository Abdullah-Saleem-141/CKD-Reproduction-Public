"""Check the frozen public Step 2 evidence with the standard library alone."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from check_phase5_reports import grade, public_check

SOURCE = ROOT/"reports/fresh02"
STRAT = ROOT/"reports/strat02"
AUDIT = ROOT/"reports/step2/audit"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unique(records, *fields):
    data = {tuple(r[k] for k in fields): r for r in records}
    require(len(data) == len(records), "Duplicate keys")
    return data


def equal(a, b):
    require(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12), "Numeric mismatch")


def supplement():
    inv = json.loads((STRAT/"inventory.json").read_bytes())
    for name in ("stratified.csv", "stratified_folds.csv"):
        require(hashlib.sha256((STRAT/name).read_bytes()).hexdigest() == inv["outputs"][name], name)
    groups = defaultdict(list)
    for fold in rows(STRAT/"stratified_folds.csv"):
        tn, fp, fn, tp, neg, pos = [int(fold[k]) for k in ("tn", "fp", "fn", "tp", "negatives", "positives")]
        require(tn+fp == neg and tp+fn == pos and min(tn, fp, fn, tp) >= 0, "Invalid support")
        equal(fold["accuracy"], (tp+tn)/(neg+pos))
        equal(fold["recall"], tp/pos)
        equal(fold["specificity"], tn/neg)
        require(0 <= float(fold["auc"]) <= 1, "Invalid AUC")
        groups[fold["id"]].append(fold)
    index = unique(rows(STRAT/"stratified.csv"), "id")
    expected = {f"cv-D{d}-{k}-{m}" for d in range(1, 8) for k in (10, 15, 20, 30)
                for m in ("RF", "GB", "AdaB", "NB", "SVM", "XGB", "DT")}
    require(set(groups) == expected == {i for i, in index}, "Missing stratified result")
    for key, folds in groups.items():
        row = index[key,]
        k = int(row["setting"])
        require(key == f"cv-D{row['dataset']}-{k}-{row['model']}" and int(row["fits"]) == k
                and row["stratified"] == row["shuffle"] == "True" and row["split_seed"] == "42", key)
        require([int(r["fold"]) for r in folds] == list(range(1, k+1)), key)
        for col, n in (("positives", 250), ("negatives", 150)):
            counts = [int(r[col]) for r in folds]
            require(sum(counts) == n and max(counts)-min(counts) <= 1, key)
        for metric in ("accuracy", "auc", "train_seconds", "test_seconds"):
            equal(row[metric], fmean(float(r[metric]) for r in folds))
    return index


def main():
    public_check(SOURCE)
    public_check(ROOT/"reports/phase5")
    strat = supplement()
    refs = unique(rows(SOURCE/"comparisons.csv"), "id", "metric")
    splits = unique(rows(AUDIT/"split_comparison.csv"), "id", "metric")
    require(set(splits) == {k for k, r in refs.items() if r["table"] in ("T5", "F2", "T6")},
            "Wrong comparison targets")
    for (key, metric), r in splits.items():
        ref = refs[key, metric]
        equal(r["stratified"], strat[key,][metric])
        equal(r["ordinary"], ref["reproduced"])
        require(r["published"] == ref["published"] and r["status"] ==
                grade(ref["published"], float(r["stratified"]), ref["table"])[0], key)
    primary = unique(rows(AUDIT/"primary.csv"), "id")
    require(set(primary) == {(key,) for (key, metric), r in refs.items()
                             if r["table"] in {"T3", "T5", "T9"}}, "Coverage")
    for (key,), r in primary.items():
        ref = refs[key, r["metric"]]
        equal(Fraction(r["fraction"]), ref["reproduced"])
        equal(r["fresh"], ref["reproduced"])
        require(r["status"] == ref["status"] and r["published"] == ref["published"], key)
    gaps = unique(rows(AUDIT/"fresh_discrepancies.csv"), "id")
    require(gaps == {k: r for k, r in primary.items() if r["status"] == "mismatch"}, "Gap ledger")
    previous = unique(rows(ROOT/"NUMERICAL_DISCREPANCY_AUDIT.csv"), "id")
    require(set(previous) == {k for k, r in primary.items() if r["historical_status"] == "mismatch"},
            "Baseline ledger")
    for key, r in previous.items():
        equal(r["fresh02_value"], primary[key]["fresh"])
        require(r["fresh02_status"] == primary[key]["status"], key)
    changed = {k for k in set(previous) ^ set(gaps)}
    replay = unique(json.loads((AUDIT.parent/"transitions.json").read_bytes()), "id", "state")
    require(set(replay) == {(k, state) for k, in changed for state in ("historical", "fresh")},
            "Replay coverage")
    for (key, state), record in replay.items():
        require(record["labels_and_scores_identical"], key)
        equal(Fraction(record["reproduced"]), primary[key,][state])
    for metric in ("auc", "accuracy"):
        conflicts = [r for (key, field), r in splits.items() if field == metric and key.startswith("cv-D6-")]
        require(len(conflicts) == 21 and all(float(r["published"])-.005 > float(r["ceiling"])
                                           for r in conflicts), "D6 stratified bound")
    print("Verified historical and fresh exports, 196 supplementary settings, 3,675 fold summaries,")
    print(len(splits), "matched split comparisons,", len(primary), "primary targets,",
          len(previous), "historical and", len(gaps), "fresh gaps,", len(changed), "transitions")
    print("Fresh", dict(Counter(r["status"] for r in primary.values())))
    print("Public checks cannot independently recover private scores or prove historical causes.")


if __name__ == "__main__":
    main()
