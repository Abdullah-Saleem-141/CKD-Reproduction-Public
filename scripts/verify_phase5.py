"""Independent read-only verifier for complete Phase 5 studies, including partial-run detection."""
import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_phase5 import BASE, MANIFEST, SEEDS, digest, groups, load_data, read, result
from ml_ckdp.evidence import ROOT, as_native
from ml_ckdp.evaluation import corrected_fold
from ml_ckdp.experiments import manifest_text
from ml_ckdp.models import inventory


def require(ok, context):
    if not ok:
        raise ValueError(context)


def same(actual, expected, context):
    if expected is None:
        require(actual is None, context)
    else:
        require(actual is not None and math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0),
                f"{context}: {actual} vs {expected}")


def partition_audit(splits, labels):
    # Construct membership directly from a permutation, without sklearn splitters.
    rows = np.arange(400)
    shuffled = np.random.RandomState(42).permutation(rows)
    require(set(splits) == {"screen-10", "cv-10", "cv-20", "cv-30",
                            "holdout-70", "holdout-80", "holdout-90"}, "Wrong split keys")
    for key, parts in splits.items():
        protocol, setting = key.split("-")
        if protocol == "holdout":
            n = {"70": 121, "80": 80, "90": 40}[setting]
            pairs = [(shuffled[n:], shuffled[:n])]
        else:
            blocks = np.array_split(rows if protocol == "screen" else shuffled, int(setting))
            pairs = [(np.setdiff1d(rows, block), np.sort(block)) for block in blocks]
        for pair, part in zip(pairs, parts, strict=True):
            for side, indices in zip(("train", "test"), pair):
                check = part[side]
                require(indices.tolist() == check["rows"], key + " membership")
                counts = np.bincount(labels.iloc[indices], minlength=2)
                require(counts.tolist() == check["counts"], key + " class counts")


def recount(fold, screen):
    truth, pred, score = fold["truth"], fold["predictions"], fold["scores"]
    require(len(truth) == len(pred) == len(score) > 0, "Lengths")
    require(set(truth + pred) <= {0, 1}, "Labels")
    require(all(math.isfinite(v) for v in score), "Nonfinite scores")
    if fold["score_type"] == "probability":
        require(min(score) >= 0 and max(score) <= 1, "Probability outside [0,1]")
    else:
        require(screen and fold["score_type"] == "decision", "Missing probabilities")
    pairs = Counter(zip(truth, pred))
    tn, fp, fn, tp = (pairs[a, b] for a in (0, 1) for b in (0, 1))
    positive = [v for v, y in zip(score, truth) if y]
    negative = [v for v, y in zip(score, truth) if not y]
    auc = None
    if not screen and positive and negative:
        wins = sum((a > b) + .5 * (a == b) for a in positive for b in negative)
        auc = wins / (len(positive) * len(negative))

    def divide(x, n):
        return x/n if n else None

    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=1-(fp+fn)/len(truth),
                precision=divide(tp, sum(pred)), recall=divide(tp, sum(truth)),
                specificity=divide(tn, truth.count(0)), fnr=divide(fn, sum(truth)),
                fpr=divide(fp, truth.count(0)), f1=divide(2*tp, sum(pred)+sum(truth)), auc=auc)


def audit_means(measured, aggregates, key):
    require(set(aggregates) == set(measured[0]), key + " metric names")
    for metric, info in aggregates.items():
        samples = [entry[metric] for entry in measured]
        missing = samples.count(None)
        require(info["undefined"] == missing, key + " undefined count")
        same(info["mean"], None if missing else statistics.fmean(samples), key + " mean " + metric)
        sd = None if missing or len(samples) < 2 else statistics.pstdev(samples)
        same(info["std"], sd, key + " SD " + metric)


def audit_result(value, row, group, parts, frame, y):
    key = row["id"]
    require(value["group"] == group, key + " track")
    screen = row["protocol"] == "screen"
    measured = []
    for number, (fold, part) in enumerate(zip(value["folds"], parts, strict=True), 1):
        train, test = part["train"]["rows"], part["test"]["rows"]
        require(fold["fold"] == number and fold["rows"] == test, key + " test order")
        require(y.iloc[test].tolist() == fold["truth"], key + " target")
        names = list(frame)
        if group == "corrected":
            a, _, state = corrected_fold(frame.iloc[train], y.iloc[train], frame.iloc[test], row["dataset"])
            require(fold["learned"] == json.loads(json.dumps(state, default=as_native)), key + " fit state")
            names = list(a)
        else:
            require(fold["learned"] is None, key + " unexpected transformation")
        require(fold["features"] == names, key + " mask or order")
        require(fold["score_type"] == ("decision" if screen and row["model"] == "SVM"
                                       else "probability"), key + " score type")
        recomputed = recount(fold, screen)
        for metric, expected in recomputed.items():
            same(fold["metrics"][metric], expected, key + " " + metric)
        for timing in ("train_seconds", "test_seconds"):
            t = fold["metrics"][timing]
            require(math.isfinite(t) and t >= 0, key + " duration")
            recomputed[timing] = t
        require(set(fold["metrics"]) == set(recomputed), key + " metric keys")
        measured.append(recomputed)
    audit_means(measured, value["aggregate"], key)
    require(sum(m["train_seconds"] + m["test_seconds"] for m in measured)
            <= value["elapsed_seconds"] < math.inf, key + " total time")
    same(value["screening_error"], 1-statistics.fmean(m["accuracy"] for m in measured)
         if screen else None, key + " error rate")
    return measured


def check_ids(expected, found):
    require(len(set(expected)) == len(expected) and Counter(expected) == Counter(found),
            "Duplicate, missing or unexpected experiment IDs")


def audit(study):
    plan = read(study / "plan.json")
    require(plan["manifest"] == digest(MANIFEST) and MANIFEST.read_text() == manifest_text(),
            "Manifest changed")
    require(plan["seeds"] == list(SEEDS), "Repeat schedule changed")
    for name, sha in plan["code"].items():
        folder = "scripts" if name.startswith("run_") else "src/ml_ckdp"
        require(digest(ROOT / folder / name) == sha, "Code changed " + name)
    for name in ("parameters.json", "splits.json"):
        require(digest(study / name) == plan["hashes"][name], "Corrupt " + name)
    require(read(study / "parameters.json") == inventory(), "Parameter mismatch")
    splits = read(study / "splits.json")
    require(all(read(p)["plan"] == digest(study/"plan.json")
                for p in study.glob("invocation_*.json")), "Plan changed")
    require(set(plan["ids"]) == set(groups()), "Study group mismatch")
    records, details = [], []
    for group, rows in groups().items():
        folder = study / group
        src = "A" if group.startswith("repeat") else group
        args = ("corrected", None, None) if src == "corrected" else ("faithful", plan["features"], src)
        frames, y, hashes = load_data(*args)
        require(hashes == plan["inputs"][src], "Wrong input " + src)
        partition_audit(splits, y)
        ids = [r["id"] for r in rows]
        require(ids == plan["ids"][group], "Study IDs or order changed")
        check_ids(ids, [p.name.removesuffix(".done.json") for p in folder.glob("*.done.json")])
        outputs = [p.name for p in folder.glob("*.json") if p.name.startswith(
            ("holdout-", "screen-", "cv-")) and not p.name.endswith(
                (".done.json", ".failure.json", ".partial.json"))]
        check_ids([read(folder / (key+".done.json"))["file"] for key in ids], outputs)
        counts = Counter()
        for row in rows:
            value = result(folder, row)
            if group in ("B", "corrected"):
                require(value["numpy_initial"] == result(study / "A", row)["numpy_initial"],
                        "Unpaired random state")
            if group.startswith("repeat"):
                state = np.random.RandomState(int(group[6:])).get_state()
                require(value["numpy_initial"] == json.loads(json.dumps(state, default=as_native)),
                        "Incorrect repeat seed")
            parts = splits[f"{row['protocol']}-{row['setting']}"]
            measured = audit_result(value, row, group, parts, frames[row["dataset"]], y)
            for i, (metrics, part, fold) in enumerate(zip(measured, parts, value["folds"]), 1):
                details.append(dict(group=group, id=row["id"], fold=i,
                    train_0=part["train"]["counts"][0], train_1=part["train"]["counts"][1],
                    test_0=part["test"]["counts"][0], test_1=part["test"]["counts"][1],
                    features=" ".join(fold["features"]), **metrics))
            counts[row["protocol"]] += len(measured)
            summary = dict(group=group, **row, warnings=len(value["warnings"]),
                           elapsed_seconds=value["elapsed_seconds"], error=value["screening_error"])
            for name, info in value["aggregate"].items():
                summary[name] = info["mean"]
                summary[name + "_sd"] = info["std"]
                summary[name + "_missing"] = info["undefined"]
            records.append(summary)
        print(group, len(rows), "verified", dict(counts), "failure logs",
              len(list(folder.glob("*.failure.json"))), flush=True)
    return pd.DataFrame(records), pd.DataFrame(details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    args = parser.parse_args()
    summary, folds = audit(BASE / args.study)
    print(len(summary), "verified configurations", len(folds), "verified fits")
