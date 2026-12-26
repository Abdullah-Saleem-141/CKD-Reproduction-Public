"""Run the predeclared study sequentially. All row-level outputs are private."""
import argparse
import json
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_experiments import MANIFEST, checkpoint, load_data
from ml_ckdp.evaluation import split_inventory
from ml_ckdp.evidence import ROOT, code_hashes, digest, environment, save, timestamp
from ml_ckdp.experiments import configurations, evaluate, manifest_text
from ml_ckdp.models import inventory

BASE = ROOT / "results/phase5"
SEEDS = (101, 202, 303)


def groups():
    rows = list(configurations())
    corrected = [r for r in rows if r["dataset"] in (1, 2, 6)
                 and r["model"] in ("RF", "AdaB", "NB")
                 and (r["protocol"], r["setting"]) in (("holdout", 70), ("cv", 10))]
    repeat = [r for r in rows if r["dataset"] == 1 and (
        (r["setting"] == 10 and r["model"] in ("RF", "GB", "AdaB", "DT", "XGB"))
        or (r["model"] == "SVM" and (r["protocol"], r["setting"]) in
            (("cv", 10), ("holdout", 70))))]
    return {"A": rows, "B": rows, "corrected": corrected,
            **{f"repeat{s}": repeat for s in SEEDS}}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def result(folder, row):
    key = row["id"]
    marker = read(folder / (key + ".done.json"))
    if not re.fullmatch(re.escape(key) + r"_\d{8}T\d{12}Z\.json", marker["file"]):
        raise ValueError("Checkpoint points to the wrong experiment")
    file = folder / marker["file"]
    if digest(file) != marker["sha256"]:
        raise ValueError(f"Checksum failed for {key}")
    value = read(file)
    summary = dict(fits=row["fits"], seconds=value["elapsed_seconds"],
                   accuracy=value["aggregate"]["accuracy"]["mean"],
                   auc=value["aggregate"]["auc"]["mean"], warnings=len(value["warnings"]),
                   screening_error=value["screening_error"], probe=False)
    if (value["configuration"] != row or len(value["folds"]) != row["fits"]
            or value["first_fold_only"] or marker["summary"] != summary):
        raise ValueError(f"Checkpoint contents do not match {key}")
    return value


def run_one(study, group, row, frames, y, splits):
    folder = study / group
    key = row["id"]
    if (folder / (key + ".done.json")).exists():
        result(folder, row)
        return "verified"
    parts = splits[f"{row['protocol']}-{row['setting']}"]

    def compute():
        if group in ("B", "corrected"):
            np.random.set_state(tuple(result(study / "A", row)["numpy_initial"]))
        if group.startswith("repeat"):
            np.random.seed(int(group[6:]))
        initial = np.random.get_state()
        completed = []
        try:
            data = evaluate(row, frames[row["dataset"]], y, parts,
                            corrected=group == "corrected", completed=completed)
        except Exception:
            save(folder / f"{key}_{timestamp()}.partial.json",
                 dict(configuration=row, numpy_initial=initial, completed=completed,
                      interrupted_fold=len(completed) + 1))
            raise
        return dict(data, numpy_initial=initial, group=group)

    return checkpoint(folder, key, compute)[1]


def prepare(features, study, resume):
    if MANIFEST.read_text(encoding="utf-8") != manifest_text():
        raise ValueError("Manifest mismatch")
    sources = {}
    hashes = {}
    for group in ("A", "B", "corrected"):
        args = ("corrected", None, None) if group == "corrected" else ("faithful", features, group)
        frames, labels, hashes[group] = load_data(*args)
        if labels.value_counts().to_dict() != {0: 150, 1: 250}:
            raise ValueError("Class distribution changed")
        if sources and not y.equals(labels):
            raise ValueError("Target order changed")
        sources[group], y = frames, labels
    splits = split_inventory(y)
    plan = dict(features=features, inputs=hashes, manifest=digest(MANIFEST),
                ids={g: [r["id"] for r in rows] for g, rows in groups().items()},
                code={**code_hashes(), "run_experiments.py": digest(HERE / "run_experiments.py")},
                environment=environment(), seeds=SEEDS)
    files = {"splits.json": splits, "parameters.json": inventory()}
    if not resume:
        study.mkdir(parents=True)
        for group in groups():
            (study / group).mkdir()
        for name, obj in files.items():
            save(study / name, obj)
    plan["hashes"] = {name: digest(study / name) for name in files}
    if resume:
        if read(study / "plan.json") != json.loads(json.dumps(plan)):
            raise ValueError("Plan, code, environment or inputs changed")
    else:
        save(study / "plan.json", plan)
    return sources, y, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase5-approved", required=True, action="store_true")
    parser.add_argument("--features", required=True)
    parser.add_argument("--study", required=True, type=str)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.study):
        parser.error("Use a simple study name")
    study = BASE / args.study
    start = perf_counter()
    sources, y, splits = prepare(args.features, study, args.resume)
    started = timestamp()
    save(study / f"invocation_{started}.json", dict(command=sys.orig_argv, started=started,
                                                   plan=digest(study / "plan.json")))
    failures = []
    for group, rows in groups().items():
        begin = perf_counter()
        counts = {"completed": 0, "verified": 0, "failed": 0}
        for i, row in enumerate(rows, 1):
            try:
                status = run_one(study, group, row, sources.get(group, sources["A"]), y, splits)
            except Exception:
                import traceback
                traceback.print_exc()
                status = "failed"
                failures.append([group, row["id"]])
            counts[status] += 1
            print(timestamp(), group, i, len(rows), row["id"], status, flush=True)
        report = dict(seconds=perf_counter()-begin, **counts)
        save(study / group / f"duration_{started}.json", report)
        print(group, report, flush=True)
    summary = dict(seconds=perf_counter()-start, failures=failures, finished=timestamp())
    save(study / f"summary_{started}.json", summary)
    print(summary, flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
