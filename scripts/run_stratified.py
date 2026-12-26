"""Run the approved supplement on the A projections with separate checkpoints."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_phase5 import (BASE, ROOT, code_hashes, configurations, digest, environment,
                        inventory, load_data, read, run_one, save, timestamp)

FOLDS = (10, 20, 30, 15)
DESIGN = ROOT / "reports/step1/paper_literal_plan.json"


def grid():
    for k in FOLDS:
        for row in configurations():
            if row["protocol"] == "cv" and row["setting"] == 10:
                yield dict(row, setting=k, fits=k, stratified=True,
                           id=f"cv-D{row['dataset']}-{k}-{row['model']}")


def partitions(y):
    def describe(indices):
        return dict(rows=indices.tolist(), counts=np.bincount(y.iloc[indices], minlength=2).tolist())

    return {f"cv-{k}": [dict(train=describe(a), test=describe(b))
                        for a, b in StratifiedKFold(k, shuffle=True, random_state=42)
                        .split(np.arange(len(y)), y)] for k in FOLDS}


def prepare(study, features, resume):
    frames, y, inputs = load_data("faithful", features, "A")
    if y.value_counts().to_dict() != {0: 150, 1: 250}:
        raise ValueError("Unexpected labels")
    splits = partitions(y)
    files = {"splits.json": splits, "parameters.json": inventory()}
    code = {p.name: digest(p) for p in (HERE / "run_experiments.py", HERE / "run_phase5.py",
                                       Path(__file__))}
    code.update({k: v for k, v in code_hashes().items() if k != Path(sys.argv[0]).name})
    plan = dict(features=features, inputs=inputs, code=code, design=digest(DESIGN),
                environment=environment(), configurations=list(grid()))
    if not resume:
        (study / "stratified").mkdir(parents=True)
        for name, value in files.items():
            save(study / name, value)
    plan["hashes"] = {name: digest(study / name) for name in files}
    if resume:
        if read(study / "plan.json") != json.loads(json.dumps(plan)):
            raise ValueError("Study inputs, plan, environment or code changed")
    else:
        save(study / "plan.json", plan)
    return frames, y, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", args.study):
        parser.error("Invalid study identifier")
    study = BASE / args.study
    frames, y, splits = prepare(study, args.features, args.resume)
    save(study / f"command_{timestamp()}.json", sys.orig_argv)
    for i, row in enumerate(grid(), 1):
        status = run_one(study, "stratified", row, frames, y, splits)
        print(timestamp(), i, row["id"], status, flush=True)


if __name__ == "__main__":
    main()
