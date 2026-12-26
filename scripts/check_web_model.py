"""Audit a private application fit and print only shareable aggregate evidence."""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
from ml_ckdp.data import load_raw
from ml_ckdp.evidence import DATA, digest, original
from ml_ckdp.preprocessing import clean_raw
from train_web_model import fit_transform, make_model
from verify_phase5 import recount, require, same
from webapp import forest
from webapp.schema import ORDER, EXAMPLES


def audit(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    hashes = read("hashes.json")
    expected = {"plan", "fixed", "dynamic", "reserved", "final", "execution", "validation"}
    require(set(hashes) == {name + ".json" for name in expected}, "Incomplete run")
    for path, sha in hashes.items():
        require(digest(folder / path) == sha, path)
    plan = read("plan.json")
    for path, sha in plan["code"].items():
        require(digest(ROOT / path) == sha, path)
    source = DATA / "kidney_disease.csv"
    require(original(source) == plan["raw_sha256"], "Raw data")
    require(digest(ROOT / "requirements.txt") == plan["requirements"], "Environment pins")
    x, y = clean_raw(load_raw(source))

    def verify(fold, train, test, dynamic=False):
        require(fold["train"] == train.tolist() and fold["rows"] == test.tolist(), "Split")
        require(fold["truth"] == y.iloc[test].tolist(), "Truth")
        state = fit_transform(x.iloc[train], y.iloc[train], dynamic)[1]
        require(state == fold["state"], "Training transformations")
        require([int(v > .5) for v in fold["scores"]] == fold["predictions"], "Class")
        values = recount(fold, False)
        for key, value in values.items():
            same(value, fold["metrics"][key], key)
        return values

    # Rebuild both levels directly from permutations, without sklearn splitters.
    perm = np.random.RandomState(42).permutation(400)
    train, test = perm[121:], perm[:121]
    reserved = verify(read("reserved.json"), train, test)
    blocks = np.array_split(np.random.RandomState(42).permutation(len(train)), 10)
    validation = read("validation.json")
    schemas = {}
    for key in ("fixed", "dynamic"):
        folds = read(key + ".json")
        scores, orders = [], []
        for fold, block in zip(folds, blocks, strict=True):
            other = np.setdiff1d(np.arange(len(train)), block)
            scores.append(verify(fold, train[other], train[np.sort(block)], key == "dynamic"))
            order = fold["state"]["order"]
            if order not in orders:
                orders.append(order)
        schemas[key] = orders
        for metric in scores[0]:
            series = [row[metric] for row in scores]
            saved = validation[key][metric]
            same(saved["mean"], statistics.mean(series), metric)
            same(saved["std"], statistics.pstdev(series), metric)
            require(saved["undefined"] == 0, metric)

    model, final = forest.load(), read("final.json")
    require(final["params"] == plan["settings"] == make_model("RF", "holdout").get_params(), "RF")
    require(final["validation_sha256"] == hashes["validation.json"], "Validation hash")
    require(final["model_sha256"] == digest(forest.MODEL), "Model hash")
    require(final["state"] == model["state"] == fit_transform(x, y, False)[1], "Final fit")
    require(final["classes"] == model["classes"] and tuple(model["state"]["order"]) == ORDER,
            "Contract")
    require(final["rows"] == len(y) and final["counts"] == np.bincount(y).tolist(), "Counts")
    demos = {key: forest.classify(model, fields) for key, fields in EXAMPLES.items()}
    require(demos == final["demos"], "Examples")
    return dict(run=plan["id"], raw_sha256=plan["raw_sha256"], model_sha256=final["model_sha256"],
                protocol=plan["protocol"], seed=plan["split_seed"], parameters=final["params"],
                distinct_inner_orders=schemas, inner=validation, reserved=reserved, demos=demos,
                warning_count=len(read("execution.json")["warnings"]))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not Path(sys.argv[1]).name.startswith("model_"):
        raise SystemExit("Supply the model_... run name printed during training.")
    result = audit(ROOT / "results/phase6" / Path(sys.argv[1]).name)
    print(json.dumps(result, indent=2, allow_nan=False))
