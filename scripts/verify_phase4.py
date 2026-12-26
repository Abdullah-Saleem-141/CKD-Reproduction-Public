"""Read-only audit of saved Phase 4 artifacts. No fitting or notebook execution."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parents[1] / "src")]
from run_experiments import MANIFEST, PROBES, SMOKE
from ml_ckdp.experiments import configurations
from ml_ckdp.evidence import DATA, RUNS, digest, original
from ml_ckdp.feature_selection import PUBLISHED


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify_files(folder, hashes):
    for name, expected in hashes.items():
        check(digest(folder / name) == expected, f"Hash mismatch in {name}")
    print(folder.name, len(hashes), "artifact hashes verified")


def verify_features(run):
    folder = RUNS / run
    verify_files(folder, read(folder / "hashes.json"))
    evidence = read(folder / "verification.json")
    if evidence["replay"]:
        replay = RUNS / evidence["replay"]
        verify_files(replay, read(replay / "hashes.json"))
    for i, names in PUBLISHED.items():
        info = evidence["methods"][str(i)]
        path = DATA / f"Dataset_{i}.csv"
        check(original(path) == info["release"], "Release changed")
        reference = pd.read_csv(path, float_precision="round_trip")
        if evidence["replay"]:
            indexed = pd.read_csv(replay / path.name, index_col=0, float_precision="round_trip")
            pd.testing.assert_frame_equal(indexed, reference, check_exact=True, check_dtype=False)
        for source in "AB":
            for branch in ("dynamic", "published"):
                entry = info[source][branch]
                file = folder / source / branch / path.name
                check(digest(file) == entry["sha256"], "Projection hash mismatch")
                data = pd.read_csv(file, float_precision="round_trip")
                columns = names if branch == "published" else entry["names"]
                check(list(data) == columns + ["label"], "Order mismatch")
                check(len(data) == 400 and data.label.equals(reference.label), "Targets changed")
                shared = [c for c in columns if c in names]
                np.testing.assert_allclose(data[shared], reference[shared], rtol=0,
                                           atol=0 if source == "A" else 5e-10)
        print(f"D{i}", len(names), "predictors, 400 aligned labels, projections checked")
    return folder


def verify_metrics(fold, truth, screen):
    """Recount the matrix and compute AUC directly by positive-negative pairs."""
    m = fold["metrics"]
    pred = np.asarray(fold["predictions"])
    check(np.isin(pred, [0, 1]).all() and pred.shape == truth.shape, "Predictions")
    for expected, predicted, name in ((0, 0, "tn"), (0, 1, "fp"), (1, 0, "fn"), (1, 1, "tp")):
        check(np.sum((truth == expected) & (pred == predicted)) == m[name], name)
    np.testing.assert_allclose(m["accuracy"], (pred == truth).mean())
    s = np.asarray(fold["scores"])
    check(s.shape == truth.shape and np.isfinite(s).all(), "Scores")
    if screen or len(set(truth)) < 2:
        check(m["auc"] is None, "Unexpected AUC")
    else:
        check(fold["score_type"] == "probability" and s.min() >= 0 and s.max() <= 1, "Probability")
        differences = s[truth == 1, None] - s[truth == 0]
        auc = (differences > 0).mean() + .5 * (differences == 0).mean()
        np.testing.assert_allclose(m["auc"], auc, rtol=0, atol=1e-12)


def check_smoke_plan(signature, markers):
    check(signature["mode"] == "smoke" and signature["track"] == "faithful", "Expected faithful smoke")
    check(signature["ids"] == SMOKE and sorted(markers) == sorted(SMOKE), "Incomplete smoke grid")
    check(signature["source"] in ("A", "B") and signature["manifest"] == digest(MANIFEST),
          "Unexpected projection or manifest")


def check_marker(key, marker, result):
    row = result["configuration"]
    expected = next(r for r in configurations() if r["id"] == key)
    check(row == expected and result["first_fold_only"] == (key in PROBES), "Configuration mismatch")
    summary = dict(fits=len(result["folds"]), seconds=result["elapsed_seconds"],
                   accuracy=result["aggregate"]["accuracy"]["mean"],
                   auc=result["aggregate"]["auc"]["mean"], warnings=len(result["warnings"]),
                   screening_error=result["screening_error"], probe=result["first_fold_only"])
    check(summary == marker["summary"], "Checkpoint summary mismatch")


def verify_smoke(run):
    check(re.fullmatch(r"experiments_\d{8}T\d{12}Z", run), "Invalid experiment ID")
    folder = RUNS / run
    plan = read(folder / "plan.json")
    signature = plan["signature"]
    check_smoke_plan(signature, [p.name.removesuffix(".done.json") for p in folder.glob("*.done.json")])
    check(set(plan["evidence"]) == {"parameters.json", "splits.json"}, "Incomplete evidence")
    verify_files(folder, plan["evidence"])
    features = verify_features(signature["features"])
    data = features / signature["source"] / "published"
    splits = read(folder / "splits.json")
    fits = 0
    for key in signature["ids"]:
        marker = read(folder / f"{key}.done.json")
        check(re.fullmatch(re.escape(key) + r"_\d{8}T\d{12}Z\.json", marker["file"]),
              "Checkpoint belongs to another experiment")
        file = folder / marker["file"]
        check(digest(file) == marker["sha256"], "Result changed")
        result = read(file)
        row = result["configuration"]
        check_marker(key, marker, result)
        frame = pd.read_csv(data / f"Dataset_{row['dataset']}.csv")
        parts = splits[f"{row['protocol']}-{row['setting']}"]
        expected = 1 if result["first_fold_only"] else row["fits"]
        check(len(result["folds"]) == expected, "Missing folds")
        for number, (fold, part) in enumerate(zip(result["folds"], parts[:expected], strict=True), 1):
            check(fold["fold"] == number, "Wrong fold")
            indices = part["test"]["rows"]
            check(sorted(indices + part["train"]["rows"]) == list(range(400)), "Invalid partition")
            check(fold["rows"] == indices and fold["features"] == list(frame)[:-1], "Alignment")
            truth = frame.label.iloc[indices].to_numpy()
            np.testing.assert_array_equal(fold["truth"], truth)
            verify_metrics(fold, truth, row["protocol"] == "screen")
            fits += 1
        for name in ("accuracy", "auc"):
            values = [f["metrics"][name] for f in result["folds"]]
            saved = result["aggregate"][name]["mean"]
            if None in values:
                check(saved is None, "Missing fold ignored")
            else:
                np.testing.assert_allclose(saved, sum(values) / len(values))
    print(run, len(signature["ids"]), "checkpoints,", fits, "fits, labels, matrices, accuracy and AUC verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", required=True)
    verify_smoke(parser.parse_args().smoke)
