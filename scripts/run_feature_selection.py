"""Compare all independently calculated selections with the releases and optional replay."""
import argparse
import json
import re
import sys
import traceback
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ml_ckdp.data import load_raw
from ml_ckdp.evidence import DATA, RUNS, digest, new_run, original, save, seal
from ml_ckdp.feature_selection import PUBLISHED, compare_dataset, project, select, validate
from ml_ckdp.preprocessing import FEATURES, clean_raw, faithful


def load_inputs(phase3):
    if not re.fullmatch(r"faithful_\d{8}T\d{12}Z", phase3):
        raise ValueError("Expected Phase 3 faithful run ID")
    raw_path = DATA / "kidney_disease.csv"
    original(raw_path)
    raw = load_raw(raw_path)
    _, labels = clean_raw(raw)
    a = DATA / "MinMax.csv"
    b = DATA / "processed" / phase3 / a.name
    original(a)
    inputs = {"A": pd.read_csv(a), "B": pd.read_csv(b, float_precision="round_trip")}
    if not inputs["B"].equals(faithful(raw).normalized):
        raise ValueError("B differs from independent preprocessing")
    for frame in inputs.values():
        if not labels.equals(frame.classification):
            raise ValueError("Target sequence changed")
        validate(frame.drop(columns="classification"), labels)
    return inputs, dict(A=digest(a), B=digest(b), raw=digest(raw_path))


def read_replay(run, input_hash):
    if not re.fullmatch(r"original_features_\d{8}T\d{12}Z", run):
        raise ValueError("Expected replay run ID")
    folder = RUNS / run
    log = json.loads((folder / "cells.json").read_text(encoding="utf-8"))
    if log["status"] != "complete" or log["input"] != input_hash:
        raise ValueError("Incomplete replay or wrong input")
    results = {}
    for i, names in PUBLISHED.items():
        path = folder / f"Dataset_{i}.csv"
        if log["exports"][path.name] != digest(path):
            raise ValueError("Changed replay output")
        frame = pd.read_csv(path, float_precision="round_trip")
        if frame.columns[0] != "Unnamed: 0" or list(frame.iloc[:, 0]) != list(range(400)):
            raise ValueError("Investigate replay CSV index")
        results[i] = (log["dynamic"][str(i)], frame.iloc[:, 1:])
    return results


def export(path, x, y, names, release):
    frame = project(x, y, names)
    path.parent.mkdir(exist_ok=True, parents=True)
    frame.to_csv(path, index=False, mode="x")
    check = pd.read_csv(path, float_precision="round_trip")
    if not check.equals(frame) or check.label.value_counts().to_dict() != {0: 150, 1: 250}:
        raise ValueError("Row, predictor or label change during export")
    return dict(names=names, sha256=digest(path), **compare_dataset(check, release))


def chart(x, name, directory):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(16, 13), layout="constrained")
    sns.heatmap(x.corr(), vmin=-1, vmax=1, center=0, cmap="vlag", square=True,
                annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title(f"Input {name}   |   Pearson correlation across 400 records", loc="left")
    fig.savefig(directory / name / "correlation.png", dpi=140)
    plt.close(fig)


def overlap(masks):
    return [[len(set(a) & set(b)) for b in masks] for a in masks]


def execute(directory, phase3, baseline):
    inputs, hashes = load_inputs(phase3)
    replay = read_replay(baseline, hashes["A"]) if baseline else {}
    summary = dict(inputs=hashes, phase3=phase3, replay=baseline, order=FEATURES,
                   published_overlap=overlap(PUBLISHED.values()), methods={})
    masks = {"A": [], "B": []}
    for method, names in PUBLISHED.items():
        filename = f"Dataset_{method}.csv"
        path = DATA / filename
        result = dict(release=original(path))
        release = pd.read_csv(path, float_precision="round_trip")
        if list(release.columns) != names + ["label"]:
            raise ValueError(f"Header mismatch in {filename}")
        scores = {}
        for key, frame in inputs.items():
            x, y = frame.drop(columns="classification"), frame.classification
            start = perf_counter()
            dynamic, details = select(method, x, y)
            duration = perf_counter() - start
            masks[key].append(dynamic)
            scores[key] = details
            result[key] = dict(seconds=duration, evidence=details)
            for branch, columns in (("dynamic", dynamic), ("published", names)):
                out = directory / key / branch / filename
                info = export(out, x, y, columns, release)
                result[key][branch] = info
                if branch == "published" and (not info["labels_equal"] or info["over_half_9dp"]
                                              or (key == "A" and info["max_abs"] != 0)):
                    raise ValueError(f"Unexpected published projection difference {key} {method}")
            if key == "A" and replay:
                stored, exported = replay[method]
                result["original"] = dict(dynamic=stored, selection_equal=stored == dynamic,
                                          export=compare_dataset(exported, release))
            if method == 4:
                repeated, again = select(method, x, y)
                result[key]["repeated_rf_equal"] = (repeated == dynamic and
                    np.array_equal(details["ranks"], again["ranks"]) and
                    all(np.array_equal(v, again["folds"][k]) for k, v in details["folds"].items()))
            print(key, method, len(dynamic), "published", len(names), "seconds", round(duration, 4),
                  "missing", result[key]["dynamic"]["missing"], "extra", result[key]["dynamic"]["extra"],
                  flush=True)
        a, b = scores["A"], scores["B"]
        result["precision"] = dict(same_selection=masks["A"][-1] == masks["B"][-1])
        for field in ("scores", "p_values", "ranks"):
            if field in a:
                result["precision"][field] = float(np.max(np.abs(np.subtract(a[field], b[field]))))
        if method == 5:
            result["precision"]["same_steps"] = a["subsets"] == b["subsets"]
        summary["methods"][method] = result
    summary["overlap"] = {k: overlap(v) for k, v in masks.items()}
    save(directory / "verification.json", summary)
    for key, frame in inputs.items():
        chart(frame.drop(columns="classification"), key, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase3", required=True)
    parser.add_argument("--replay", help="Read a completed local replay only")
    args = parser.parse_args()
    folder = new_run("features")
    with warnings.catch_warnings(record=True) as log:
        try:
            execute(folder, args.phase3, args.replay)
        except Exception:
            save(folder / "failure.json", traceback.format_exc())
            raise
        finally:
            save(folder / "warnings.json", [str(w.message) for w in log])
            seal(folder)
