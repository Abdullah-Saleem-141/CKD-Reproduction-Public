"""Private smoke checks and an explicit, resumable Phase 5 execution entry point."""
import argparse
import json
import re
import sys
import traceback
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ml_ckdp.data import load_raw
from ml_ckdp.evaluation import split_inventory
from ml_ckdp.evidence import (DATA, ROOT, RUNS, code_hashes, digest, environment,
                              new_run, original, save, timestamp)
from ml_ckdp.experiments import configurations, evaluate, manifest_text, screening_rank
from ml_ckdp.feature_selection import PUBLISHED
from ml_ckdp.models import MAIN, inventory
from ml_ckdp.preprocessing import clean_raw

MANIFEST = ROOT / "configs/experiment_manifest.csv"
PROBES = [f"screen-D1-10-{model}" for model in ("SVM", "LR", "KNN")]
SMOKE = PROBES + [f"holdout-D1-70-{model}" for model in MAIN] + ["screen-D3-10-NB", "cv-D6-10-DT"]


def load_data(track, features, source):
    raw = DATA / "kidney_disease.csv"
    hashes = {"raw": original(raw)}
    x, y = clean_raw(load_raw(raw))
    if track == "corrected":
        if features or source:
            raise ValueError("Corrected track accepts raw data only")
        return {k: x for k in PUBLISHED}, y, hashes
    if source not in ("A", "B") or not re.fullmatch(r"features_\d{8}T\d{12}Z", features or ""):
        raise ValueError("Specify the independent feature run and input A or B")
    folder = RUNS / features
    report = json.loads((folder / "verification.json").read_text(encoding="utf-8"))
    if report["inputs"]["raw"] != hashes["raw"]:
        raise ValueError("Raw release mismatch")
    hashes["verification"] = digest(folder / "verification.json")
    frames = {}
    for k, names in PUBLISHED.items():
        path = folder / source / "published" / f"Dataset_{k}.csv"
        info = report["methods"][str(k)][source]["published"]
        hashes[path.name] = digest(path)
        if hashes[path.name] != info["sha256"] or info["over_half_9dp"]:
            raise ValueError("Selected dataset changed or failed precision verification")
        frame = pd.read_csv(path, float_precision="round_trip")
        if list(frame.columns) != names + ["label"] or not frame.label.equals(y):
            raise ValueError("Unexpected published schema or labels")
        frames[k] = frame[names]
    return frames, y, hashes


def prepare(args, plan, hashes, splits):
    signature = dict(track=args.track, source=args.source, features=args.features, mode=args.mode,
                     ids=plan, inputs=hashes, code=code_hashes(), packages=environment(),
                     manifest=digest(MANIFEST))
    if args.resume:
        if not re.fullmatch(r"experiments_\d{8}T\d{12}Z", args.resume):
            raise ValueError("Expected experiment run ID")
        folder = RUNS / args.resume
        saved = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
        if saved["signature"] != signature or any(digest(folder / name) != value
                                                 for name, value in saved["evidence"].items()):
            raise ValueError("Inputs, code, settings or evidence changed. Start a new run.")
    else:
        folder = new_run("experiments")
        save(folder / "parameters.json", inventory())
        save(folder / "splits.json", splits)
        evidence = {name: digest(folder / name) for name in ("parameters.json", "splits.json")}
        save(folder / "plan.json", dict(signature=signature, evidence=evidence))
    return folder


def checkpoint(folder, key, compute):
    """Only a hashed success marker permits skipping. Keep failed attempts for review."""
    marker = folder / (key + ".done.json")
    if marker.exists():
        record = json.loads(marker.read_text(encoding="utf-8"))
        if digest(folder / record["file"]) != record["sha256"]:
            raise ValueError("Corrupt result. Start a new run.")
        return record["summary"], "verified"
    path = folder / f"{key}_{timestamp()}.json"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = compute()
            result["warnings"] = [str(w.message) for w in caught]
            save(path, result)
        except Exception:
            save(folder / f"{key}_{timestamp()}.failure.json",
                 dict(error=traceback.format_exc(), warnings=[str(w.message) for w in caught]))
            raise
    summary = dict(fits=len(result["folds"]), seconds=result["elapsed_seconds"],
                   accuracy=result["aggregate"]["accuracy"]["mean"],
                   auc=result["aggregate"]["auc"]["mean"], warnings=len(caught),
                   screening_error=result["screening_error"], probe=result["first_fold_only"])
    save(marker, dict(file=path.name, sha256=digest(path), summary=summary))
    return summary, "completed"


def run(args):
    if MANIFEST.read_text(encoding="utf-8") != manifest_text():
        raise ValueError("Manifest differs from implementation")
    rows = {row["id"]: row for row in configurations()}
    plan = {"smoke": SMOKE, "selected": args.ids, "full": list(rows)}[args.mode]
    if not plan or len(set(plan)) != len(plan) or not set(plan) <= rows.keys():
        raise ValueError("Supply unique manifest IDs")
    if args.ids and args.mode != "selected":
        raise ValueError("--ids requires --mode selected")
    if args.mode != "smoke" and not args.phase5_approved:
        raise ValueError("Only smoke checks are enabled before Phase 5 approval")
    frames, y, hashes = load_data(args.track, args.features, args.source)
    splits = split_inventory(y)
    folder = prepare(args, plan, hashes, splits)
    summaries, failures = {}, []
    for number, key in enumerate(plan, 1):
        row = rows[key]
        parts = splits[f"{row['protocol']}-{row['setting']}"]
        probe = args.mode == "smoke" and key in PROBES

        def compute():
            return evaluate(row, frames[row["dataset"]], y, parts,
                            corrected=args.track == "corrected", probe=probe)

        try:
            summaries[key], status = checkpoint(folder, key, compute)
            print(number, "/", len(plan), key, status, summaries[key], flush=True)
        except Exception:
            failures.append(key)
            print(key, "FAILED", traceback.format_exc(), flush=True)
    errors = {key: r["screening_error"] for key, r in summaries.items() if r["screening_error"] is not None}
    report = dict(mode=args.mode, track=args.track, source=args.source, results=summaries,
                  failures=failures, ranking=screening_rank(errors) if len(errors) == 63 else None)
    save(folder / f"summary_{timestamp()}.json", report)
    print("Fits recorded", sum(item["fits"] for item in summaries.values()), "failures", failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("faithful", "corrected"), default="faithful")
    parser.add_argument("--features", help="Local features run ID for the faithful track")
    parser.add_argument("--source", choices=("A", "B"))
    parser.add_argument("--mode", choices=("smoke", "selected", "full"), default="smoke")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--resume", help="Recheck completed results and retry unresolved IDs")
    parser.add_argument("--phase5-approved", action="store_true")
    run(parser.parse_args())
