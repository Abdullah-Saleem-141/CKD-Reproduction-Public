"""Reconstruct the faithful preprocessing track and compare independent CSVs."""
import argparse
import json
import logging
import platform
import re
import sys
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ml_ckdp.data import load_raw
from ml_ckdp.preprocessing import FEATURES, MEAN_COLUMNS, MODE_COLUMNS, TARGET_CODES, faithful
from ml_ckdp.verification import compare, describe

DATA = ROOT / "datasets"
RESULTS = ROOT / "results/preprocessing"
STAGES = ("PreProcessed", "MinMax")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    """Require the pinned raw release and both comparison files."""
    paths = [DATA / f"{name}.csv" for name in ("kidney_disease", *STAGES)]
    manifest = {}
    for line in (ROOT / "docs/inputs.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        manifest[ROOT / name] = expected
    if any(digest(p) != manifest[p] for p in paths):
        raise ValueError("Input fingerprint changed")
    return {p.name: manifest[p] for p in paths}


def read_baseline(run_id, raw_hash):
    """Read only a successful, explicitly named replay. Never execute it here."""
    if not re.fullmatch(r"original_\d{8}T\d{12}Z", run_id):
        raise ValueError("Invalid original run ID")
    directory = RESULTS / run_id
    meta = json.loads((directory / "cells.json").read_text(encoding="utf-8"))
    if meta["status"] != "complete" or meta["raw_sha256"] != raw_hash:
        raise ValueError("Incomplete baseline or different raw input")
    frames = {}
    for stage in STAGES:
        path = directory / f"{stage}.csv"
        if digest(path) != meta["outputs"][path.name]:
            raise ValueError("Baseline export changed")
        frames[stage] = pd.read_csv(path, float_precision="round_trip")
    return frames


def missing_plot(missing, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    counts = missing.sort_values()
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    colors = ["#12655d" if c in MEAN_COLUMNS else "#735199" for c in counts.index]
    bars = ax.barh(counts.index, counts, color=colors)
    ax.bar_label(bars, padding=4, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.15)
    ax.set_title("Missing values before imputation · 400 records", loc="left")
    ax.set_xlabel("Missing records per feature")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend([bars[list(counts.index).index(c)] for c in ("age", "sg")],
              ["Mean", "Mode"], frameon=False, loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(directory, original_id):
    fingerprint = inputs()
    raw = load_raw(DATA / "kidney_disease.csv")
    result = faithful(raw)
    export_dir = DATA / "processed" / directory.name
    export_dir.mkdir(parents=True)
    raw_stats = describe(raw.mask(raw == ""))
    raw_stats["cells_with_whitespace_or_question_mark"] = {
        name: int(raw[name].str.contains(r"[ \t?]").sum()) for name in raw
    }
    before = result.before_imputation
    missing = before.isna().sum()
    logging.info("Loaded %d records, %d missing predictor values", len(raw), missing.sum())
    scaler = result.scaler
    sources = [Path(__file__), *sorted((ROOT / "src/ml_ckdp").glob("*.py"))]
    report = {
        "run_id": directory.name, "track": "faithful_regenerated", "command": sys.orig_argv,
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "packages": {k: version(k) for k in
                                     ("numpy", "pandas", "scikit-learn", "matplotlib")}},
        "source_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        "fit_scope": "all 400 rows", "seed": None, "inputs_sha256": fingerprint,
        "raw": raw_stats, "predictors": FEATURES, "target_map": TARGET_CODES,
        "encoding": result.mappings, "mean_columns": MEAN_COLUMNS, "mode_columns": MODE_COLUMNS,
        "missing_before_fill": missing.to_dict(), "fill": result.fill,
        "scaler": {"parameters": scaler.get_params(), **{
            attr: dict(zip(FEATURES, getattr(scaler, attr).tolist()))
            for attr in ("data_min_", "data_max_", "scale_", "min_")}},
        "baseline_id": original_id, "stages": {},
    }
    originals = read_baseline(original_id, fingerprint["kidney_disease.csv"]) if original_id else {}
    for stage, frame in zip(STAGES, (result.preprocessed, result.normalized)):
        path = export_dir / f"{stage}.csv"
        frame.to_csv(path, index=False, mode="x", lineterminator="\n")
        actual = pd.read_csv(path, float_precision="round_trip")
        pd.testing.assert_frame_equal(frame, actual, check_exact=True)
        release = pd.read_csv(DATA / path.name, float_precision="round_trip")
        differences = compare(actual, release, stage, before)
        summary = {"reconstructed": describe(actual), "released": describe(release),
                   "path": path.relative_to(ROOT).as_posix(), "sha256": digest(path),
                   "vs_release": differences}
        if originals:
            original = originals[stage]
            summary["original"] = describe(original)
            summary["vs_original"] = compare(actual, original, stage, before, released=False)
            summary["original_vs_release"] = compare(original, release, stage, before)
            logging.info("%s vs original: %d differences on %d shared cells", stage,
                         summary["vs_original"]["different"], summary["vs_original"]["shared_cells"])
        report["stages"][stage] = summary
        logging.info("%s %s vs %s, %s exact of %s shared cells, max absolute delta %.12g",
                     stage, actual.shape, release.shape, differences["exact"],
                     differences["shared_cells"], differences["max_absolute_difference"])
    if inputs() != fingerprint:
        raise RuntimeError("Input integrity failure")
    report["inputs_unchanged"] = True
    missing_plot(missing, directory / "missing.png")
    report["status"] = "complete"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (directory / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                 encoding="utf-8")
    logging.info("Complete. Export directory %s", export_dir.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="Optional existing original_... run ID")
    args = parser.parse_args()
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise SystemExit("Run from the verified project .venv")
    directory = RESULTS / datetime.now(timezone.utc).strftime("faithful_%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(directory / "execution.log", mode="x"),
                                  logging.StreamHandler()])
    logging.captureWarnings(True)
    logging.info("Starting %s", directory.name)
    try:
        run(directory, args.baseline)
    except Exception:
        logging.exception("Preprocessing failed")
        raise


if __name__ == "__main__":
    main()
