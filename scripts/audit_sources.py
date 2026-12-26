"""Phase A. Check source settings as data and optionally recount the archived primary results."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from audit_phase7 import primary_pdf
from check_inputs import verify
from ml_ckdp.feature_selection import PUBLISHED
from ml_ckdp.models import inventory
from ml_ckdp.preprocessing import CATEGORIES, MEAN_COLUMNS, MODE_COLUMNS
from paper_targets import targets
from source_evidence import SOURCE, audit_statistics, stored


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assignment(tree, name):
    node, = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    return node.value


def constructors(tree):
    mapping = assignment(tree, "classifiers")
    settings = {}
    for call in mapping.values:
        require(isinstance(call, ast.Call) and not call.args, "Unexpected classifier expression")
        name = ast.unparse(call.func).split(".")[-1]
        require(name not in settings, "Duplicate " + name)
        settings[name] = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    return settings


def check_notebooks():
    """Parse all code cells. Never import a notebook, evaluate a call or access its paths."""
    books, versions = {}, Counter()
    for path in sorted(SOURCE.glob("*.ipynb")):
        book = json.loads(path.read_bytes())
        versions[book["metadata"]["language_info"]["version"]] += 1
        books[path.stem] = [ast.parse("".join(c["source"])) for c in book["cells"]
                            if c["cell_type"] == "code"]
    require(len(books) == 12, "Notebook coverage")
    prep = books["Preprocessing"]
    for index, variable, columns in [(4, "columns_to_encode", CATEGORIES),
                                     (9, "columns_with_nulls1", MODE_COLUMNS),
                                     (9, "columns_with_nulls2", MEAN_COLUMNS)]:
        require(ast.literal_eval(assignment(prep[index-1], variable)) == list(columns), variable)
    selectors = books["Feature Selection"]
    for d, cell in enumerate((8, 10, 12, 14, 17, 20), 2):
        call, = [node for node in ast.walk(selectors[cell-1]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "difference"]
        require(ast.literal_eval(call.args[0]) == PUBLISHED[d], f"D{d} fixed export")
    for d, fields in PUBLISHED.items():
        with (ROOT / "datasets" / f"Dataset_{d}.csv").open(encoding="utf-8-sig") as f:
            require(next(csv.reader(f)) == fields + ["label"], f"D{d} header")

    holdouts = []
    for d in range(1, 8):
        cells = books[f"Classification with Train Test Split (Dataset {d})"]
        tree = ast.Module(body=[n for c in cells for n in c.body], type_ignores=[])
        path = assignment(tree, "data").args[0]
        require(path.value.endswith(f"/Dataset_{d}.csv"), f"D{d} input")
        path.value = "DATASET"  # Normalize only the parsed in-memory path for comparison.
        holdouts.append(tree)
    require(len({ast.dump(t) for t in holdouts}) == 1, "Holdout notebooks differ beyond paths")
    screen = books["Classifer Selection"][0]
    cv = books["Classification with K Fold Cross Validation"][0]
    catalog = inventory()
    for protocol, tree in [("screen", screen), ("holdout", holdouts[0]), ("cv", cv)]:
        expected = {v["estimator"]: v["explicit"] for k, v in catalog.items()
                    if k.startswith(protocol + "-")}
        require(constructors(tree) == expected, protocol + " classifier settings")
    require(ast.literal_eval(assignment(cv, "k_folds")) == [10, 20, 30], "CV settings")
    require(ast.literal_eval(assignment(holdouts[0], "split_ratios")) == [.7, .8, .9], "Holdouts")
    require(ast.unparse(assignment(screen, "skf")) == "KFold(n_splits=10)", "Screen folds")
    require(ast.unparse(assignment(cv, "kf")) == "KFold(n_splits=k, shuffle=True, random_state=42)",
            "Main folds")
    split, = [n for n in ast.walk(holdouts[0]) if isinstance(n, ast.Call)
              and ast.unparse(n.func) == "train_test_split"]
    require(ast.unparse(split) == "train_test_split(X, y, test_size=1 - ratio, random_state=42)",
            "Holdout split expression")
    return dict(code_cells={k: len(v) for k, v in books.items()}, python=versions,
                classifier_settings=len(catalog), distinct_normalized_holdouts=1,
                fixed_exports_checked=6, ordered_headers=len(PUBLISHED), statistics=audit_statistics())


def chart_digest(data):
    """Canonicalize the two figures in printed panel, dataset and legend order."""
    index = {(int(r["figure"]), int(r["setting"]), int(r["dataset"])): r for r in data}
    require(len(index) == len(data) == 42, "Duplicate or missing figure row")
    lines = []
    for setting in (10, 20, 30, 80, 90, 70):
        figure, scale = (2, 100) if setting <= 30 else (3, 1000)
        for d in range(1, 8):
            row = index[figure, setting, d]
            numbers = [Fraction(row[m]) * scale for m in "AdaB DT GB NB RF SVM XGB".split()]
            lines.append(" ".join(map(str, numbers)))
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()


def references():
    # Independent manual read of the 294 printed bars on pages 6 and 9, 14 Dec 2026.
    # Only a digest is stored here. No prediction code imports this module.
    digest = chart_digest(rows(ROOT / "configs/paper_figures.csv"))
    require(digest == "39d90bea87f9e10155da99d0a4d33e6e67ba8979720f82c77148619306b28e1c",
            "Chart values differ from the visual transcription")
    paper, all_targets = primary_pdf(), targets()
    displays = stored()
    comparisons = rows(ROOT / "reports/phase5/comparisons.csv")
    indexed = {(r["id"], r["metric"]): r for r in comparisons}
    require(len(indexed) == len(comparisons) == 2415, "Comparison grid")
    require(all(all_targets[k] == v for k, v in paper.items()), "Primary header extraction")
    for k, (table, page, literal) in all_targets.items():
        row = indexed[k]
        require((row["table"], int(row["page"]), row["published"]) == (table, page, literal),
                "Paper reference " + k[0])
        require(row["stored_display"] == displays.get(k, ""), "Notebook reference " + k[0])
    require(displays.keys() <= indexed.keys(), "Unknown notebook key")
    off_grid = [key for (key, _), (table, _, value) in paper.items()
                if table == "T3" and (Fraction(value)*400).denominator != 1]
    return dict(primary_pdf_cells=len(paper), paper_cells=len(all_targets), chart_cells=294,
                chart_sha256=digest,
                notebook_displays=len(displays), off_screening_grid=off_grid), paper, indexed


def primary_metric(fold, screening):
    """Exact error or empirical AUC. A tied positive-negative pair earns half a win."""
    truth = fold["truth"]
    require(truth and set(truth) <= {0, 1}, "Expected binary outcomes")
    if screening:
        require(set(fold["predictions"]) <= {0, 1}, "Expected binary predictions")
        errors = sum(y != pred for y, pred in zip(truth, fold["predictions"], strict=True))
        return Fraction(errors, len(truth))
    require(fold["score_type"] == "probability" and set(truth) == {0, 1}, "AUC inputs")
    by_class = [[], []]
    for label, score in zip(truth, fold["scores"], strict=True):
        require(0 <= score <= 1, "Invalid probability")
        by_class[label].append(score)
    negatives, positives = by_class
    twice_wins = sum(2 if p > n else int(p == n) for p in positives for n in negatives)
    return Fraction(twice_wins, 2 * len(positives) * len(negatives))


def agreement(measured, literal, table):
    """Test rational equality, then the half-up interval, then one percentage point."""
    target = Fraction(literal)
    if measured == target:
        return "exact"
    half = Fraction(1, 2 * 10**{"T3": 4, "T5": 2, "T9": 3}[table])
    if target - half <= measured < target + half:
        return "rounded"
    return "approximate" if abs(measured - target) <= Fraction(1, 100) else "mismatch"


def recount(study, paper, comparisons):
    """Use the archived primary predictions only. No new estimator fits or stored score means."""
    plan = json.loads((study / "plan.json").read_bytes())
    inventory_path = ROOT / "reports/phase5/inventory.json"
    require(fingerprint(study / "plan.json") == json.loads(inventory_path.read_bytes())["plan"],
            "Published study plan hash")
    require(set(plan["ids"]["A"]) == {key for key, metric in paper}, "Primary coverage")
    totals, by_table, by_dataset = Counter(), {}, Counter()
    fits = 0
    for (key, metric), (table, _, literal) in paper.items():
        marker = json.loads((study / "A" / (key + ".done.json")).read_bytes())
        require(re.fullmatch(re.escape(key) + r"_\d{8}T\d{12}Z\.json", marker["file"]), key)
        path = study / "A" / marker["file"]
        require(fingerprint(path) == marker["sha256"], "Checkpoint hash " + key)
        record = json.loads(path.read_bytes())
        folds = record["folds"]
        protocol, dataset, setting, _ = key.split("-")
        require(record["configuration"]["id"] == key and record["group"] == "A"
                and len(folds) == (1 if protocol == "holdout" else int(setting)), "Fit count " + key)
        fits += len(folds)
        value = sum(primary_metric(f, metric == "error") for f in folds) / len(folds)
        status = agreement(value, literal, table)
        row = comparisons[key, metric]
        require(math.isclose(float(row["reproduced"]), float(value), rel_tol=0, abs_tol=1e-12)
                and status == row["status"], "Recount disagreement " + key)
        totals[status] += 1
        by_table.setdefault(table, Counter())[status] += 1
        if status == "mismatch":
            by_dataset[dataset] += 1
    return dict(study=study.name, plan_sha256=fingerprint(study / "plan.json"),
                archived_fits=fits, agreement=totals, by_table=by_table, mismatches=by_dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Also check private study01 predictions")
    args = parser.parse_args()
    report = dict(pinned_inputs=verify(ROOT), notebooks=check_notebooks())
    report["references"], paper, comparisons = references()
    if args.archive:
        report["primary"] = recount(ROOT / "results/phase5/study01", paper, comparisons)
    report["sha256"] = {name: fingerprint(ROOT / name) for name in (
        "reference/research paper.pdf", "docs/inputs.sha256", "configs/experiment_manifest.csv",
        "configs/paper_figures.csv", "requirements.txt", "reports/phase5/comparisons.csv",
        "reports/phase5/aggregates.csv", "scripts/audit_sources.py")}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
