"""Build public discrepancy evidence from private checkpoints and isolated diagnostic fits."""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
from audit_phase7 import exhaustive
from audit_sources import agreement, fingerprint, primary_metric, references, require, rows
from check_inputs import verify
from check_phase5_reports import public_check

STUDY = ROOT/"results/phase5/study01"
REPORT = ROOT/"reports/phase5"
METHOD = ["Pearson", "Chi-square", "Variance", "RFECV", "SFS", "Lasso", "Ridge"]


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def check_observations(item, data, archived, version):
    """Recompute each diagnostic from its own observations, including array controls."""
    key = item["id"]
    config = archived["configuration"]
    require(config == data["configuration"] and config["id"] == key
            and archived["numpy_initial"] == data["initial"], key+" settings")
    failed = len(data["failures"])
    expected = list(range(1, config["fits"]+1))
    if failed:
        require(version == "1.3.0" and config["model"] == "KNN" and not data["folds"]
                and item["measured"] is None and [f["fold"] for f in data["failures"]] == expected
                and [c["fold"] for c in data["array_controls"]] == expected, key+" failure scope")
    else:
        require(not data["array_controls"] and item["array_error"] is None, key+" extra controls")
    observed = data["array_controls"] if failed else data["folds"]
    require(len(observed) == config["fits"] and len(data["warnings"]) == item["warnings"],
            key+" diagnostic coverage")
    values = []
    for fold, old in zip(observed, archived["folds"], strict=True):
        require(all(fold[k] == old[k] for k in ("rows", "truth", "predictions")), key+" alignment")
        if not failed:
            require(fold["features"] == old["features"], key+" feature order")
        values.append(primary_metric(fold, config["protocol"] == "screen"))
    reported = item["array_error"] if failed else item["measured"]
    require(abs(float(mean(values))-reported) < 1e-12, key+" diagnostic metric")


def checkpoint(key):
    marker = read(STUDY/"A"/(key+".done.json"))
    require(re.fullmatch(re.escape(key)+r"_\d{8}T\d{12}Z\.json", marker["file"]), "Checkpoint name")
    path = STUDY/"A"/marker["file"]
    require(fingerprint(path) == marker["sha256"], key)
    return read(path), marker["sha256"]


def check_probe(name, version):
    require(Path(name).name == name and name.startswith("probe_"+version+"_"), "Probe name")
    folder = ROOT/"results/step1"/name
    plan = read(folder/"plan.json")
    hashes = read(folder/"hashes.json")
    require(set(hashes) == {"plan.json", "summary.json", *(k+".json" for k in plan["ids"])},
            "Diagnostic coverage")
    require(all(re.fullmatch(r"(?:cv|screen|holdout)-D[1-7]-\d+-[A-Za-z]+", key)
                for key in plan["ids"]), "Invalid probe key")
    for path, expected in hashes.items():
        require(fingerprint(folder/path) == expected, "Modified probe")
    require(plan["splits"] == fingerprint(STUDY/"splits.json"), "Different partitions")
    require(plan["environment"]["packages"]["scikit-learn"] == version, "Probe version")
    records = read(folder/"summary.json")["results"]
    require(len(records) == 41 and plan["ids"] == [r["id"] for r in records], "Probe IDs")
    for item in records:
        data = read(folder/(item["id"]+".json"))
        archived, sha = checkpoint(item["id"])
        d = archived["configuration"]["dataset"]
        require(data["checkpoint"] == sha and
                data["input_sha256"] == fingerprint(ROOT/"datasets"/f"Dataset_{d}.csv"), "Probe inputs")
        check_observations(item, data, archived, version)
        item["evidence_sha256"] = hashes[item["id"]+".json"]
        require(len(data["folds"]) == item["completed"] and len(data["failures"]) == item["failed"],
                "Probe counts")
        for fail in data["failures"]:
            require("Flags" in fail["error"] and "c_contiguous" in fail["error"]
                    and "line 99," in fail["error"] and "line 471," in fail["error"], "KNN signature")
    return {r["id"]:r for r in records}, plan


def ceiling(cells):
    """Direct pairwise oracle. Compare against enumeration of assignments and orders."""
    pos, neg = map(sum, zip(*cells))
    require(pos and neg, "AUC requires both classes")
    correct = sum(max(a, b) for a, b in cells)
    ties = sum(a*b for a, b in cells)
    wins = sum(max(a*d, c*b) for i, (a,b) in enumerate(cells) for c,d in cells[i+1:])
    result = Fraction(correct, pos+neg), Fraction(2*wins+ties, 2*pos*neg)
    require(tuple(map(float, result)) == exhaustive(cells), "Enumeration disagreement")
    return result


def d6_bounds(index):
    data = rows(ROOT/"datasets/Dataset_6.csv")
    pairs = [(2*int(float(r["htn_le"]))+int(float(r["dm_le"])), int(r["label"])) for r in data]
    splits = read(STUDY/"splits.json")
    partition_rows, limits, comparisons = [], {}, []
    for split, blocks in splits.items():
        if split.startswith("screen"):
            continue
        values = []
        for i, block in enumerate(blocks, 1):
            counts = Counter(pairs[j] for j in block["test"]["rows"])
            cells = [(counts[k,1], counts[k,0]) for k in range(4)]
            acc, auc = ceiling(cells)
            values.append((acc, auc))
            partition_rows.append(dict(split=split, fold=i, n=sum(counts.values()),
                accuracy=str(acc), auc=str(auc), max_accuracy=float(acc), max_auc=float(auc)))
        limits[split,"accuracy"], limits[split,"auc"] = map(mean, zip(*values))
    for (key, metric), r in index.items():
        if metric not in ("accuracy","auc") or r["dataset"] != "6":
            continue
        protocol, _, setting, _ = key.split("-")
        limit = limits[protocol+"-"+setting,metric]
        half = Fraction(1, 200 if protocol == "cv" else 2000)
        margin = Fraction(r["published"])-limit-half
        require(math.isclose(float(limit), float(r["ceiling"]), rel_tol=0, abs_tol=1e-12)
                and (margin > 0) == (r["above_bound"] == "True"), key+" limit")
        comparisons.append(dict(id=key, metric=metric, reference=r["table"], page=r["page"],
            published=r["published"], measured=r["reproduced"], ceiling=float(limit),
            half_unit=float(half), excess_after_rounding=float(margin), exceeds=margin > 0))
    require(len(partition_rows)==63 and len(comparisons)==84, "D6 scope")
    return partition_rows, comparisons


def diagnostic_auc(folds):
    """Sensitivity to averaging and to using predicted labels as scores."""
    combined = {name:sum([f[name] for f in folds], []) for name in ("scores","truth","predictions")}
    combined["score_type"] = "probability"
    weighted = sum(primary_metric(f, False)*len(f["truth"]) for f in folds)/len(combined["truth"])
    hard = mean(primary_metric(dict(f, scores=f["predictions"]), False) for f in folds)
    return dict(pooled_auc=float(primary_metric(combined, False)), weighted_auc=float(weighted),
                hard_label_auc=float(hard))


def classify(row, index, probe):
    key = row["id"]
    if row["dataset"] == "6":
        require(row["above_bound"] == "True", key)
        return ("C", "Conditional conflict with the two-feature score ceiling",
                "d6_comparisons.csv and d6_partitions.csv", "Historical fit inputs and protocol unknown")
    if row["model"] == "KNN":
        require(probe["failed"] == 10 and row["stored_display"] == "NaN", key)
        return ("D", "1.3.0 DataFrame scoring failed on all folds. 1.2.2 succeeded",
                "C1 traceback and array control. Printed error also off 1/400 grid",
                "Effect on scoring demonstrated. Origin of finite paper number unknown")
    if row["table"] == "T3":
        if row["model"] in ("LR", "NB"):
            other = "NB" if row["model"] == "LR" else "LR"
            opposite = index[key.rsplit("-",1)[0]+"-"+other, "error"]["stored_display"]
            note = "Opposite notebook column "+opposite+". Header swap alone " + (
                "matches this cell" if opposite == row["published"] else "does not match this cell")
        else:
            note = "C2 agrees with the repeated GB error. No explicit model seed"
        return ("H", "Paper and C2 display differ", note, "No verified historical ranking or edit history")
    if row["model"] == "NB":
        note = "Independent Gaussian likelihood and both library trials agree with A"
    elif row["table"] == "T5":
        note = "Unseeded DT replay with archived NumPy state agrees with A"
    else:
        note = "Fixed split and constructor seed 42. Direct CSV refit agrees with A"
    return ("H", "Historical cause unresolved", note,
            "No archived author probabilities, exact input chain or complete package lock")


def build(base, alternate, paper, index):
    ledger, counts, grid = [], Counter(), []
    precision = {r["id"]:r for r in rows(REPORT/"precision_effect.csv")}
    for (key, metric), (table, page, literal) in paper.items():
        row = index[key,metric]
        old, sha = checkpoint(key)
        folds = old["folds"]
        value = mean(primary_metric(f, table == "T3") for f in folds)
        status = agreement(value, literal, table)
        require(status == row["status"] and abs(float(value)-float(row["reproduced"])) < 1e-12, key)
        counts[status] += 1
        target = Fraction(literal)
        if table == "T3" and (target*400).denominator != 1:
            grid.append(dict(id=key, published=literal, implied_errors=float(target*400),
                lower_error=math.floor(target*400)/400, upper_error=math.ceil(target*400)/400,
                notebook=row["stored_display"], actual=float(value), agreement=status))
        if status != "mismatch":
            continue
        protocol, dataset, setting, model = key.split("-")
        p = base.get(key, {})
        q = alternate.get(key, {})
        if dataset != "D6":
            for item in (p,q):
                test = item["measured"] if not item["failed"] else item["array_error"]
                require(abs(test-float(value)) < 1e-12 and not item["changed_labels"], key+" probe")
        category, cause, evidence, uncertainty = classify(row, index, q)
        delta = abs(target-value)
        sensitivity = diagnostic_auc(folds) if metric=="auc" else {}
        cfg = old["configuration"]
        ledger.append(dict(id=key, page=page, reference=table, dataset=dataset,
            selector=METHOD[int(dataset[1:])-1], model=model, protocol=protocol, setting=setting,
            split_seed=cfg["split_seed"], model_seed=cfg["model_seed"], fits=len(folds),
            metric=metric, published=literal, reproduced=float(value), exact_fraction=str(value),
            absolute_difference=float(delta), relative_difference=float(delta/target) if target else None,
            notebook=row["stored_display"], full_precision_B=precision[key]["B_"+metric],
            ceiling=row["ceiling"], pooled_auc=sensitivity.get("pooled_auc"),
            weighted_auc=sensitivity.get("weighted_auc"), hard_label_auc=sensitivity.get("hard_label_auc"),
            sklearn_122=p.get("measured"), sklearn_130=q.get("measured"),
            failed_130=q.get("failed"), array_control=q.get("array_error"),
            max_nb_probability_delta=p.get("nb_max_error"), classification=category,
            classification_scope={"C":"conditional bound", "D":"scoring failure only",
                                  "H":"numerical gap unresolved"}[category],
            confirmed_finding=cause, historical_cause="Unknown", supporting_evidence=evidence,
            checkpoint_sha256=sha, probe_122_sha256=p.get("evidence_sha256"),
            probe_130_sha256=q.get("evidence_sha256"), correction="No observed-value change",
            after_review=float(value), remaining_uncertainty=uncertainty, final_status=status))
    others = {r["id"] for r in ledger if r["dataset"]!="D6"}
    require(set(base)==set(alternate)==others, "Uninvestigated case")
    return ledger, grid, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("compat")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    verify(ROOT)
    public_check(REPORT)
    refs, paper, index = references()
    base, initial = check_probe(args.baseline, "1.2.2")
    alternate, second = check_probe(args.compat, "1.3.0")
    for plan in (initial, second):
        require(plan["parameters"] == read(STUDY/"parameters.json"), "Changed estimator parameters")
        require(plan["code"] == initial["code"], "Changed refit code")
    require({**initial["environment"]["packages"], "scikit-learn":"1.3.0"} ==
            second["environment"]["packages"], "Other package changed")
    partitions, d6 = d6_bounds(index)
    ledger, grid, counts = build(base, alternate, paper, index)
    output = args.destination
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"d6_partitions.csv", partitions)
    write_csv(output/"d6_comparisons.csv", d6)
    write_csv(output/"screening_grid.csv", grid)
    write_csv(output/"NUMERICAL_DISCREPANCY_AUDIT.csv", ledger)
    summary = dict(references=refs, agreement=counts, classes=Counter(r["classification"] for r in ledger),
        by_dataset=Counter(r["dataset"] for r in ledger), d6_exceeded=sum(r["exceeds"] for r in d6),
        probes={name: dict(packages=plan["environment"]["packages"], code=plan["code"],
            parameters=plan["parameters"], completed=sum(r["completed"] for r in probe.values()),
            failed=sum(r["failed"] for r in probe.values()), warnings=sum(r["warnings"] for r in probe.values()))
            for name,plan,probe in [(args.baseline,initial,base),(args.compat,second,alternate)]})
    with (output/"investigation.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(counts, summary["classes"], summary["by_dataset"], "D6", summary["d6_exceeded"])


if __name__ == "__main__":
    main()
