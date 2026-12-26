"""Phase 7. Read the local study and paper. Print only aggregates. No notebook execution."""
import csv
import hashlib
import json
import math
import re
import statistics as stats
import sys
from collections import Counter, defaultdict
from itertools import permutations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/phase5"
STUDY = ROOT / "results/phase5/study01"
sys.path.insert(0, str(ROOT / "scripts"))
from check_phase5_reports import grade


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def equal(actual, expected):
    if expected is None:
        return actual is None or actual == ""
    return math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-12)


def object_id(kind, data):
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).digest()


def tree(files):
    """Hash Git directory entries, without adding any content to the Git object store."""
    entries = {}
    for name, path in files.items():
        first, _, rest = name.partition("/")
        if rest:
            entries.setdefault(first + "/", {})[rest] = path
        else:
            entries[first] = path
    data = b""
    for name, value in sorted(entries.items()):
        folder = name.endswith("/")
        mode = b"40000 " if folder else b"100644 "
        sha = tree(value) if folder else object_id("blob", value.read_bytes())
        data += mode + name.rstrip("/").encode() + b"\0" + sha
    return object_id("tree", data)


def originals():
    pins = (ROOT / "docs/inputs.sha256").read_text().splitlines()
    paths = {}
    for line in pins:
        sha, name = line.split("  ", 1)
        path = ROOT / name
        check(hashlib.sha256(path.read_bytes()).hexdigest() == sha, name)
        paths[name] = path
    check(len(pins) == len(paths) == 40, "Missing or duplicate input")
    for repo, expected in [("Source_Code", "f869325581e967467bfdffea2fd282366983de65"),
                           ("Web-App", "4abee59c3f63e0bebb346b05cdb9815c721b125c")]:
        prefix = f"original_source/MLCkd-{repo}-main/"
        files = {n[len(prefix):]: p for n, p in paths.items() if n.startswith(prefix)}
        if repo == "Source_Code":
            files.update({"Datasets/" + p.name: p for p in paths.values()
                          if p.parent == ROOT / "datasets"})
        actual = tree(files).hex()
        check(actual == expected, "Tree mismatch " + actual)
        print(repo, len(files), actual)


def primary_pdf():
    """Use printed headers and row labels directly. Do not use paper_targets' key lists."""
    from paper_targets import extract
    pages = extract("-raw")
    values = {}
    for table, page, height in [(3, 4, 7), (5, 7, 21), (9, 12, 21)]:
        block = pages[page].split(f"Table {table}\n")[-1].splitlines()
        index = 1 if table == 3 else 2
        header = block[index].replace("XgB", "XGB").split()
        columns = header[-(9 if table == 3 else 7):]
        for line in block[index+1:index+1+height]:
            parts = line.replace("XgB", "XGB").split()
            if table == 9:
                model, ratio, *scores = parts
                keys = [f"holdout-D{d.split('_')[1]}-{ratio.split(':')[0]}-{model}"
                        for d in columns]
            else:
                if parts[0].startswith("Dataset_"):
                    dataset = parts.pop(0).split("_")[1]
                prefix = "screen-10" if table == 3 else "cv-" + parts.pop(0)
                keys = [prefix.replace("-", f"-D{dataset}-") + "-" + m for m in columns]
                scores = parts
            for key, score in zip(keys, scores, strict=True):
                pair = key, ("error" if table == 3 else "auc")
                check(pair not in values, key)
                values[pair] = (f"T{table}", page, score)
    check(len(values) == 357, "Primary extraction")
    return values


def predictions(fold, screen):
    """Rank-sum AUC with midranks, independent of sklearn and pair-count implementation."""
    truth, predicted = fold["truth"], fold["predictions"]
    tn, fp, fn, tp = np.bincount(2*np.array(truth) + predicted, minlength=4).tolist()
    auc = None
    if not screen:
        from scipy.stats import rankdata
        n = tp + fn
        ranks = rankdata(fold["scores"], method="average")
        auc = (np.dot(ranks, truth) - n*(n+1)/2) / (n*(tn+fp))

    def ratio(a, b):
        return a/b if b else None

    return dict(tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp+tn)/len(truth), auc=auc,
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn), fnr=ratio(fn, tp+fn),
                specificity=ratio(tn, tn+fp), fpr=ratio(fp, tn+fp), f1=ratio(2*tp, 2*tp+fn+fp))


def study_results():
    from check_phase5_reports import public_check, verify
    inventory = public_check(REPORT)
    verify(STUDY / "plan.json", inventory["plan"])
    plan = load(STUDY / "plan.json")
    invocations = list(STUDY.glob("invocation_*.json"))
    check(invocations, "Missing invocation evidence")
    for path in invocations:
        check(load(path)["plan"] == inventory["plan"], "Plan changed")
        summary = load(STUDY / path.name.replace("invocation_", "summary_"))
        check(summary["failures"] == [], "Failed attempts require separate investigation")
    for suffix in ("failure", "partial"):
        check(not any(STUDY.rglob(f"*.{suffix}.json")), "Review " + suffix + " records")
    table = {(r["group"], r["id"]): r for r in rows(REPORT / "aggregates.csv")}
    check(set(table) == {(g, k) for g, ids in plan["ids"].items() for k in ids}, "Grid")
    split = load(STUDY / "splits.json")
    labels = [int(r["classification"].strip() == "ckd") for r in rows(ROOT/"datasets/kidney_disease.csv")]
    undefined, sizes, scores, paired = Counter(), Counter(), {}, {}
    for (group, key), record in table.items():
        folder = STUDY / group
        marker = load(folder / (key + ".done.json"))
        check(re.fullmatch(re.escape(key) + r"_\d{8}T\d{12}Z\.json", marker["file"]), key)
        path = folder / marker["file"]
        verify(path, marker["sha256"])
        result = load(path)
        config = result["configuration"]
        check(result["group"] == group and config["id"] == key and all(
            equal(record[k], v) if k.endswith("_seed") else record[k] == str(v)
            for k, v in config.items()), key)
        protocol, _, setting, _ = key.split("-")
        parts = split[protocol + "-" + setting]
        screen = protocol == "screen"
        measures = defaultdict(list)
        for f, part in zip(result["folds"], parts, strict=True):
            check(f["rows"] == part["test"]["rows"] and
                  f["truth"] == [labels[i] for i in f["rows"]], key)
            sizes[group] += 1
            calculated = predictions(f, screen)
            for time in ("train_seconds", "test_seconds"):
                calculated[time] = f["metrics"][time]
            for metric, value in calculated.items():
                check(equal(f["metrics"][metric], value), key + " " + metric)
                if value is None:
                    undefined[protocol, metric] += 1
                measures[metric].append(value)
        scores[group, key] = {}
        for metric, values in measures.items():
            mean = None if None in values else stats.fmean(values)
            sd = None if None in values or len(values) == 1 else stats.pstdev(values)
            check(equal(record[metric], mean) and equal(record[metric+"_sd"], sd)
                  and int(record[metric+"_missing"]) == values.count(None), key + " summary")
            scores[group, key][metric] = mean
        if screen:
            scores[group, key]["error"] = 1 - scores[group, key]["accuracy"]
            check(equal(record["error"], scores[group, key]["error"]), key)
        if group == "corrected" and key.startswith("holdout-D1-70-"):
            paired[config["model"]] = result["folds"][0]
    print("Outer fits", sizes, "null metrics", undefined)
    for r in rows(REPORT/"repeats.csv"):
        samples = [scores[f"repeat{seed}", r["id"]][r["metric"]] for seed in plan["seeds"]]
        check(equal(r["mean"], stats.mean(samples)) and equal(r["sd"], stats.pstdev(samples)), "Repeats")
    return scores, paired, split


def paired_tests(fits):
    left = fits["RF"]
    for row in rows(REPORT/"paired.csv"):
        other = fits[row["comparison"].split()[-1]]
        check(all(left[k] == other[k] for k in ("truth", "rows"))
              and len(set(left["rows"])) == 121, "Unpaired cases")
        counts = Counter((x == y, z == y) for x, z, y in
                         zip(left["predictions"], other["predictions"], left["truth"], strict=True))
        b, c = counts[True, False], counts[False, True]
        n = b+c
        tail = sum(math.comb(n, i) for i in range(min(b, c)+1)) / 2**n
        p = min(1., 2*tail)
        expected = dict(n=121, both_wrong=counts[False, False], both_right=counts[True, True],
                        rf_only=b, comparator_only=c, p=p, adjusted=min(1., 2*p),
                        accuracy_difference=(b-c)/121)
        check(all(equal(row[k], v) for k, v in expected.items()) and
              row["reject"] == str(p <= .025), "Paired statistics")
        print(row["comparison"], expected)


def exhaustive(cells):
    """Small D6 only. Enumerate all class assignments and all strict score orders."""
    check(1 <= len(cells) <= 4, "Expected up to four binary patterns")
    pos, neg = map(sum, zip(*cells))
    check(pos and neg, "Undefined AUC")
    correct = max(sum(cell[i] for cell, i in zip(cells, choices))
                  for choices in product((0, 1), repeat=len(cells)))
    tied = sum(p*n for p, n in cells)
    wins = max(sum(p * sum(m for _, m in order[i+1:]) for i, (p, _) in enumerate(order))
               for order in permutations(cells))
    return correct/(pos+neg), (2*wins+tied)/(2*pos*neg)


def dataset6(splits):
    data = rows(ROOT/"datasets/Dataset_6.csv")
    check(list(data[0]) == ["htn_le", "dm_le", "label"], "D6 header")
    x = [(float(r["htn_le"]), float(r["dm_le"])) for r in data]
    y = [int(r["label"]) for r in data]
    check(set(x) == set(product([0, 1], repeat=2)) and len(y) == 400, "D6 scope")

    def cells(indices):
        return [(sum(y[i] for i in indices if x[i] == pattern),
                 sum(1-y[i] for i in indices if x[i] == pattern)) for pattern in sorted(set(x))]

    print("D6 (positive,negative) in binary order", cells(range(400)))
    bounds = {}
    saved = {(r["split"], int(r["fold"])): r for r in rows(REPORT/"bounds.csv") if r["dataset"] == "6"}
    perm = np.random.RandomState(42).permutation(400)
    for key, parts in splits.items():
        if key.startswith("screen"):
            continue
        k = int(key.split("-")[1])
        if key.startswith("cv"):
            blocks = [sorted(b) for b in np.array_split(perm, k)]
        else:
            blocks = [list(perm[:math.ceil((1-k/100)*400)])]
        maxima = []
        pooled = []
        for i, (part, block) in enumerate(zip(parts, blocks, strict=True), 1):
            train = part["train"]["rows"]
            check(block == part["test"]["rows"] and sorted(train+block) == list(range(400)), key)
            groups = cells(block)
            pooled.extend(groups)
            pair = exhaustive(groups)
            maxima.append(pair)
            for name, value in zip(("accuracy", "auc"), pair):
                check(equal(saved[key, i]["max_"+name], value), key)
        # Pooling sensitivity: allow the model to vary by fold, even for the same pattern.
        positive, negative = map(sum, zip(*pooled))
        tied = sum(p*n for p, n in pooled)
        between = sum(max(p*m, q*n) for i, (p, n) in enumerate(pooled) for q, m in pooled[i+1:])
        pooled_limit = (between + .5*tied)/(positive*negative)
        for name, values in zip(("accuracy", "auc"), zip(*maxima)):
            bounds[key, name] = stats.mean(values)
        print(key, "accuracy, AUC", *map(stats.mean, zip(*maxima)), "pooled AUC", pooled_limit)
    print("Literal .30 sensitivity", exhaustive(cells(perm[:120])))
    return bounds


def comparisons(scores, bounds):
    from paper_targets import targets
    primary = primary_pdf()
    paper = targets()
    check(all(paper[k] == v for k, v in primary.items()), "PDF header or key")
    counts, all_counts = Counter(), Counter()
    literal = 0
    margins = []
    for row in rows(REPORT/"comparisons.csv"):
        key, metric = row["id"], row["metric"]
        table, page, published = paper.pop((key, metric))
        check((row["table"], int(row["page"]), row["published"]) == (table, page, published), key)
        measured = scores["A", key][metric]
        status, loose = grade(published, measured, table)
        delta = measured - float(published)
        check(equal(row["reproduced"], measured) and equal(row["signed"], delta)
              and equal(row["absolute"], abs(delta)) and status == row["status"]
              and str(loose) == row["literal_agreement"]
              and str(status in ("exact", "rounded")) == row["agreement"], key + " " + metric)
        all_counts[status] += 1
        if (key, metric) in primary:
            literal += loose
            counts[status] += 1
        protocol, dataset, setting, model = key.split("-")
        check((row["dataset"], row["setting"], row["model"]) == (dataset[1:], setting, model), key)
        if dataset == "D6" and metric in ("accuracy", "auc"):
            maximum = bounds[protocol + "-" + setting, metric]
            margin = float(published) - maximum - (.005 if protocol == "cv" else .0005)
            check(equal(row["ceiling"], maximum) and row["above_bound"] == str(margin > 0), key)
            margins.append(margin)
    check(not paper and len(margins) == 84, "Missing comparison")
    print("All", all_counts, "primary", counts, "literal", literal)
    print("D6 above bound", sum(v > 0 for v in margins), "smallest excess", min(margins))


if __name__ == "__main__":
    originals()
    results, pairs, partitions = study_results()
    paired_tests(pairs)
    comparisons(results, dataset6(partitions))
