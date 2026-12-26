"""Join audited predictions to the paper, investigate discrepancies and export only aggregates."""
import argparse
import json
import math
import re
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.contingency_tables import mcnemar

from verify_phase5 import audit, require
from run_phase5 import BASE, ROOT, SEEDS, digest, groups, load_data, read, result
from paper_targets import WIDTHS, targets
from source_evidence import audit_statistics, stored
from ml_ckdp.experiments import screening_rank
from ml_ckdp.models import MODELS


def compare(literal, observed, table):
    """Literal display precision and a stricter common precision within each grid."""
    if observed is None or not math.isfinite(observed):
        return dict(status="unavailable", literal_agreement=None, agreement=None)
    ref = Decimal(literal)
    units = "seconds" if table in ("T6", "T10") else "count" if table == "T7" else "fraction"
    delta = float(observed) - float(ref)
    if abs(delta) < 1e-12:
        delta = 0.
    v = Decimal(str(round(float(observed), 12)))
    quantum = Decimal(1).scaleb(-max(WIDTHS[table], -ref.as_tuple().exponent))
    rounded = v.quantize(quantum, rounding=ROUND_HALF_UP) == ref
    status = "mismatch"
    if delta == 0:
        status = "exact"
    elif rounded:
        status = "rounded"
    elif units == "fraction" and abs(delta) <= .01 + 1e-12:
        status = "approximate"
    return dict(unit=units, signed=delta, absolute=abs(delta),
                points=100*delta if units == "fraction" else None,
                absolute_points=100*abs(delta) if units == "fraction" else None,
                status=status, agreement=rounded,
                literal_agreement=v.quantize(ref, rounding=ROUND_HALF_UP) == ref)


def ceilings(features, splits):
    """Oracle bounds for functions of the released features, not fitted classifiers."""
    frames, y, _ = load_data("faithful", features, "A")
    rows = []
    for d, frame in frames.items():
        for name, parts in splits.items():
            if name.startswith("screen"):
                continue
            for i, part in enumerate(parts, 1):
                ix = part["test"]["rows"]
                rows.append(dict(dataset=d, split=name, fold=i, **bound(frame.iloc[ix], y.iloc[ix])))
    return pd.DataFrame(rows)


def bound(frame, y):
    # A deterministic model must tie identical vectors. Sort by observed positive
    # fraction to give every distinguishable pair of groups its best possible order.
    counts = Counter(zip(map(tuple, frame.to_numpy()), list(y)))
    patterns = {x for x, label in counts}
    cells = [(counts[x, 1], counts[x, 0]) for x in patterns]
    lower_negatives = wins = correct = 0
    for pos, neg in sorted(cells, key=lambda pair: pair[0]/sum(pair)):
        wins += pos * (lower_negatives + .5*neg)
        lower_negatives += neg
        correct += max(pos, neg)
    return dict(patterns=len(cells), max_accuracy=correct/len(y),
                max_auc=wins/(lower_negatives*(len(y)-lower_negatives)))


def comparison(primary, limits):
    paper, notebook = targets(), stored()
    lookup = primary.set_index("id")
    bounds = limits.groupby(["dataset", "split"])[["max_accuracy", "max_auc"]].mean()
    rows = []
    for (key, metric), (table, page, text) in paper.items():
        r = lookup.loc[key]
        value = r[metric]
        note = notebook.get((key, metric))
        info = compare(text, value, table)
        ceiling = None
        impossible = False
        if metric in ("accuracy", "auc"):
            ceiling = bounds.loc[(r.dataset, f"{r.protocol}-{r.setting}"), "max_" + metric]
            require(value <= ceiling + 1e-10, f"Above feature bound {key}")
            impossible = float(text) > ceiling + .5 * 10**(-WIDTHS[table]) + 1e-12
        reason = info["status"]
        if table in ("T6", "T10"):
            reason = "hardware and load" + (", inspect printed headings" if table == "T6" else "")
        elif impossible:
            reason = "above identical-input bound"
        elif key == "holdout-D4-70-DT" and table in ("T7", "T8"):
            reason = "printed FP makes n=197, inspect T7 and T8"
        elif table == "F3" and r.dataset == 2 and not info["agreement"]:
            reason = "chart duplicates D1, inspect T7"
        elif table == "T3" and note == "NaN":
            reason = "stored KNN scoring failure"
        elif table == "T3" and abs(float(text)*400 - round(float(text)*400)) > 1e-9:
            reason = "off 1/400 error grid"
        elif not info["agreement"]:
            if r.dataset == 6:
                reason = "D6 input or reporting conflict"
            elif table == "T3" and r.model in ("LR", "NB"):
                reason = "inspect LR and NB column assignment"
            elif math.trunc((value+1e-12)*10**WIDTHS[table])/10**WIDTHS[table] == float(text):
                reason = "consistent with truncation"
            elif note is not None and abs(float(note) - value) < 1e-6:
                reason = "agrees with stored output, paper differs"
            elif r.protocol != "holdout" and r.model in ("RF", "GB", "DT", "AdaB", "SVM"):
                reason = "unresolved, estimator randomness possible"
            else:
                reason = "unresolved, inspect versions or reporting"
        rows.append(dict(table=table, page=page, id=key, dataset=r.dataset, setting=r.setting,
                         model=r.model, metric=metric, published=text, reproduced=value,
                         stored_display=note, ceiling=ceiling, above_bound=impossible,
                         explanation=reason, **info))
    out = pd.DataFrame(rows)
    require(not out.duplicated(["id", "metric"]).any() and set(out.id) == set(lookup.index),
            "Unmatched paper keys")
    return out


def paper_consistency(comp):
    rows = []
    for key, subset in comp[comp.id.str.startswith("holdout")].groupby("id"):
        p = dict(zip(subset.metric, subset.published))
        tp, fn, tn, fp = [int(p[m]) for m in ["tp", "fn", "tn", "fp"]]
        n = tp + tn + fn + fp
        expected = {70: (77, 44), 80: (52, 28), 90: (26, 14)}[subset.setting.iloc[0]]
        rates = dict(recall=tp/(tp+fn), fnr=fn/(tp+fn), specificity=tn/(tn+fp), fpr=fp/(tn+fp))
        implied = (tp+tn)/n
        rows.append(dict(id=key, n=n, supports_ok=(tp+fn, tn+fp) == expected,
                         implied_accuracy=implied, chart=p["accuracy"],
                         chart_gap=implied-float(p["accuracy"]),
                         rate_gaps_over_001=sum(abs(rates[k]-float(p[k])) > .001+1e-12 for k in rates),
                         **{k+"_gap": v-float(p[k]) for k, v in rates.items()}))
    return pd.DataFrame(rows)


def compare_groups(study, summary, name):
    a = summary[summary.group == "A"].set_index("id")
    other = summary[summary.group == name].set_index("id")
    rows = []
    for row in groups()[name]:
        key = row["id"]
        left, right = (result(study / group, row)["folds"] for group in ("A", name))
        changes = sum(np.sum(np.array(x["predictions"]) != y["predictions"])
                      for x, y in zip(left, right, strict=True))
        row_out = dict(id=key, dataset=row["dataset"], model=row["model"], setting=row["setting"],
                       protocol=row["protocol"], changed_labels=changes,
                       changed_masks=sum(x["features"] != y["features"] for x, y in zip(left, right)))
        for m in ("accuracy", "auc", "error", "precision", "recall", "specificity", "f1"):
            row_out["A_"+m], row_out[name+"_"+m] = a.loc[key,m], other.loc[key,m]
            row_out["delta_"+m] = other.loc[key,m] - a.loc[key,m]
        rows.append(row_out)
    return pd.DataFrame(rows)


def repeat_summary(summary):
    repeats = summary[summary.group.str.startswith("repeat")]
    rows = []
    for key, series in repeats.groupby("id"):
        require(list(series.group) == [f"repeat{s}" for s in SEEDS], "Repeat missing")
        for metric in ("accuracy", "auc", "error"):
            values = series[metric].to_numpy()
            if np.isnan(values).all():
                continue
            require(np.isfinite(values).all(), key + " undefined repeat")
            rows.append(dict(id=key, metric=metric, n=len(values),
                        **{f"seed_{s}": v for s,v in zip(SEEDS, values)}, mean=values.mean(),
                        sd=values.std(ddof=0), minimum=min(values), maximum=max(values),
                        span=np.ptp(values)))
    return pd.DataFrame(rows)


def paired(left, right):
    require(left["rows"] == right["rows"] and left["truth"] == right["truth"], "Unpaired records")
    require(len(set(left["rows"])) == len(left["rows"]) == len(left["truth"]), "Repeated cases")
    table = np.zeros((2, 2), dtype=int)
    for y, a, b in zip(left["truth"], left["predictions"], right["predictions"], strict=True):
        table[int(a == y), int(b == y)] += 1
    b, c = int(table[1, 0]), int(table[0, 1])
    p = binomtest(b, b+c, .5, alternative="two-sided").pvalue if b+c else 1.
    if b+c:
        require(abs(p - mcnemar(table, exact=True).pvalue) < 1e-12, "McNemar discrepancy")
    return dict(n=int(table.sum()), both_wrong=int(table[0,0]), both_right=int(table[1,1]),
                rf_only=b, comparator_only=c, accuracy_difference=(b-c)/int(table.sum()),
                p=p, adjusted=min(1., 2*p), reject=2*p <= .05)


def statistics(study):
    fits = {r["model"]: result(study/"corrected", r)["folds"][0]
            for r in groups()["corrected"] if r["id"].startswith("holdout-D1-70-")}
    require(len(fits["RF"]["truth"]) == 121, "Wrong holdout")
    return pd.DataFrame([dict(comparison="RF vs "+m, **paired(fits["RF"], fits[m]))
                         for m in ("AdaB", "NB")])


def rankings(comp, summary):
    entries = []
    screen = comp[comp.table == "T3"]
    for source in ("published", "stored_display", "A", "B"):
        if source in ("A", "B"):
            data = summary[(summary.group == source) & (summary.protocol == "screen")]
            errors = dict(zip(data.id, data.error))
            order = screening_rank(errors)["best_seven"]
        else:
            errors = dict(zip(screen.id, screen[source].astype(float)))
            order = None
        means = {}
        for m in MODELS:
            v = [errors[f"screen-D{d}-10-{m}"] for d in range(1, 8)]
            means[m] = [x for x in v if math.isfinite(x)]
        ranked = sorted(MODELS, key=lambda m: np.mean(means[m]))
        if order:
            require(order == ranked[:7], "Ranking error")
        for i, m in enumerate(ranked, 1):
            entries.append(dict(source=source, rank=i, model=m, n=len(means[m]),
                                mean_error=np.mean(means[m])))
    return pd.DataFrame(entries)


def export(study, destination):
    summary, folds = audit(study)
    primary = summary[summary.group == "A"]
    limits = ceilings(read(study/"plan.json")["features"], read(study/"splits.json"))
    comp = comparison(primary, limits)
    original_stats = audit_statistics()
    print("E11 stored", original_stats)
    outputs = dict(aggregates=summary, comparisons=comp, bounds=limits,
                   consistency=paper_consistency(comp), rankings=rankings(comp, summary),
                   precision_effect=compare_groups(study, summary, "B"),
                   corrected_effect=compare_groups(study, summary, "corrected"),
                   repeats=repeat_summary(summary), paired=statistics(study))
    # Group summaries retain all models and include ties. No model is selected here.
    scores = primary[primary.protocol != "screen"]
    outputs["by_model"] = scores.groupby(["protocol", "setting", "model"], as_index=False)[
        ["accuracy", "auc", "precision", "recall", "specificity", "f1",
         "train_seconds", "test_seconds"]].mean()
    for name, data in outputs.items():
        print(name, len(data))
    print(pd.crosstab(comp.table, comp.status))
    print(outputs["paired"].to_string(index=False))
    destination.mkdir(parents=True)
    for name, data in outputs.items():
        data.to_csv(destination / (name+".csv"), index=False, lineterminator="\n")
    private = study / ("folds_" + destination.name + ".csv")
    folds.to_csv(private, mode="x", index=False)
    from phase5_plots import draw
    draw(study, destination, outputs)
    inventory = dict(study=study.name, plan=digest(study/"plan.json"), E11=original_stats,
                     private_folds_sha256=digest(private),
                     outputs={p.name: digest(p) for p in sorted(destination.iterdir())})
    with (destination / "inventory.json").open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(inventory, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    parser.add_argument("output", help="New aggregate directory under reports/")
    args = parser.parse_args()
    # Accept the same study names as run_phase5, including dates and hyphens.
    if not args.output.isidentifier() or not re.fullmatch(r"[A-Za-z0-9_-]+", args.study):
        parser.error("Expected a runner study name and an identifier for the output")
    export(BASE / args.study, ROOT / "reports" / args.output)


if __name__ == "__main__":
    main()
