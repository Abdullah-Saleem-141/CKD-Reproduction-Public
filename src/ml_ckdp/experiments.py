"""Manifest and one-configuration evaluation. Timing excludes preprocessing and probability."""
import csv
import io
from time import perf_counter

import numpy as np

from .evaluation import SETTINGS, aggregate, corrected_fold, metrics, scores_for
from .models import MAIN, MODELS, make_model, parameters


def configurations():
    for protocol, settings in SETTINGS.items():
        for dataset in range(1, 8):
            for setting in settings:
                for model in (MODELS if protocol == "screen" else MAIN):
                    key = f"{protocol}-D{dataset}-{setting}-{model}"
                    yield dict(id=key, protocol=protocol, dataset=dataset, setting=setting,
                               model=model, fits=1 if protocol == "holdout" else setting,
                               shuffle=protocol != "screen", stratified=False,
                               split_seed=None if protocol == "screen" else 42,
                               model_seed=parameters(model, protocol).get("random_state"),
                               parameters=f"{protocol}-{model}")


def manifest_text():
    buffer = io.StringIO()
    rows = list(configurations())
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def screening_rank(errors):
    """Require all 63 mean errors before applying the notebook's ranking rule."""
    expected = {row["id"] for row in configurations() if row["protocol"] == "screen"}
    if set(errors) != expected or not np.isfinite(list(errors.values())).all():
        raise ValueError("Incomplete screening results")
    means = {m: float(np.mean([errors[f"screen-D{d}-10-{m}"] for d in range(1, 8)]))
             for m in MODELS}
    return dict(mean_error=means, best_seven=sorted(means, key=means.get)[:7])


def evaluate_fold(row, train, test, y_train, y_test):
    if (not train.index.equals(y_train.index) or not test.index.equals(y_test.index)
            or not train.columns.equals(test.columns) or not train.columns.is_unique
            or not train.index.intersection(test.index).empty or set(y_train) != {0, 1}):
        raise ValueError("Invalid feature order, alignment, overlap or training labels")
    model = make_model(row["model"], row["protocol"])
    start = perf_counter()
    model.fit(train, y_train)
    fit_time = perf_counter() - start
    start = perf_counter()
    predicted = model.predict(test)
    prediction_time = perf_counter() - start
    if list(model.feature_names_in_) != list(test.columns):
        raise ValueError("Estimator changed feature order")
    kind, scores = scores_for(model, test)
    screening = row["protocol"] == "screen"
    if not screening and kind != "probability":
        raise ValueError("Missing main protocol probability")
    values = metrics(y_test, predicted, None if screening else scores)
    values.update(train_seconds=fit_time, test_seconds=prediction_time)
    result = dict(features=list(train.columns), rows=test.index.to_list(), truth=y_test.to_numpy(),
                  predictions=predicted, score_type=kind, scores=scores, metrics=values)
    if row["model"] == "XGB":
        result["booster_config"] = model.get_booster().save_config()
    return result


def evaluate(row, x, y, partitions, corrected=False, probe=False, completed=None):
    if not x.index.equals(y.index) or len(partitions) != row["fits"]:
        raise ValueError("Data or partition mismatch")
    folds = [] if completed is None else completed
    if folds:
        raise ValueError("Expected an empty fold log")
    start = perf_counter()
    for number, partition in enumerate(partitions, 1):
        train, test = partition["train"]["rows"], partition["test"]["rows"]
        a, b = x.iloc[train], x.iloc[test]
        learned = None
        if corrected:
            a, b, learned = corrected_fold(a, y.iloc[train], b, row["dataset"])
        result = evaluate_fold(row, a, b, y.iloc[train], y.iloc[test])
        result.update(fold=number, learned=learned)
        folds.append(result)
        if probe:
            break
    totals = aggregate([f["metrics"] for f in folds])
    error = None
    if row["protocol"] == "screen" and not probe:
        error = 1 - totals["accuracy"]["mean"]
    return dict(configuration=row, first_fold_only=probe, folds=folds, aggregate=totals,
                screening_error=error, elapsed_seconds=perf_counter() - start)
