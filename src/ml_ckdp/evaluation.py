"""Source splits and binary metrics. Zero denominators are explicitly undefined."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import KFold, train_test_split

from .feature_selection import select
from .preprocessing import NUMERIC, encode_features, impute, scale_features

SETTINGS = {"screen": (10,), "holdout": (70, 80, 90), "cv": (10, 20, 30)}


def splits(protocol, setting, n):
    if setting not in SETTINGS.get(protocol, ()):
        raise ValueError("Unsupported split configuration")
    rows = np.arange(n)
    if protocol == "holdout":
        # This subtraction deliberately gives 121 test cases at 70% training.
        train, test = train_test_split(rows, test_size=1 - setting / 100, random_state=42)
        return [(train, test)]
    cv = KFold(setting, shuffle=True, random_state=42) if protocol == "cv" else KFold(setting)
    return list(cv.split(rows))


def split_inventory(y):
    if not y.index.equals(pd.RangeIndex(len(y))) or set(y) != {0, 1}:
        raise ValueError("Expected binary labels in cohort order")
    records = {}
    for protocol, settings in SETTINGS.items():
        for setting in settings:
            folds = splits(protocol, setting, len(y))
            repeated = splits(protocol, setting, len(y))
            evidence = []
            for pair, repeat in zip(folds, repeated):
                if any(not np.array_equal(a, b) for a, b in zip(pair, repeat)):
                    raise ValueError("Split was not reproducible")
                if not np.array_equal(np.sort(np.concatenate(pair)), np.arange(len(y))):
                    raise ValueError("Missing or overlapping rows")
                part = {}
                for side, indices in zip(("train", "test"), pair):
                    part[side] = dict(rows=indices, counts=np.bincount(y.iloc[indices], minlength=2))
                evidence.append(part)
            if protocol != "holdout":
                all_tests = np.concatenate([test for _, test in folds])
                if not np.array_equal(np.sort(all_tests), np.arange(len(y))):
                    raise ValueError("Each row must be tested once")
            records[f"{protocol}-{setting}"] = evidence
    return records


def corrected_fold(train, y_train, test, method):
    """Raw, statelessly cleaned predictors only. Nothing fitted crosses folds."""
    if len(train.index.intersection(test.index)) or not train.index.equals(y_train.index):
        raise ValueError("Overlapping partitions or label mismatch")
    encoded, mappings = encode_features(train)
    complete, fills = impute(encoded)
    scaled, scaler = scale_features(complete)
    names, _ = select(method, scaled, y_train)
    if not names:
        raise ValueError("Selector returned no training predictors")
    held = test.loc[:, list(NUMERIC)].copy()
    for name, mapping in mappings.items():
        if not test[name].dropna().isin(mapping).all():
            raise ValueError(f"Unseen held-out level in {name}")
        held[name + "_le"] = test[name].map(mapping).astype(float)
    values = scaler.transform(held.fillna(fills))
    transformed = pd.DataFrame(values, index=test.index, columns=scaled.columns)
    learned = dict(mappings=mappings, fill=fills, minima=scaler.data_min_, maxima=scaler.data_max_)
    return scaled[names], transformed[names], learned


def scores_for(model, test):
    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected binary training classes ordered 0, 1")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(test)
        if (probabilities.shape != (len(test), 2) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1)):
            raise ValueError("Invalid probabilities")
        return "probability", probabilities[:, 1]
    margin = model.decision_function(test)
    if margin.shape != (len(test),) or not np.isfinite(margin).all():
        raise ValueError("Invalid decision scores")
    return "decision", margin


def metrics(truth, predictions, probability=None):
    """CKD = 1. The caller supplies positive-class probabilities only for main AUC."""
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    if (not truth.size or truth.ndim != 1 or predictions.shape != truth.shape
            or not np.isin(truth, [0, 1]).all() or not np.isin(predictions, [0, 1]).all()):
        raise ValueError("Invalid labels or prediction dimensions")
    tn, fp, fn, tp = map(int, confusion_matrix(truth, predictions, labels=[0, 1]).ravel())

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    auc = None
    if probability is not None:
        p = np.asarray(probability)
        if p.shape != truth.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("Invalid CKD probability")
        if len(np.unique(truth)) == 2:
            auc = roc_auc_score(truth, p)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tp + tn) / len(truth),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                specificity=ratio(tn, tn + fp), fnr=ratio(fn, tp + fn),
                fpr=ratio(fp, tn + fp), f1=ratio(2 * tp, 2 * tp + fp + fn), auc=auc)


def aggregate(folds):
    report = {}
    for metric in folds[0]:
        values = [row[metric] for row in folds]
        valid = None not in values
        report[metric] = dict(mean=float(np.mean(values)) if valid else None,
                              std=float(np.std(values)) if valid and len(values) > 1 else None,
                              undefined=values.count(None))
    return report
