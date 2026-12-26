"""Aggregate preprocessing checks. No individual records enter the report."""
import numpy as np
import pandas as pd

from .data import TARGET


def describe(frame: pd.DataFrame) -> dict:
    return {
        "shape": list(frame.shape),
        "columns": list(frame.columns),
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing": frame.isna().sum().to_dict(),
        "missing_total": int(frame.isna().sum().sum()),
        "classes": frame[TARGET].value_counts(dropna=False).to_dict(),
    }


def compare(actual: pd.DataFrame, reference: pd.DataFrame, stage: str,
            before_fill: pd.DataFrame, *, released: bool = True) -> dict:
    """Compare by position and common column name. Never change either frame."""
    if stage not in {"PreProcessed", "MinMax"}:
        raise ValueError("Unknown stage")
    if not actual.index.equals(reference.index) or not actual.index.equals(before_fill.index):
        raise ValueError("Comparison requires the same ordered rows")
    if not actual.columns.is_unique or not reference.columns.is_unique:
        raise ValueError("Duplicate column names")
    common = [c for c in reference if c in actual]
    if TARGET not in common:
        raise ValueError("Missing target")
    details = {}
    for col in common:
        left = actual[col].to_numpy(dtype=float)
        right = reference[col].to_numpy(dtype=float)
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"Nonfinite values in {col}")
        delta = np.abs(left - right)
        changed = delta != 0
        filled = (before_fill[col].isna().to_numpy() if col in before_fill
                  else np.zeros(len(left), dtype=bool))
        # Diagnostic only. The releases appear to print at most 9 decimal
        # places, with a 10-significant-digit limit for values above 1.
        if not released or col == TARGET:
            agrees = ~changed
        elif stage == "MinMax":
            agrees = np.round(left, 9) == right
        else:
            agrees = np.array([float(format(v, ".10g")) for v in left]) == right
        details[col] = {
            "exact": int((~changed).sum()),
            "different": int(changed.sum()),
            "different_on_imputed": int((changed & filled).sum()),
            "different_on_observed": int((changed & ~filled).sum()),
            "max_absolute_difference": float(delta.max()),
            "mean_absolute_difference": float(delta.mean()),
        }
        if released:
            details[col]["outside_precision_hypothesis"] = int((~agrees).sum())
    totals = {name: sum(d[name] for d in details.values()) for name in
              ("exact", "different", "different_on_imputed", "different_on_observed")}
    if released:
        totals["outside_precision_hypothesis"] = sum(
            d["outside_precision_hypothesis"] for d in details.values())
    return {
        "actual_shape": list(actual.shape), "reference_shape": list(reference.shape),
        "actual_only": [c for c in actual if c not in reference],
        "reference_only": [c for c in reference if c not in actual],
        "same_schema_and_order": actual.columns.equals(reference.columns),
        "shared_order_equal": common == [c for c in actual if c in reference],
        "shared_cells": len(actual) * len(common), **totals,
        "max_absolute_difference": max(d["max_absolute_difference"] for d in details.values()),
        "target_identical": details[TARGET]["different"] == 0,
        "by_column": details,
    }
