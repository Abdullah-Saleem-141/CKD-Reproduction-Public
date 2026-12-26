"""Independent reconstruction of Halder et al. (2024), preprocessing cells 1–14."""
from dataclasses import dataclass
from io import StringIO

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from .data import RAW_COLUMNS, TARGET

# Preserve the released clinical order. The notebook appends the encoded columns.
NUMERIC = ("age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot",
           "hemo", "pcv", "wc", "rc")
LEVELS = {"sg": (1.005, 1.010, 1.015, 1.020, 1.025), "al": range(6), "su": range(6)}
CATEGORIES = {
    "rbc": ("abnormal", "normal"), "pc": ("abnormal", "normal"),
    "pcc": ("notpresent", "present"), "ba": ("notpresent", "present"),
    "htn": ("no", "yes"), "dm": ("no", "yes"), "cad": ("no", "yes"),
    "appet": ("good", "poor"), "pe": ("no", "yes"), "ane": ("no", "yes"),
}
TARGET_CODES = {"ckd": 1, "notckd": 0}
ENCODED = tuple(f"{name}_le" for name in CATEGORIES)
FEATURES = NUMERIC + ENCODED
MODE_COLUMNS = tuple(LEVELS) + ENCODED
MEAN_COLUMNS = tuple(c for c in NUMERIC if c not in LEVELS)


def clean_raw(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Stateless cleanup. IDs and labels are kept out of the clinical matrix."""
    if tuple(raw.columns) != RAW_COLUMNS:
        raise ValueError("Unexpected raw schema")
    cleaned = {}
    for name in RAW_COLUMNS[1:]:
        tokens = raw[name].astype("string")
        # The notebook removes spaces, tabs and question marks. Reject ambiguous
        # numeric strings before a deletion can silently join two numbers.
        if name in NUMERIC and tokens.str.contains(r"\d[ \t?]+\d", na=False).any():
            raise ValueError(f"Ambiguous numeric token in {name}")
        tokens = tokens.str.replace(r"[ \t?]", "", regex=True)
        tokens = tokens.mask(tokens == "")
        if name in NUMERIC:
            try:
                values = pd.to_numeric(tokens, errors="raise").astype(float)
            except ValueError as error:
                raise ValueError(f"Invalid numeric token in {name}") from error
            observed = values.dropna()
            if not np.isfinite(observed).all() or not values.isna().equals(tokens.isna()):
                raise ValueError(f"Invalid numeric value in {name}")
            if name in LEVELS and not observed.isin(LEVELS[name]).all():
                raise ValueError(f"Unexpected level in {name}")
            cleaned[name] = values
        else:
            allowed = TARGET_CODES if name == TARGET else CATEGORIES[name]
            if not tokens.dropna().isin(allowed).all():
                raise ValueError(f"Unexpected class in {name}")
            cleaned[name] = tokens
    labels = cleaned.pop(TARGET)
    if labels.isna().any():
        raise ValueError("Missing classification is never imputed")
    return pd.DataFrame(cleaned), labels.map(TARGET_CODES).astype("int64")


def encode_features(x: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Learn alphabetical codes from observed values only, leaving gaps for imputation."""
    encoded = x.loc[:, list(NUMERIC)].copy()
    mappings = {}
    for name in CATEGORIES:
        observed = x[name].dropna()
        if observed.empty:
            raise ValueError(f"No observed values for {name}")
        encoder = LabelEncoder().fit(observed)
        mapping = {value: i for i, value in enumerate(encoder.classes_)}
        mappings[name] = mapping
        encoded[f"{name}_le"] = x[name].map(mapping).astype(float)
    return encoded, mappings


def impute(encoded: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Notebook cell 9 uses the first sorted mode for ties and the mean otherwise."""
    if tuple(encoded.columns) != FEATURES:
        raise ValueError("Expected 24 ordered predictors")
    fill = {}
    for col in FEATURES:
        column = encoded[col]
        if column.isna().all():
            raise ValueError(f"No observed values for {col}")
        # Retain the row layout during reduction, like the original Series.mean.
        value = column.mode().iloc[0] if col in MODE_COLUMNS else column.mean()
        fill[col] = float(value)
    return encoded.fillna(fill), fill


def scale_features(x: pd.DataFrame) -> tuple[pd.DataFrame, MinMaxScaler]:
    if tuple(x.columns) != FEATURES or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Scaling requires finite predictors in clinical order")
    scaler = MinMaxScaler()
    scaled = pd.DataFrame(scaler.fit_transform(x), index=x.index, columns=FEATURES)
    return scaled, scaler


@dataclass
class FaithfulResult:
    before_imputation: pd.DataFrame
    preprocessed: pd.DataFrame
    normalized: pd.DataFrame
    mappings: dict
    fill: dict
    scaler: MinMaxScaler


def faithful(raw: pd.DataFrame) -> FaithfulResult:
    """Full-cohort fit for the source comparison only. Never reuse for corrected CV."""
    x, y = clean_raw(raw)
    encoded, mappings = encode_features(x)
    complete, fill = impute(encoded)
    # Mirror cells 11–12, including pandas' default CSV parser precision.
    # Use only our own imputed features and restore the input row labels.
    reloaded = pd.read_csv(StringIO(complete.to_csv(index=False)))
    reloaded.index = complete.index
    scaled, scaler = scale_features(reloaded)
    return FaithfulResult(encoded, complete.assign(classification=y),
                          scaled.assign(classification=y), mappings, fill, scaler)
