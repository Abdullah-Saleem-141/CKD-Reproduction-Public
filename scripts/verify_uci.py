"""Compare the two official ARFFs to the released CSV without exposing row values."""
import csv
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "datasets"
FIELDS = "age bp sg al su rbc pc pcc ba bgr bu sc sod pot hemo pcv wc rc htn dm cad appet pe ane classification".split()
ALIASES = {"wbcc": "wc", "rbcc": "rc", "class": "classification"}
ARFFS = {"chronic_kidney_disease.arff", "chronic_kidney_disease_full.arff"}
# One-based record numbers, zero-based positions of the extra blank delimiters.
EXTRA = {70: 25, 73: 25, 370: 19}


def require(valid, message):
    if not valid:
        raise ValueError(message)


def canonical(value):
    token = value.strip()
    if token in {"", "?"}:
        return None
    try:
        number = Decimal(token)
    except InvalidOperation:
        return token
    require(number.is_finite(), "Nonfinite numeric token")
    return number


def author_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.reader(src, strict=True)
        require(next(reader, None) == ["id", *FIELDS], "CSV header")
        rows = []
        for i, row in enumerate(reader):
            require(len(row) == 26 and row[0] == str(i), f"CSV width or identifier at row {i+1}")
            rows.append(tuple(map(canonical, row[1:])))
    require(len(rows) == 400, "CSV record count")
    return rows


def official_rows(path):
    content = path.read_text(encoding="latin1")
    parts = re.split(r"(?im)^@data\s*$", content)
    require(len(parts) == 2, "ARFF data marker")
    names = re.findall(r"(?im)^@attribute\s+'([^']+)'", parts[0])
    require([ALIASES.get(x, x) for x in names] == FIELDS, "ARFF columns")
    records = []
    for row in csv.reader(parts[1].splitlines(), strict=True):
        if not row or row[0].startswith("%"):
            continue
        pos = len(records) + 1
        if pos in EXTRA:
            extra = EXTRA[pos]
            require(len(row) == 26 and not row[extra].strip(), f"ARFF delimiter at row {pos}")
            row.pop(extra)
        require(len(row) == 25, f"ARFF width at row {pos}")
        records.append(tuple(map(canonical, row)))
    require(len(records) == 400, "ARFF record count")
    return records


def compare(base=BASE):
    author = author_rows(base / "kidney_disease.csv")
    paths = sorted((base / "raw/uci").glob("*.arff"))
    require({p.name for p in paths} == ARFFS, "Expected both official ARFFs")
    labels = Counter(row[-1] for row in author)
    require(labels == {"ckd": 250, "notckd": 150}, "Class distribution")
    missing = [[v is None for v in row] for row in author]
    totals = [sum(col) for col in zip(*missing)]
    require(sum(totals) == 1012, "Missing-value count")
    checks = {}
    for path in paths:
        official = official_rows(path)
        matches = sum(a == b for a, b in zip(author, official, strict=True))
        require(matches == 400, f"{path.name} ordered record mismatch")
        checks[path.name] = dict(ordered=matches, cells=matches * len(FIELDS),
                                 missing_positions_equal=missing == [[v is None for v in r] for r in official])
    return dict(official=checks, missing_by_column=dict(zip(FIELDS, totals)), classes=labels,
                missing_position_sha256=hashlib.sha256(bytes(v for m in missing for v in m)).hexdigest(),
                duplicate_records=len(author)-len(set(author)),
                duplicate_predictors=len(author)-len({r[:-1] for r in author}))


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
