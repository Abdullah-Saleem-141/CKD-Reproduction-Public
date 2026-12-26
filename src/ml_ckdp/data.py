"""Load the authors' release without dropping rows or guessing missing tokens."""
import csv
from pathlib import Path

import pandas as pd

TARGET = "classification"
RAW_COLUMNS = (
    "id", "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr",
    "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm",
    "cad", "appet", "pe", "ane", TARGET,
)


def load_raw(path: Path) -> pd.DataFrame:
    """Validate the structure of this particular 400-row release before parsing."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader, ())) != RAW_COLUMNS:
            raise ValueError("Unexpected raw header or column order")
        records = []
        for number, fields in enumerate(reader, 1):
            if len(fields) != len(RAW_COLUMNS):
                raise ValueError(f"Record {number} has {len(fields)} fields")
            records.append(fields)
    if len(records) != 400:
        raise ValueError(f"Expected 400 records, received {len(records)}")
    frame = pd.DataFrame(records, columns=RAW_COLUMNS, dtype="string")
    if frame["id"].tolist() != [str(i) for i in range(len(frame))]:
        raise ValueError("Expected unique original IDs in release order 0 to 399")
    return frame
