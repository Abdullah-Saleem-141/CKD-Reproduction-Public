"""Check pinned files without executing research code or loading models."""
import argparse
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify(root, datasets_only=False):
    pins = {}
    for line in (root / "docs/inputs.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if name in pins:
            raise ValueError(f"Duplicate input {name}")
        pins[name] = expected
    required = {"datasets/kidney_disease.csv", "datasets/PreProcessed.csv", "datasets/MinMax.csv"}
    required.update(f"datasets/Dataset_{i}.csv" for i in range(1, 8))
    if len(pins) != 40 or not required.issubset(pins):
        raise ValueError("Incomplete input manifest")
    names = sorted(required) if datasets_only else list(pins)
    for name in names:
        if sha256((root / name).read_bytes()).hexdigest() != pins[name]:
            raise ValueError(f"Hash mismatch for {name}")
    return len(names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-only", action="store_true", help="Check the ten released CSVs only")
    print(f"Verified {verify(ROOT, parser.parse_args().datasets_only)} SHA-256 checksums")
