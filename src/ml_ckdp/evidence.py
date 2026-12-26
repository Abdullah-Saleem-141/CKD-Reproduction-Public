"""Small helpers for private, uniquely named Phase 4/5 evidence."""
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets"
RUNS = ROOT / "results/phase4"


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original(path):
    pins = (ROOT / "docs/inputs.sha256").read_text(encoding="utf-8").splitlines()
    checksum = digest(path)
    if f"{checksum}  {path.relative_to(ROOT).as_posix()}" not in pins:
        raise ValueError(f"Original input changed: {path.name}")
    return checksum


def environment():
    return dict(python=platform.python_version(), os=platform.platform(),
                cpu=platform.processor(), logical_cpus=os.cpu_count(),
                threads={k: os.getenv(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                     "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT")},
                packages={k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn",
                          "xgboost", "mlxtend", "joblib", "matplotlib", "seaborn")})


def code_hashes():
    paths = [*Path(__file__).parent.glob("*.py"), Path(sys.argv[0]).resolve()]
    return {p.name: digest(p) for p in paths if p.is_file()}


def as_native(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def save(path, obj):
    content = json.dumps(obj, allow_nan=False, default=as_native, indent=2)
    with path.open("x", encoding="utf-8") as file:
        file.write(content + "\n")


def new_run(prefix):
    directory = RUNS / f"{prefix}_{timestamp()}"
    directory.mkdir(parents=True)
    save(directory / "run.json", dict(id=directory.name, command=sys.orig_argv,
                                      environment=environment(), code=code_hashes()))
    print(directory.relative_to(ROOT), flush=True)
    return directory


def seal(directory):
    files = {p.relative_to(directory).as_posix(): digest(p)
             for p in directory.rglob("*") if p.is_file()}
    save(directory / "hashes.json", files)
