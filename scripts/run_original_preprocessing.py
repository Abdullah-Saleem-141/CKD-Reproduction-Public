"""Opt-in local replay of only the reviewed, hash-pinned preprocessing notebook."""
import argparse
import json
import os
import sys
import tempfile
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "original_source/MLCkd-Source_Code-main/Source Code/Preprocessing.ipynb"
RAW = ROOT / "datasets/kidney_disease.csv"
NOTEBOOK_HASH = "f8d9af24ad29072c61cc1e33914f599ce4b5e53ab676cd4ca8e9382dfc6509dc"
RAW_HASH = "147be021a0a1498db9328ed43d485b0755e80501e7541a37ad9dd889da953cbc"


def replay(cells, evidence):
    """Execute in notebook order with shared state. Ignore stored HTML and outputs."""
    state = {"__name__": "__main__"}
    for number, cell in enumerate(cells, 1):
        source = "".join(cell["source"])
        edits = source.count("E:/R(5)/")
        if edits != int(number in (1, 11, 12, 14)):
            raise ValueError("Unexpected path layout")
        source = source.replace("E:/R(5)/", "./")
        entry = {"cell": number, "paths_redirected": edits, "complete": False}
        evidence["cells"].append(entry)
        print(f"Cell {number}", flush=True)
        exec(compile(source, f"Preprocessing.ipynb cell {number}", "exec"), state)
        entry["complete"] = True
        frame = state["df_scaled" if number >= 12 else "df1" if number >= 6 else "df"]
        entry.update(shape=list(frame.shape), columns=list(frame),
                     dtypes=frame.dtypes.astype(str).to_dict(),
                     missing=frame.isna().sum().to_dict())
        if number == 4:
            evidence["observed_codes"] = {
                name: {str(k): int(v) for k, v in frame.groupby(name)[name + "_le"].first().items()}
                for name in state["columns_to_encode"]
            }
        if number == 9:
            evidence["mode"] = state["columns_with_nulls1"]
            evidence["mean"] = state["columns_with_nulls2"]
        if number == 12:
            evidence["scaler_inputs"] = list(state["X"])
        print("shape", frame.shape, "missing", entry["missing"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-original", action="store_true", required=True,
                        help="Use only with explicit approval for the original preprocessing run")
    parser.parse_args()
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve() or not sys.flags.isolated:
        raise SystemExit("Run the verified project .venv with -I -B")
    notebook, data = NOTEBOOK.read_bytes(), RAW.read_bytes()
    if sha256(notebook).hexdigest() != NOTEBOOK_HASH or sha256(data).hexdigest() != RAW_HASH:
        raise SystemExit("Reviewed source or input changed. Refusing execution.")
    cells = json.loads(notebook)["cells"]
    if len(cells) != 14 or any(c["cell_type"] != "code" for c in cells):
        raise SystemExit("Unexpected notebook layout")

    now = datetime.now(timezone.utc)
    folder = ROOT / "results/preprocessing" / now.strftime("original_%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    evidence = {"run_id": folder.name, "started_utc": now.isoformat(), "python": sys.version,
                "notebook_sha256": NOTEBOOK_HASH, "raw_sha256": RAW_HASH,
                "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "command": sys.orig_argv, "cells": [], "status": "failed", "outputs": {}}
    print(folder.relative_to(ROOT))
    previous = Path.cwd()
    with (folder / "execution.log").open("x", encoding="utf-8") as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                with tempfile.TemporaryDirectory(dir=folder) as work:
                    os.chdir(work)
                    try:
                        Path(RAW.name).write_bytes(data)
                        replay(cells, evidence)
                    finally:
                        os.chdir(previous)
                        for name in ("PreProcessed.csv", "MinMax.csv"):
                            path = Path(work) / name
                            if path.exists():
                                content = path.read_bytes()
                                (folder / name).write_bytes(content)
                                evidence["outputs"][name] = sha256(content).hexdigest()
                evidence["status"] = "complete"
            except Exception:
                traceback.print_exc()
                raise
            finally:
                evidence["finished_utc"] = datetime.now(timezone.utc).isoformat()
                (folder / "cells.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print("14 cells completed. Original-path data preserved.")


if __name__ == "__main__":
    main()
