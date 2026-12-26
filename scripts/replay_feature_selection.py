"""Local approval-only replay of one reviewed notebook. No classifier notebooks."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import traceback
import warnings
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from joblib import effective_n_jobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ml_ckdp.evidence import DATA, ROOT, digest, new_run, original, save, seal

NOTEBOOK = ROOT / "original_source/MLCkd-Source_Code-main/Source Code/Feature Selection.ipynb"
INPUT = DATA / "MinMax.csv"


def replay(directory):
    notebook = NOTEBOOK.read_bytes()
    if hashlib.sha256(notebook).hexdigest() != "59d2c2321266caea0c452189fb5e10a086f464cabee35306bc7f90338a98ea65":
        raise ValueError("Unreviewed notebook")
    if original(INPUT) != "6872c94fe50d68554fce74789ccd0ae1858fd706dc8e954fcbc1c7d6a9efb102":
        raise ValueError("Unexpected release")
    cells = json.loads(notebook)["cells"]
    prefix = "E:/R(5)/"
    sources = ["".join(c["source"]) for c in cells]
    if len(cells) != 20 or sum(s.count(prefix) for s in sources) != 8:
        raise ValueError("Unexpected notebook structure")
    state = {"__name__": "__main__"}
    log = dict(notebook=digest(NOTEBOOK), input=digest(INPUT), prefix_removed=prefix,
               plot="Agg", backend="default", workers=effective_n_jobs(-1), cells=[], dynamic={}, exports={})
    os.environ["MPLBACKEND"] = "Agg"
    try:
        with TemporaryDirectory(dir=directory) as folder, chdir(folder):
            shutil.copyfile(INPUT, INPUT.name)
            if digest(Path(INPUT.name)) != log["input"]:
                raise ValueError("Copy failed")
            for number, source in enumerate(sources, 1):
                entry = dict(cell=number, stored_execution=cells[number-1]["execution_count"],
                             paths=source.count(prefix))
                log["cells"].append(entry)
                print("Cell", number, flush=True)
                start = perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        adjusted = source.replace(prefix, "")
                        exec(compile(adjusted, f"Feature Selection.ipynb#{number}", "exec"), state)
                    finally:
                        entry.update(seconds=perf_counter()-start,
                                     warnings=[f"{w.category.__name__}: {w.message}" for w in caught])
                if number == 6:
                    names = state["df1"].columns[:-1]
                elif number in (7, 9, 11, 13):
                    key = {7: "new_features", 9: "features", 11: "features", 13: "cols"}[number]
                    names = state[key]
                elif number in (16, 19):
                    mask = state["lasso_coef"] > .1 if number == 16 else state["ridge_coef"] > 0
                    names = state["names"][mask]
                else:
                    continue
                log["dynamic"][len(log["dynamic"])+1] = list(names)
            for i in range(1, 8):
                path = Path(f"Dataset_{i}.csv")
                shutil.copyfile(path, directory / path)
                log["exports"][path.name] = digest(directory / path)
        log["status"] = "complete"
    except Exception:
        log.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        save(directory / "cells.json", log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approved-original", required=True, action="store_true",
                        help="Use only with the student's separate permission")
    parser.parse_args()
    run = new_run("original_features")
    try:
        with (run / "stdout.log").open("x", encoding="utf-8") as output, redirect_stdout(output):
            replay(run)
        print("20 cells completed and seven original exports preserved privately")
    finally:
        seal(run)
