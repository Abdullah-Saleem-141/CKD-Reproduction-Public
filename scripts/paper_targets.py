"""PAPER references only. Read printed grids twice, never pass them to the fit runner."""
import csv
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "configs/paper_figures.csv"
CV = "AdaB DT GB NB RF SVM XGB".split()
MAIN = "RF GB AdaB NB SVM XGB DT".split()
SCREEN = "RF XGB GB AdaB LR SVM DT NB KNN".split()
WIDTHS = {"T3": 4, "T5": 2, "T6": 2, "T7": 0, "T8": 3,
          "T9": 3, "T10": 3, "F2": 2, "F3": 3}


def extract(option):
    exe = shutil.which("pdftotext") or os.path.join(
        os.environ.get("ProgramFiles", r"C:\Program Files"), "Git/mingw64/bin/pdftotext.exe")
    pdf = ROOT / "reference/research paper.pdf"
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != (
            "0abbd3162282ab3b1de723d02738d056af700abc0169eb20d7f0e86b467fa9d6"):
        raise ValueError("Expected the verified 16-page paper")
    out = subprocess.check_output([exe, option, "-enc", "UTF-8", str(pdf), "-"])
    return [""] + ["\n".join(" ".join(line.split()) for line in p.splitlines() if line.strip())
                   for p in out.decode("utf-8").split("\f")]


def paper_tables():
    raw, simple = extract("-raw"), extract("-simple")
    if len([p for p in raw if p]) != 16:
        raise ValueError("Check the paper edition")
    entries = {}
    inventory = (ROOT / "docs/EXPERIMENT_INVENTORY.md").read_text(encoding="utf-8")
    for table, page, offset, size in [(3, 4, 3, 7), (5, 7, 4, 21), (6, 8, 4, 21),
                                       (7, 10, 4, 49), (8, 11, 4, 49), (9, 12, 4, 21),
                                       (10, 12, 4, 43), (10, 13, 3, 6)]:
        label = f"T{table}"
        lines = raw[page].splitlines()
        start = lines.index(f"Table {table}" + (" (continued)" if page == 13 else "")) + offset
        cells = []
        for i, line in enumerate(lines[start:start+size], 43 if page == 13 else 0):
            # Xpdf content stream order versus spatial reading order.
            # Xpdf 4.00 spatial output merges the first two D4 rows on p.7.
            # Their decimals are identical. Also checked against the rendered page.
            fused = (page == 7 and i in (9, 10) and
                     "Dataset_4 1020 " + " ".join(line.split()[-7:]) +
                     "".join(line.split()[-7:]) in simple[page])
            if not fused and not any(s.startswith(line) for s in simple[page].splitlines()):
                raise ValueError(f"Inspect PDF page {page} row {i}: {line}")
            words = line.replace("XgB", "XGB").split()
            if table in (3, 5, 6):
                d, sub = (i+1, 0) if table == 3 else (i//3+1, i % 3)
                if sub == 0 and words.pop(0) != f"Dataset_{d}":
                    raise ValueError(line)
                k = (10, 20, 30)[sub]
                if table != 3 and int(words.pop(0)) != k:
                    raise ValueError(line)
                protocol = "screen" if table == 3 else "cv"
                metrics = {3: ["error"], 5: ["auc"], 6: ["train_seconds", "test_seconds"]}[table]
                keys = [(f"{protocol}-D{d}-{k}-{m}", metric)
                        for metric in metrics for m in (SCREEN if table == 3 else CV)]
            elif table == 9:
                model, k = MAIN[i % 7], (70, 80, 90)[i//7]
                if words[:2] != [model, f"{k}:{100-k}"]:
                    raise ValueError(line)
                words = words[2:]
                keys = [(f"holdout-D{d}-{k}-{model}", "auc") for d in range(1, 8)]
            else:
                d, model = i//7+1, MAIN[i % 7]
                if i % 7 == 0 and words.pop(0) != f"Dataset_{d}":
                    raise ValueError(line)
                if words.pop(0) != model:
                    raise ValueError(line)
                metrics = {7: ["tp", "fn", "tn", "fp"], 8: ["recall", "fnr", "specificity", "fpr"],
                           10: ["train_seconds", "test_seconds"]}[table]
                keys = [(f"holdout-D{d}-{k}-{model}", metric)
                        for k in (70, 80, 90) for metric in metrics]
            cells.extend(words)
            for (key, metric), literal in zip(keys, words, strict=True):
                if not re.fullmatch(r"\d+(?:\.\d+)?", literal) or (key, metric) in entries:
                    raise ValueError(line)
                entries[key, metric] = (label, page, literal)
        if table in (3, 5, 9):
            block = inventory.split(f"### Table {table} —")[1].split("###")[0]
            if re.findall(r"\b[01]\.\d+\b", block) != cells:
                raise ValueError(f"Inventory differs from Table {table}")
    if len(entries) != 2121:
        raise ValueError("Incomplete table extraction")
    return entries


def targets():
    entries = paper_tables()
    with FIGURES.open(encoding="utf-8") as f:
        for line in csv.DictReader(f):
            figure, d, setting = (int(line[k]) for k in ("figure", "dataset", "setting"))
            protocol, page = {2: ("cv", 6), 3: ("holdout", 9)}[figure]
            for model in CV:
                key = f"{protocol}-D{d}-{setting}-{model}"
                if (key, "accuracy") in entries or not 0 <= float(line[model]) <= 1:
                    raise ValueError(key)
                entries[key, "accuracy"] = (f"F{figure}", page, line[model])
    if len(entries) != 2415:
        raise ValueError("Incomplete paper reference")
    return entries


if __name__ == "__main__":
    from collections import Counter
    print(Counter(v[0] for v in targets().values()))
