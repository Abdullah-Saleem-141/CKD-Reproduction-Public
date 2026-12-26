"""Read stored output as text only. Never import, replay or unpickle upstream material."""
import json
import re
from itertools import permutations

from paper_targets import CV, MAIN, ROOT
from ml_ckdp.evidence import original

SOURCE = ROOT / "original_source/MLCkd-Source_Code-main/Source Code"
NAMES = dict(zip(("Random Forest", "Gradient Boosting", "AdaBoost", "Naive Bayes",
                  "Support Vector Machine", "XGBoost", "Decision Tree"), MAIN))


def notebook(pattern):
    path, = SOURCE.glob(pattern + ".ipynb")
    original(path)
    return json.loads(path.read_bytes())["cells"]


def tables(cells):
    for cell in cells:
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", []))
            if "<tbody>" in html:
                body = html.split("<tbody>")[1].split("</tbody>")[0]
                yield [re.findall(r"<td>([^<]+)</td>", row)
                       for row in re.findall(r"<tr>(.*?)</tr>", body, re.S)]


def audit_statistics():
    cells = notebook("P Value*")
    code = "".join(cells[0]["source"])
    text = "".join(cells[1]["outputs"][0]["data"]["text/plain"])
    pairs = [tuple(line.split()[1:4]) for line in text.splitlines()[1:]
             if line.split()[-2:] == ["NaN", "NaN"]]
    names = [m.replace("XGB", "XgB") for m in MAIN]
    expected = {(f"Dataset{d}", a, b) for d in range(1, 8) for a, b in permutations(names, 2)}
    if (len(pairs) != 294 or set(pairs) != expected or text.count("NaN") != 588
            or "ttest_rel([accuracies[clf1]], [accuracies[clf2]])" not in code):
        raise ValueError("Recheck E11 source and output")
    return dict(ordered_pairs=len(pairs), undefined_cells=text.count("NaN"), df=0)


def stored():
    cells = notebook("Classifer*")
    logs = "".join("".join(o.get("text", [])) for o in cells[0]["outputs"])
    if logs.count("AttributeError: 'Flags' object has no attribute 'c_contiguous'") != 20:
        raise ValueError("Unexpected screening errors")
    values = {}
    screen, = tables(cells)
    for d, line in enumerate(screen, 1):
        for model, number in zip("RF XGB GB AdaB NB SVM DT LR KNN".split(), line, strict=True):
            values[f"screen-D{d}-10-{model}", "error"] = number
    for metric, data in zip(("accuracy", "auc"), tables(notebook("Classification with K*")), strict=True):
        for i, line in enumerate(data):
            for model, number in zip(CV, line, strict=True):
                values[f"cv-D{i//3+1}-{10*(1+i%3)}-{model}", metric] = number
    fields = [["accuracy"], "tp fn tn fp recall fnr specificity fpr".split(), ["auc"],
              ["train_seconds", "test_seconds"]]
    for d in range(1, 8):
        cells = notebook(f"*Train Test Split (Dataset {d})")
        for names, data in zip(fields, tables(cells), strict=True):
            for ratio, name, *numbers in data:
                key = f"holdout-D{d}-{int(float(ratio)*100)}-{NAMES[name]}"
                for metric, number in zip(names, numbers, strict=True):
                    values[key, metric] = number
    if len(values) != 2121:
        raise ValueError("Check notebook display shape")
    return values
