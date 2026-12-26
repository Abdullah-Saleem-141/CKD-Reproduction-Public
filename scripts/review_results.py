"""Reconcile the published study summaries and sanitized runner log, without private inputs."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from check_phase5_reports import ROOT, public_check

REPORTS = ROOT / "reports"
STUDY = REPORTS / "phase5"


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def review():
    public_check(STUDY)
    runs = rows(STUDY / "aggregates.csv")
    comparisons = rows(STUDY / "comparisons.csv")
    completions = rows(REPORTS / "execution/training_progress.csv")
    summary = json.loads((REPORTS / "execution/runner_summary.json").read_bytes())
    planned = Counter((r["group"], r["id"]) for r in runs)
    recorded = Counter((r["group"], r["id"]) for r in completions)
    require(recorded == planned, "Progress entries differ from the aggregate release")
    require(all(r["status"] == "completed" for r in completions) and not summary["failures"],
            "Check recorded failures")
    print(f"{len(runs)} configurations, {sum(int(r['fits']) for r in runs)} recorded outer fits")
    print(f"Runner {summary['seconds']:.3f} s, failed configurations {len(summary['failures'])}")
    primary = [r for r in comparisons if r["table"] in {"T3", "T5", "T9"}]
    require(Counter(r["table"] for r in primary) == {"T3": 63, "T5": 147, "T9": 147},
            "Unexpected paper table coverage")
    for group, cells in (("Primary", primary), ("All units", comparisons)):
        counts = Counter(r["status"] for r in cells)
        print(group, len(cells), dict(counts))
    strict = sum(r["status"] in ("exact", "rounded") for r in primary)
    print(f"Strict primary agreement {strict}/{len(primary)} = {strict / len(primary):.2%}")
    d6 = [r for r in comparisons if r["dataset"] == "6" and r["table"] in {"T5","T9","F2","F3"}]
    print("D6 above recorded bounds", sum(r["above_bound"] == "True" for r in d6), "of", len(d6))
    for r in rows(STUDY / "paired.csv"):
        print(r["comparison"], "adjusted p", format(float(r["adjusted"]), ".3f"))
    web = json.loads((REPORTS / "phase6/validation.json").read_bytes())
    require(web["model_sha256"] == (ROOT / "configs/web_model.sha256").read_text().strip(),
            "Web report and pin disagree")
    print("Web protocol", web["protocol"])
    print("Fixed inner mean", format(web["inner"]["fixed"]["accuracy"]["mean"], ".2%"))
    print("Reserved confusion", {k:web["reserved"][k] for k in ("tn","fp","fn","tp")})
    print("Aggregate checks only. Private prediction recount and retraining are separate.")


if __name__ == "__main__":
    review()
