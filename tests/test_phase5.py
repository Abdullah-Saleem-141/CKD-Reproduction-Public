"""Phase 5 checks. Synthetic failures are confined to ignored test directories."""
import copy
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from ml_ckdp.evaluation import aggregate, corrected_fold, split_inventory
from ml_ckdp.evidence import timestamp
from check_phase5_reports import public_check
from compare_phase5 import bound, compare, main as compare_main, paired
from paper_targets import targets
from run_phase5 import BASE, SEEDS, groups, load_data, read, result, run_one
from source_evidence import audit_statistics, stored
from verify_phase5 import audit_means, check_ids, partition_audit, recount


class GridTests(unittest.TestCase):
    def test_comparison_accepts_runner_study_names(self):
        with patch("compare_phase5.export") as export:
            for name in ("study01", "2026-12-14", "fresh_01"):
                with patch.object(sys, "argv", ["compare_phase5.py", name, "review"]):
                    compare_main()
                export.assert_called_with(BASE / name, ROOT / "reports" / "review")
            for name in ("", "..", "../other", "a/b"):
                with patch.object(sys, "argv", ["compare_phase5.py", name, "review"]), \
                        patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    compare_main()
            self.assertEqual(export.call_count, 3)

    @unittest.skipUnless((ROOT/"reports/phase5/inventory.json").exists(), "Report absent")
    def test_report_integrity_and_joins(self):
        report = public_check(ROOT/"reports/phase5")
        self.assertEqual(report["study"], "study01")

    def test_plans(self):
        plan = groups()
        self.assertEqual(plan["A"], plan["B"])
        self.assertEqual(len(plan["corrected"]), 18)
        self.assertEqual([sum(r["fits"] for r in group) for group in plan.values()],
                         [3717, 3717, 99, 111, 111, 111])
        self.assertEqual(SEEDS, (101, 202, 303))
        for rows in plan.values():
            keys = [r["id"] for r in rows]
            check_ids(keys, keys)

    def test_missing_duplicate_unexpected(self):
        for keys in (["a"], ["a", "a"], ["a","c"], ["a","b","b"]):
            with self.assertRaises(ValueError):
                check_ids(["a","b"], keys)

    def test_wrong_split_order_and_counts(self):
        y = pd.Series([1]*250+[0]*150)
        valid = json.loads(json.dumps(split_inventory(y), default=lambda x: x.tolist()))
        partition_audit(valid, y)
        for field in ("rows", "counts"):
            bad = copy.deepcopy(valid)
            bad["holdout-70"][0]["test"][field].reverse()
            with self.assertRaises(ValueError):
                partition_audit(bad, y)

    def test_failure_resume_no_duplicate_and_corruption(self):
        study = BASE / ("test_" + timestamp())
        folder = study / "A"
        folder.mkdir(parents=True)
        row = next(r for r in groups()["A"] if r["id"] == "holdout-D1-70-RF")
        args = (study, "A", row, {1: None}, None, {"holdout-70": []})
        fake = dict(configuration=row, folds=[{}], elapsed_seconds=.2, screening_error=None,
                    aggregate=dict(accuracy=dict(mean=.3), auc=dict(mean=.4)), first_fold_only=False)
        with patch("run_phase5.evaluate", side_effect=[ValueError("test"), fake]) as mock:
            with self.assertRaisesRegex(ValueError, "test"):
                run_one(*args)
            self.assertEqual(len(list(folder.glob("*.failure.json"))), 1)
            self.assertEqual(len(list(folder.glob("*.partial.json"))), 1)
            self.assertEqual(run_one(*args), "completed")
            self.assertEqual(run_one(*args), "verified")
            self.assertEqual(mock.call_count, 2)
        marker = next(folder.glob("*.done.json"))
        data = read(marker)
        data["summary"]["fits"] = 999
        with patch("run_phase5.read", side_effect=[data, read(folder/data["file"])]):
            with self.assertRaises(ValueError):
                result(folder, row)
        with patch("run_phase5.digest", return_value="corrupt"):
            with self.assertRaisesRegex(ValueError, "Checksum"):
                result(folder, row)


class NumericTests(unittest.TestCase):
    def test_ties_and_denominators(self):
        fold = dict(truth=[0,0,1,1], predictions=[0,1,1,1], score_type="probability",
                    scores=[.1,.7,.7,.9])
        m = recount(fold, False)
        for name, value in dict(tn=1,fp=1,fn=0,tp=2,accuracy=.75,precision=2/3,recall=1,
                                specificity=.5, f1=.8, auc=.875, fnr=0, fpr=.5).items():
            self.assertAlmostEqual(m[name],value)
        single = recount(dict(fold,truth=[0]*4,predictions=[0]*4),True)
        self.assertTrue(all(single[k] is None for k in ("precision","recall","f1","auc")))
        with self.assertRaises(ValueError):
            recount(dict(fold,scores=[1,2,3,4]),False)

    def test_means_and_population_sd(self):
        scores = [dict(accuracy=.75, auc=None),dict(accuracy=1.,auc=.8)]
        saved = aggregate(scores)
        audit_means(scores, saved, "test")
        self.assertIsNone(saved["auc"]["mean"])
        saved["accuracy"]["std"] = .25
        with self.assertRaises(ValueError):
            audit_means(scores, saved, "test")

    def test_decimal_comparisons(self):
        self.assertEqual(compare("0.10",.1,"T5")["status"], "exact")
        self.assertEqual(compare("0.98",.975,"T5")["status"], "rounded")
        gap = compare("0.987",.9875,"F3")
        self.assertEqual(gap["status"], "approximate")
        self.assertAlmostEqual(gap["points"],.05)
        self.assertEqual(compare("1",.81,"F3")["status"], "mismatch")
        self.assertTrue(compare("1",.81,"F3")["literal_agreement"])
        self.assertEqual(compare("1",None,"F3")["status"], "unavailable")
        self.assertIsNone(compare("0.001",.002,"T10")["points"])

    def test_oracle_bounds(self):
        data = pd.DataFrame({"x":[0,0,1,1]})
        flat = bound(data,pd.Series([0,1,0,1]))
        self.assertEqual(flat,dict(patterns=2,max_accuracy=.5,max_auc=.5))
        self.assertEqual(bound(data,pd.Series([1,1,0,0]))["max_auc"],1)

    def test_discordant_cases_and_alignment(self):
        left = dict(truth=[1]*6, predictions=[1]*6, rows=list(range(6)))
        right = dict(left,predictions=[0]*6)
        self.assertEqual(paired(left,left)["p"],1.)
        stats = paired(left,right)
        self.assertEqual(stats["p"],2/64)
        self.assertEqual(stats["adjusted"],4/64)
        self.assertFalse(stats["reject"])
        with self.assertRaises(ValueError):
            paired(left,dict(right,rows=list(reversed(right["rows"]))))

    def test_supervised_masks_ignore_unseen_records(self):
        frames,y,_ = load_data("corrected",None,None)
        part = split_inventory(y)["cv-10"][0]
        a,b = (part[k]["rows"] for k in ("train","test"))
        for method in (2,6):
            train, test = frames[method].iloc[a],frames[method].iloc[b].copy()
            before,_,state = corrected_fold(train,y.iloc[a],test,method)
            test["age"] = 1e6
            after,_,modified = corrected_fold(train,y.iloc[a],test,method)
            pd.testing.assert_frame_equal(before,after)
            self.assertEqual(state["fill"],modified["fill"])
            np.testing.assert_array_equal(state["maxima"],modified["maxima"])


@unittest.skipUnless((ROOT/"reference/research paper.pdf").exists() and
                     (ROOT/"original_source/MLCkd-Source_Code-main").exists(), "Private source collection absent")
class ReferenceTests(unittest.TestCase):
    def test_complete_paper_joins(self):
        paper = targets()
        self.assertEqual(len(paper),2415)
        self.assertEqual(sum(v[0] in ("T3","T5","T9") for v in paper.values()),357)
        self.assertEqual(set(k for k,m in paper),{r["id"] for r in groups()["A"]})
        self.assertEqual(paper["holdout-D1-80-RF","accuracy"],("F3",9,"1"))
        self.assertEqual(paper["holdout-D1-70-RF","tp"],("T7",10,"77"))

    def test_stored_missing_results(self):
        self.assertEqual(audit_statistics(),dict(ordered_pairs=294,undefined_cells=588,df=0))
        bad = {k for k,v in stored().items() if v=="NaN"}
        self.assertEqual(bad,{("screen-D1-10-KNN","error"),("screen-D2-10-KNN","error")})
