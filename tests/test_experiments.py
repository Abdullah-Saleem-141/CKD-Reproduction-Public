"""Protocol, metric, fresh estimator, persistence and leakage checks."""
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from ml_ckdp.data import load_raw
from ml_ckdp.evaluation import aggregate, corrected_fold, metrics, split_inventory, splits
from ml_ckdp.evidence import DATA, RUNS, timestamp
from ml_ckdp.experiments import configurations, evaluate, evaluate_fold, manifest_text, screening_rank
from ml_ckdp.feature_selection import select
from ml_ckdp.models import MAIN, MODELS, inventory, make_model
from ml_ckdp.preprocessing import clean_raw
from run_experiments import MANIFEST, SMOKE, checkpoint, load_data, run


class ModelTests(unittest.TestCase):
    def test_effective_parameters_and_instances(self):
        catalog = inventory()
        self.assertEqual(len(catalog), 23)
        for key, record in catalog.items():
            protocol, name = key.split("-")
            first, second = make_model(name, protocol), make_model(name, protocol)
            self.assertIsNot(first, second)
            self.assertIsInstance(first, MODELS[name])
            self.assertEqual(set(record["effective"]), set(first.get_params()))
            seeded = protocol == "holdout" and name in ("DT", "RF", "GB", "AdaB", "XGB")
            self.assertEqual(record["effective"].get("random_state"), 42 if seeded else None)
            if name == "SVM":
                self.assertEqual(first.probability, protocol != "screen")
        self.assertEqual(catalog["cv-RF"]["effective"]["n_estimators"], 100)
        self.assertEqual(catalog["screen-KNN"]["effective"]["n_neighbors"], 5)
        self.assertEqual(catalog["screen-LR"]["effective"]["solver"], "lbfgs")
        self.assertEqual(catalog["cv-NB"]["estimator"], "GaussianNB")

    def test_invalid_configuration(self):
        for name, protocol in (("LR", "holdout"), ("KNN", "cv"), ("new", "screen"), ("NB", "x")):
            with self.assertRaises(ValueError):
                make_model(name, protocol)

    def test_fit_and_predict_synthetic_examples(self):
        random = np.random.default_rng(123)
        x = pd.DataFrame(random.random((50, 2)), columns=["age", "bp"])
        y = pd.Series([0, 1] * 25)
        for name in MODELS:
            with self.subTest(name=name):
                row = {"model": name, "protocol": "screen"}
                result = evaluate_fold(row, x[:40], x[40:], y[:40], y[40:])
                self.assertEqual(result["features"], ["age", "bp"])
                self.assertEqual(result["predictions"].shape, (10,))
                self.assertTrue(set(result["predictions"]) <= {0, 1})
                self.assertEqual(result["scores"].shape, (10,))
                self.assertEqual(result["score_type"], "decision" if name == "SVM" else "probability")
                self.assertIsNone(result["metrics"]["auc"])

    def test_reject_alignment_and_order_changes(self):
        x = pd.DataFrame({"age": range(8), "bp": range(8)})
        y = pd.Series([0, 1] * 4)
        for test, labels in ((x.iloc[4:, ::-1], y[4:]), (x[4:], y[4:][::-1]), (x[:4], y[:4])):
            with self.assertRaises(ValueError):
                evaluate_fold({}, x[:4], test, y[:4], labels)


class MetricTests(unittest.TestCase):
    def test_known_matrix_and_auc(self):
        m = metrics([0, 0, 1, 1], [0, 0, 1, 0], [.1, .4, .8, .35])
        self.assertEqual([m[k] for k in ("tn", "fp", "fn", "tp")], [2, 0, 1, 1])
        self.assertEqual([m[k] for k in ("accuracy", "precision", "recall", "specificity",
                                         "f1", "fnr", "fpr", "auc")],
                         [.75, 1, .5, 1, 2/3, .5, 0, .75])
        self.assertEqual(metrics([0, 1], [0, 0], [.2, .4])["auc"], 1)

    def test_single_class_and_undefined(self):
        m = metrics([0, 0], [0, 0], [.2, .3])
        for k in ("precision", "recall", "fnr", "auc", "f1"):
            self.assertIsNone(m[k])
        self.assertEqual(m["accuracy"], 1)
        self.assertIsNone(metrics([1], [1])["specificity"])

    def test_bad_labels_shapes_and_scores(self):
        for y, pred, p in (([0], [2], None), ([0], [], None), ([0], [[1]], None),
                           ([0], [0], [1.1]), ([0], [0], [np.nan]), ([2], [1], None)):
            with self.assertRaises(ValueError):
                metrics(y, pred, p)

    def test_unweighted_means_and_missing_fold(self):
        values = aggregate([{"accuracy": 1, "auc": None}, {"accuracy": .5, "auc": .7}])
        self.assertEqual(values["accuracy"], dict(mean=.75, std=.25, undefined=0))
        self.assertEqual(values["auc"], dict(mean=None, std=None, undefined=1))


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = clean_raw(load_raw(DATA / "kidney_disease.csv"))
        cls.parts = split_inventory(cls.y)

    def test_holdout_rounding_and_membership(self):
        for ratio, n, positives in ((70, 121, 77), (80, 80, 52), (90, 40, 26)):
            fold = self.parts[f"holdout-{ratio}"][0]
            a, b = fold["train"]["rows"], fold["test"]["rows"]
            self.assertEqual((len(a), len(b)), (400-n, n))
            self.assertFalse(set(a) & set(b))
            self.assertEqual(fold["test"]["counts"][1], positives)
            reference = train_test_split(self.y, test_size=1 - ratio/100, random_state=42)
            np.testing.assert_array_equal(reference[0].index, a)
            np.testing.assert_array_equal(reference[1].index, b)
        self.assertEqual(len(train_test_split(self.y, test_size=.3, random_state=42)[1]), 120)

    def test_screening_is_ordered_and_not_stratified(self):
        folds = self.parts["screen-10"]
        self.assertEqual(sum(0 in f["test"]["counts"] for f in folds), 9)
        np.testing.assert_array_equal(np.concatenate([f["test"]["rows"] for f in folds]), np.arange(400))

    def test_shuffled_kfold_coverage_and_sizes(self):
        for k in (10, 20, 30):
            folds = self.parts[f"cv-{k}"]
            self.assertEqual(len(folds), k)
            coverage = []
            for f in folds:
                a, b = f["train"]["rows"], f["test"]["rows"]
                self.assertFalse(set(a) & set(b))
                self.assertEqual(len(a)+len(b), 400)
                self.assertIn(len(b), (400//k, int(np.ceil(400/k))))
                self.assertTrue(min(f["test"]["counts"]) > 0)
                coverage.extend(b)
            self.assertEqual(sorted(coverage), list(range(400)))
            self.assertNotEqual(coverage, sorted(coverage))
        with self.assertRaises(ValueError):
            splits("cv", 15, 400)

    def test_training_only_fit_and_holdout_extreme(self):
        a, b = splits("holdout", 80, 400)[0]
        training, test = self.x.iloc[a], self.x.iloc[b].copy()
        first, _, state = corrected_fold(training, self.y.iloc[a], test, 1)
        test.iloc[0, 0] = 10000
        test.iloc[1, 0] = np.nan
        second, held, altered = corrected_fold(training, self.y.iloc[a], test, 1)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(state["fill"], altered["fill"])
        self.assertAlmostEqual(state["fill"]["age"], training.age.mean())
        self.assertGreater(held.age.iloc[0], 1)
        self.assertFalse(held.isna().any().any())
        self.assertEqual(list(second), list(held))
        with self.assertRaises(ValueError):
            corrected_fold(training, self.y.iloc[a], training, 1)
        test.loc[test.index[0], "htn"] = "unseen"
        with self.assertRaises(ValueError):
            corrected_fold(training, self.y.iloc[a], test, 1)

    def test_selector_refitted_inside_corrected_folds(self):
        # Only two real partitions for an integration check. No corrected research grid is run.
        x = self.x.copy()
        x.index = pd.RangeIndex(400)
        partitions = self.parts["cv-10"][:2]
        row = dict(model="NB", protocol="cv", dataset=3, fits=2)
        with patch("ml_ckdp.evaluation.select", wraps=select) as selector:
            result = evaluate(row, x, self.y, partitions, corrected=True)
            self.assertEqual(selector.call_count, 2)
            for call, part, fold in zip(selector.call_args_list, partitions, result["folds"]):
                self.assertEqual(list(call.args[2].index), list(part["train"]["rows"]))
                self.assertFalse(set(call.args[2].index) & set(fold["rows"]))
                self.assertIsNotNone(fold["learned"])

    def test_corrected_rejects_global_projection(self):
        with self.assertRaises(ValueError):
            load_data("corrected", "features_1", "B")


class RunnerTests(unittest.TestCase):
    def test_manifest_uniqueness_and_fit_counts(self):
        rows = list(configurations())
        self.assertEqual(MANIFEST.read_text(encoding="utf-8"), manifest_text())
        self.assertEqual(len(rows), 357)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertEqual(Counter(r["protocol"] for r in rows), {"screen": 63, "holdout": 147, "cv": 147})
        for protocol, count in (("screen", 630), ("holdout", 147), ("cv", 2940)):
            configs = [r for r in rows if r["protocol"] == protocol]
            self.assertEqual(sum(r["fits"] for r in configs), count)
            self.assertEqual(set(r["dataset"] for r in configs), set(range(1, 8)))
            self.assertEqual(set(r["model"] for r in configs), set(MODELS if protocol == "screen" else MAIN))
        self.assertTrue(set(SMOKE) < {r["id"] for r in rows})

    def test_full_grid_is_gated(self):
        with self.assertRaisesRegex(ValueError, "approval"):
            run(Mock(mode="full", ids=None, phase5_approved=False))

    def test_ranking_requires_all_datasets_and_retains_tie_order(self):
        with self.assertRaises(ValueError):
            screening_rank({})
        values = {r["id"]: .2 for r in configurations() if r["protocol"] == "screen"}
        self.assertEqual(screening_rank(values)["best_seven"], list(MODELS)[:7])

    def test_failure_log_retry_and_skip(self):
        folder = RUNS / f"test_{timestamp()}"
        folder.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "simulated"):
            checkpoint(folder, "probe", Mock(side_effect=ValueError("simulated test failure")))
        failure = next(folder.glob("*.failure.json"))
        self.assertIn("simulated", json.loads(failure.read_text())["error"])
        self.assertFalse(list(folder.glob("*.done.json")))
        sample = dict(folds=[{}], elapsed_seconds=0, screening_error=None, first_fold_only=True,
                      aggregate=dict(accuracy=dict(mean=.5), auc=dict(mean=None)))
        compute = Mock(return_value=sample)
        saved, status = checkpoint(folder, "probe", compute)
        self.assertEqual(status, "completed")
        self.assertEqual(checkpoint(folder, "probe", compute), (saved, "verified"))
        self.assertEqual(compute.call_count, 1)
        with patch("run_experiments.digest", return_value="bad"), self.assertRaises(ValueError):
            checkpoint(folder, "probe", compute)
