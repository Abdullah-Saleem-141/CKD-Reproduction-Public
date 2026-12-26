"""Check dynamic selection independently of the published projection."""
import sys
import unittest
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ml_ckdp.data import load_raw
from ml_ckdp.evidence import DATA, original
from ml_ckdp.feature_selection import PUBLISHED, compare_dataset, project, select, validate
from ml_ckdp.preprocessing import FEATURES, faithful


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = DATA / "MinMax.csv"
        original(path)
        frame = pd.read_csv(path)
        cls.x, cls.y = frame.drop(columns="classification"), frame.classification
        cls.results = {k: select(k, cls.x, cls.y) for k in PUBLISHED}

    def test_schema_labels_and_range(self):
        for x in (self.x.iloc[:, ::-1], self.x.assign(id=0), self.x.assign(label=self.y),
                  self.x.assign(age=np.nan), self.x.assign(age=-.01), self.x.assign(age=1.1)):
            with self.assertRaises(ValueError):
                validate(x, self.y)
        for y in (self.y.iloc[::-1], self.y * 2):
            with self.assertRaises(ValueError):
                validate(self.x, y)
        with self.assertRaises(ValueError):
            select(0, self.x, self.y)

    def test_dynamic_masks_and_release_headers(self):
        self.assertEqual([len(v) for v in PUBLISHED.values()], [22, 18, 7, 11, 11, 2, 11])
        for k, (names, _) in self.results.items():
            path = DATA / f"Dataset_{k}.csv"
            original(path)
            self.assertEqual(names, PUBLISHED[k])
            out = project(self.x, self.y, names)
            pd.testing.assert_frame_equal(out, pd.read_csv(path), check_exact=True)
            self.assertTrue(out.label.equals(self.y))

    def test_mask_is_computed(self):
        changed = self.x.copy()
        changed["age"] = self.y
        names, _ = select(3, changed, self.y)
        self.assertIn("age", names)
        self.assertNotIn("age", PUBLISHED[3])

    def test_no_identifier_target_or_reordering(self):
        for names in (["id"], ["label"], ["classification"], ["age", "age"], ["bp", "age"]):
            with self.assertRaises(ValueError):
                project(self.x, self.y, names)

    def test_correlation_includes_previously_removed_columns(self):
        names, info = self.results[1]
        self.assertEqual(info["threshold"], .7)
        self.assertEqual(info["pairs"], [("hemo", "pcv"), ("pcv", "rc")])
        self.assertEqual(set(FEATURES) - set(names), {"pcv", "rc"})

    def test_chi_square_and_variance(self):
        names, chi = self.results[2]
        self.assertEqual(chi["alpha"], .05)
        self.assertEqual(names, list(self.x.columns[chi["p_values"] < .05]))
        self.assertTrue((chi["scores"] >= 0).all())
        names, variance = self.results[3]
        self.assertEqual(variance["threshold"], .1)
        np.testing.assert_allclose(variance["scores"], self.x.var(ddof=0))
        self.assertEqual(names, list(self.x.columns[variance["scores"] > .1]))

    def test_rfecv(self):
        names, detail = self.results[4]
        self.assertEqual((detail["step"], detail["min_features"], detail["scoring"]), (1, 4, "accuracy"))
        self.assertIn("StratifiedKFold(n_splits=5", detail["cv"])
        self.assertEqual(detail["forest"]["random_state"], 13)
        self.assertEqual(detail["forest"]["n_estimators"], 10)
        self.assertEqual(len(detail["scores"]), 21)
        self.assertEqual(names, list(self.x.columns[detail["ranks"] == 1]))

    def test_forward_selection(self):
        names, info = self.results[5]
        self.assertEqual((info["cv"], info["scoring"]), (0, "r2"))
        previous = set()
        for subset in info["subsets"]:
            self.assertTrue(previous < set(subset))
            self.assertEqual(len(subset), len(previous)+1)
            previous = set(subset)
        self.assertEqual(set(names), previous)

    def test_signed_coefficients(self):
        for k, alpha, threshold in ((6, .01, .1), (7, .3, 0)):
            names, info = self.results[k]
            self.assertEqual((info["params"]["alpha"], info["threshold"]), (alpha, threshold))
            self.assertEqual(names, list(self.x.columns[info["scores"] > threshold]))
            self.assertGreater((abs(info["scores"]) > threshold).sum(), len(names))

    def test_full_precision_round_trip_and_comparison(self):
        b = faithful(load_raw(DATA / "kidney_disease.csv")).normalized
        for names in PUBLISHED.values():
            original_frame = project(self.x, self.y, names)
            full = project(b[list(FEATURES)], b.classification, names)
            copy = pd.read_csv(StringIO(full.to_csv(index=False)), float_precision="round_trip")
            self.assertTrue(copy.equals(full))
            report = compare_dataset(copy, original_frame)
            self.assertTrue(report["same_order"] and report["labels_equal"])
            self.assertEqual(report["over_half_9dp"], 0)
            copy.iloc[0, 0] += .01
            self.assertEqual(compare_dataset(copy, original_frame)["over_half_9dp"], 1)
