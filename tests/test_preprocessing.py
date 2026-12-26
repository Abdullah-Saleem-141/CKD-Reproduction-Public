"""Synthetic edge cases and integration tests on the private, pinned release."""
import csv
import hashlib
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ml_ckdp.data import RAW_COLUMNS, TARGET, load_raw
from ml_ckdp.preprocessing import (
    FEATURES, MEAN_COLUMNS, MODE_COLUMNS, clean_raw, faithful, impute, scale_features,
)
from ml_ckdp.verification import compare

DATA = ROOT / "datasets"
RAW = DATA / "kidney_disease.csv"


class SyntheticChecks(unittest.TestCase):
    def setUp(self):
        # One synthetic row. Unspecified clinical values are deliberately missing.
        self.sample = pd.DataFrame("", columns=RAW_COLUMNS, index=[0], dtype="string")
        self.sample.loc[0, ["id", TARGET]] = ["0", "ckd"]

    def test_bad_csv_is_rejected_before_conversion(self):
        header = ",".join(RAW_COLUMNS)
        record = ",".join(self.sample.iloc[0])
        cases = [("", "header"), (header.replace("bp", "age"), "header"),
                 (header + "\n" + record, "400 records"),
                 (header + "\n" + record + ",extra", "Record 1"),
                 (header + "\n0,ckd", "Record 1"),
                 (header + "\n" + (record + "\n") * 400, "unique")]
        for text, error in cases:
            with self.subTest(expected=error), patch.object(Path, "open", return_value=StringIO(text)):
                with self.assertRaisesRegex(ValueError, error):
                    load_raw(RAW)

    def test_bad_quoting(self):
        text = ",".join(RAW_COLUMNS) + '\n"unterminated'
        with patch.object(Path, "open", return_value=StringIO(text)):
            with self.assertRaises(csv.Error):
                load_raw(RAW)

    def test_token_cleanup_and_numeric_conversion(self):
        self.sample.loc[0, ["pcv", "wc", "rc", "dm", TARGET]] = [
            "\t43", " ? ", " 4.2 ", "\t yes ", "ckd\t"]
        x, y = clean_raw(self.sample)
        self.assertEqual(x.loc[0, "pcv"], 43)
        self.assertEqual(x.loc[0, "rc"], 4.2)
        self.assertTrue(pd.isna(x.loc[0, "wc"]))
        self.assertEqual(x.loc[0, "dm"], "yes")
        self.assertEqual(y.item(), 1)

    def test_unknown_and_ambiguous_values_rejected(self):
        for name, bad in [("rc", "4.m"), ("wc", "inf"), ("pcv", "1?2"), ("bp", "8 0"),
                          ("sg", "1.04"), ("al", "6"), ("dm", "unknown"), ("pc", "NaN")]:
            with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, name):
                clean_raw(self.sample.assign(**{name: bad}))

    def test_missing_or_unknown_target_never_imputed(self):
        for value in ("", "?", "disease", "0", pd.NA):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, TARGET):
                clean_raw(self.sample.assign(classification=value))

    def test_mode_tie_mean_and_constant_scaling(self):
        x = pd.DataFrame(2.0, columns=FEATURES, index=range(3))
        x["age"] = [10, 30, np.nan]
        x["dm_le"] = [1, 0, np.nan]
        filled, _ = impute(x)
        self.assertEqual(filled.loc[2, "age"], 20)
        self.assertEqual(filled.loc[2, "dm_le"], 0)
        scaled, _ = scale_features(filled)
        np.testing.assert_array_equal(scaled["age"], [0, 1, 0.5])
        np.testing.assert_array_equal(scaled["bp"], [0, 0, 0])

    def test_no_undefined_imputation_or_scaling(self):
        x = pd.DataFrame(1.0, columns=FEATURES, index=[0])
        with self.assertRaisesRegex(ValueError, "rc"):
            impute(x.assign(rc=np.nan))
        with self.assertRaises(ValueError):
            scale_features(x.assign(wc=np.inf))
        for extra in ("id", TARGET, "Unnamed: 0"):
            with self.assertRaises(ValueError):
                scale_features(x.assign(**{extra: 0}))

    def test_comparison_distinguishes_rounding_from_actual_mismatch(self):
        a = pd.DataFrame({"age": [1/3, 0.5], "classification": [1, 0]})
        b = a.assign(age=[0.333333333, 0.6], classification=[1, 1])
        stats = compare(a, b, "MinMax", a[["age"]])
        self.assertEqual(stats["different"], 3)
        self.assertEqual(stats["outside_precision_hypothesis"], 2)
        self.assertFalse(stats["target_identical"])
        with self.assertRaises(ValueError):
            compare(a, b.iloc[::-1], "MinMax", a[["age"]])


class ReleaseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw(RAW)
        cls.result = faithful(cls.raw)

    def test_release_shape_order_and_id(self):
        self.assertEqual(self.raw.shape, (400, 26))
        self.assertEqual(self.raw["id"].nunique(), 400)
        expected = "age bp sg al su bgr bu sc sod pot hemo pcv wc rc rbc_le pc_le pcc_le " \
                   "ba_le htn_le dm_le cad_le appet_le pe_le ane_le classification"
        for frame in (self.result.preprocessed, self.result.normalized):
            self.assertEqual(frame.shape, (400, 25))
            self.assertEqual(list(frame), expected.split())
            self.assertTrue(frame.index.equals(self.raw.index))

    def test_target_sequence_and_counts(self):
        expected = self.raw[TARGET].str.strip().map({"ckd": 1, "notckd": 0})
        self.assertEqual(expected.value_counts().to_dict(), {1: 250, 0: 150})
        for frame in (self.result.preprocessed, self.result.normalized):
            pd.testing.assert_series_equal(frame[TARGET], expected, check_exact=True)
        self.assertEqual(list(self.result.scaler.feature_names_in_), list(FEATURES))

    def test_encoding_observed_and_missing_positions(self):
        pairs = {"rbc": ("abnormal", "normal"), "pc": ("abnormal", "normal"),
                 "ba": ("notpresent", "present"), "pcc": ("notpresent", "present"),
                 "appet": ("good", "poor")}
        for name in ("htn", "dm", "cad", "pe", "ane"):
            pairs[name] = ("no", "yes")
        for name, (negative, positive) in pairs.items():
            codes = {negative: 0, positive: 1}
            self.assertEqual(self.result.mappings[name], codes)
            expected = self.raw[name].str.strip().map(codes).astype(float)
            pd.testing.assert_series_equal(self.result.before_imputation[name + "_le"],
                                           expected, check_names=False, check_exact=True)

    def test_imputation_preserves_observations(self):
        before = self.result.before_imputation
        self.assertEqual(int(before.isna().sum().sum()), 1012)
        self.assertEqual(set(MEAN_COLUMNS), set("age bp bgr bu sc sod pot hemo pcv wc rc".split()))
        self.assertEqual(set(MODE_COLUMNS), set(FEATURES) - set(MEAN_COLUMNS))
        for col in FEATURES:
            values = before[col]
            observed = values.dropna()
            fill = (observed.mean() if col in MEAN_COLUMNS else observed.value_counts().idxmax())
            actual = self.result.preprocessed[col]
            np.testing.assert_array_equal(actual[values.notna()], observed)
            np.testing.assert_allclose(actual[values.isna()], fill, rtol=1e-14)
        self.assertEqual(self.result.preprocessed.isna().sum().sum(), 0)

    def test_minmax_arithmetic_and_range(self):
        before = self.result.preprocessed.loc[:, list(FEATURES)]
        expected = (before - before.min()) / (before.max() - before.min())
        scaled = self.result.normalized.loc[:, list(FEATURES)]
        self.assertTrue(np.isfinite(scaled).all().all())
        np.testing.assert_allclose(scaled, expected, atol=1e-13, rtol=0)
        np.testing.assert_allclose(scaled.min(), 0, atol=1e-14)
        np.testing.assert_allclose(scaled.max(), 1, atol=1e-14, rtol=0)

    def test_identifier_and_target_do_not_affect_predictors(self):
        swapped = self.raw.assign(id=self.raw["id"].iloc[::-1].to_numpy(), classification="notckd")
        other = faithful(swapped)
        self.assertTrue((other.normalized[TARGET] == 0).all())
        pd.testing.assert_frame_equal(other.normalized.drop(columns=TARGET),
                                      self.result.normalized.drop(columns=TARGET), check_exact=True)

    def test_determinism_and_input_preservation(self):
        saved = self.raw.copy(deep=True)
        repeat = faithful(self.raw)
        pd.testing.assert_frame_equal(self.raw, saved, check_exact=True)
        for attr in ("preprocessed", "normalized"):
            pd.testing.assert_frame_equal(getattr(repeat, attr), getattr(self.result, attr),
                                          check_exact=True)
        for line in (ROOT / "docs/inputs.sha256").read_text().splitlines():
            expected, path = line.split("  ", 1)
            if path in ("datasets/kidney_disease.csv", "datasets/PreProcessed.csv", "datasets/MinMax.csv"):
                self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected)

    def test_release_schema_gap_and_no_target_difference(self):
        for stage, actual in (("PreProcessed", self.result.preprocessed),
                              ("MinMax", self.result.normalized)):
            ref = pd.read_csv(DATA / f"{stage}.csv", float_precision="round_trip")
            diff = compare(actual, ref, stage, self.result.before_imputation)
            self.assertEqual(diff["actual_only"], ["pcv", "rc"] if stage == "PreProcessed" else [])
            self.assertEqual(diff["reference_only"], [])
            self.assertTrue(diff["shared_order_equal"])
            self.assertTrue(diff["target_identical"])


if __name__ == "__main__":
    unittest.main()
