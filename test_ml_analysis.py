# -*- coding: utf-8 -*-
"""
Unit tests για το ML Analysis System (χωρίς εξωτερικές εξαρτήσεις — built-in unittest).

Τα tests που απαιτούν δεδομένα χρησιμοποιούν δείγμα από το dataset
data/measurements.csv (αν υπάρχει)· αλλιώς παραλείπονται.

Εκτέλεση:  python test_ml_analysis.py
"""
import os
import unittest

import numpy as np
import pandas as pd

import ml_analysis as m

DATA_FILE = os.path.join(m.BASE_DIR, "data", "measurements.csv")
_SAMPLE = None


def _load_sample(n=6000):
    """Φορτώνει δείγμα από το dataset μετρήσεων (αν υπάρχει)."""
    global _SAMPLE
    if _SAMPLE is not None:
        return _SAMPLE
    if not os.path.exists(DATA_FILE):
        return None
    df = pd.read_csv(DATA_FILE, nrows=200_000)
    _SAMPLE = df.sample(n=min(len(df), n), random_state=m.RANDOM_STATE).reset_index(drop=True)
    return _SAMPLE


def _require_data(test):
    """Decorator: skip αν δεν υπάρχει dataset."""
    def wrapper(self):
        if _load_sample() is None:
            self.skipTest("Δεν υπάρχει dataset (data/measurements.csv)")
        return test(self)
    return wrapper


def _small_sample(n=3000):
    """Μικρότερο δείγμα για γρήγορα tests."""
    df = _load_sample()
    if df is None:
        return None
    return df.sample(n=min(len(df), n), random_state=m.RANDOM_STATE).reset_index(drop=True)


class TestSchema(unittest.TestCase):
    def test_validate_ok(self):
        df = _small_sample()
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        m.validate_schema(df)

    def test_missing_column(self):
        df = _small_sample()
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        with self.assertRaises(ValueError):
            m.validate_schema(df.drop(columns=["sinr_db"]))

    def test_nan_detected(self):
        df = _small_sample().copy()
        df.loc[0, "rsrp_dbm"] = np.nan
        with self.assertRaises(ValueError):
            m.validate_schema(df)

    def test_empty(self):
        df = _small_sample()
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        with self.assertRaises(ValueError):
            m.validate_schema(df.iloc[0:0])


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.df = _small_sample()
        if self.df is None:
            self.skipTest("Δεν υπάρχει dataset")
        self.df = m.add_features(self.df)

    def test_add_features_columns(self):
        for c in ["dist_center_m", "is_5g_nr", "coverage_quality", "spectral_efficiency"]:
            self.assertIn(c, self.df.columns)

    def test_quality_labels_valid(self):
        self.assertTrue(set(self.df["coverage_quality"].unique()).issubset(set(m.COVERAGE_CLASSES)))

    def test_quality_from_sinr(self):
        low = self.df[self.df["sinr_db"] < 3]
        high = self.df[self.df["sinr_db"] >= 20]
        self.assertTrue((low["coverage_quality"] == "Κακή").all())
        self.assertTrue((high["coverage_quality"] == "Άριστη").all())

    def test_is_5g_flag(self):
        is5g = self.df[self.df["band"] == "N3500"]
        self.assertTrue((is5g["is_5g_nr"] == 1).all())


class TestClassifier(unittest.TestCase):
    def test_train_predict(self):
        df = _small_sample(3000)
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        df = m.add_features(df)
        clf = m.CoverageClassifier()
        metrics = clf.train(df, verbose=False)
        preds = clf.predict(df.head(20))
        self.assertEqual(len(preds), 20)
        self.assertEqual(len(metrics["confusion"]), len(metrics["classes"]))
        self.assertIn("f1_macro", metrics)
        self.assertIn("auc_macro", metrics)
        self.assertIn("baselines", metrics)

    def test_no_leakage_feature(self):
        self.assertNotIn("sinr_db", m.CoverageClassifier.FEATURES)


class TestSINRRegressor(unittest.TestCase):
    def test_train_predict(self):
        df = _small_sample(2000)
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        df = m.add_features(df)
        reg = m.SINRRegressor()
        metrics = reg.train(df, verbose=False)
        self.assertIn("r2", metrics)
        self.assertGreaterEqual(len(metrics["baselines"]), 1)
        self.assertNotIn("sinr_db", m.SINRRegressor.FEATURES)


class TestRegressor(unittest.TestCase):
    def test_train_predict(self):
        df = _small_sample(3000)
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        df = m.add_features(df)
        reg = m.ThroughputRegressor()
        metrics = reg.train(df)
        self.assertIn("r2", metrics)
        self.assertIn("mape", metrics)
        preds = reg.predict(df.head(10))
        self.assertEqual(len(preds), 10)


class TestClustering(unittest.TestCase):
    def test_fit(self):
        df = _small_sample(1000)
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        out = m.AreaClusterer(3).fit_predict(df)
        self.assertIn("cluster", out.columns)
        self.assertEqual(out["cluster"].nunique(), 3)


class TestPopulation(unittest.TestCase):
    def test_population_counts(self):
        df = _small_sample(5000)
        if df is None:
            self.skipTest("Δεν υπάρχει dataset")
        df = m.add_features(df)
        p = m.population_analysis(df)
        self.assertEqual(p["population_urban"], m.POPULATION_URBAN)
        self.assertGreater(p["central_active_users"], 0)
        total = sum(v["share_pct"] for v in p["breakdown"].values())
        self.assertAlmostEqual(total, 100.0, places=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)