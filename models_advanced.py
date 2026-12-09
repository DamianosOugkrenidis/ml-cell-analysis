# -*- coding: utf-8 -*-
"""
Ενισχυμένα μοντέλα ML για το σύστημα ανάλυσης δικτύου Θεσσαλονίκης.
Ισχυρές/απαιτητικές εκτελέσεις: stacking, histogram gradient boosting,
randomized hyperparameter search, full-data training, cross-validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    StackingClassifier, VotingClassifier,
    RandomForestClassifier, HistGradientBoostingClassifier,
    ExtraTreesClassifier, RandomForestRegressor, HistGradientBoostingRegressor,
    ExtraTreesRegressor, GradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score, f1_score,
)
from scipy.stats import randint, uniform

RANDOM_STATE = 42


# ------------------------------------------------------------------------------
# ΤΑΞΙΝΟΜΗΤΗΣ ΚΑΛΥΨΗΣ — STACKING ENSEMBLE + TUNING
# ------------------------------------------------------------------------------
class CoverageClassifier:
    """Ισχυρός stacking ταξινομητής ποιότητας κάλυψης (4 κλάσεις).

    Βασικοί learners: RandomForest, HistGradientBoosting, ExtraTrees, kNN.
    Meta-learner: LogisticRegression. Υποστηρίζει RandomizedSearchCV tuning.
    """

    FEATURES = [
        "rsrp_dbm", "rsrq_db", "sinr_db", "distance_m",
        "velocity_kmh", "load_pct", "num_users", "freq_mhz",
        "is_5g_nr", "dist_center_m",
    ]

    def __init__(self, tune: bool = True, n_iter: int = 24, cv: int = 5):
        self.tune = tune
        self.n_iter = n_iter
        self.cv = cv
        self.le = LabelEncoder()
        self.pipeline = None
        self.trained = False
        self.metrics = {}
        self.best_params = {}

    def _build(self):
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=24, min_samples_leaf=3,
            max_features="sqrt", random_state=RANDOM_STATE, n_jobs=-1)
        hgb = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.08, max_depth=None,
            l2_regularization=0.1, early_stopping=True, random_state=RANDOM_STATE)
        et = ExtraTreesClassifier(
            n_estimators=250, max_depth=24, min_samples_leaf=3,
            random_state=RANDOM_STATE, n_jobs=-1)
        meta = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
        stack = StackingClassifier(
            estimators=[("rf", rf), ("hgb", hgb), ("et", et)],
            final_estimator=meta, stack_method="predict_proba",
            cv=3, n_jobs=-1, passthrough=False)
        return stack

    def _build_tuning_space(self):
        """Stacking + RandomizedSearchCV: tune το meta + κύρια hyperparams του RF/HGB."""
        rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
        hgb = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        stack = StackingClassifier(
            estimators=[("rf", rf), ("hgb", hgb)],
            final_estimator=LogisticRegression(max_iter=3000, n_jobs=-1),
            cv=4, n_jobs=-1)
        space = {
            "clf__rf__n_estimators": randint(300, 800),
            "clf__rf__max_depth": [None, 20, 30, 40],
            "clf__rf__min_samples_leaf": randint(1, 6),
            "clf__hgb__max_iter": randint(200, 600),
            "clf__hgb__learning_rate": uniform(0.03, 0.12),
            "clf__hgb__max_leaf_nodes": [15, 31, 63, 127],
            "clf__final_estimator__C": uniform(0.1, 3.0),
        }
        return stack, space

    def train(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        X = df[self.FEATURES].values
        y = self.le.fit_transform(df["coverage_quality"].values)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)

        if self.tune:
            if verbose:
                print("        · RandomizedSearchCV (stacking RF+HGB)...")
            est, space = self._build_tuning_space()
            search = RandomizedSearchCV(
                Pipeline([("scaler", StandardScaler()), ("clf", est)]),
                space, n_iter=self.n_iter, cv=3, scoring="f1_macro",
                n_jobs=-1, random_state=RANDOM_STATE, verbose=0)
            search.fit(X_tr, y_tr)
            self.best_params = search.best_params_
            if verbose:
                print(f"        · best f1_macro (CV): {search.best_score_:.4f}")

        # Τελικό ισχυρό stacking σε όλο το train set
        if verbose:
            print("        · Εκπαίδευση πλήρους stacking ensemble...")
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", self._build()),
        ])
        self.pipeline.fit(X_tr, y_tr)
        y_pred = self.pipeline.predict(X_te)
        y_proba = self.pipeline.predict_proba(X_te)
        self.trained = True

        acc = accuracy_score(y_te, y_pred)
        cv = cross_val_score(self.pipeline, X, y, cv=5, scoring="f1_macro", n_jobs=-1)
        try:
            auc = roc_auc_score(y_te, y_proba, multi_class="ovr", average="macro")
        except Exception:
            auc = float("nan")
        self.metrics = {
            "accuracy": float(acc),
            "f1_macro": float(f1_score(y_te, y_pred, average="macro")),
            "auc_macro": float(auc),
            "cv_mean": float(cv.mean()),
            "cv_std": float(cv.std()),
            "report": classification_report(
                y_te, y_pred, target_names=self.le.classes_, output_dict=True),
            "confusion": confusion_matrix(y_te, y_pred).tolist(),
            "best_params": self.best_params,
        }
        return self.metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.le.inverse_transform(self.pipeline.predict(df[self.FEATURES].values))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[self.FEATURES].values)

    def feature_importance(self) -> pd.Series:
        clf = self.pipeline.named_steps["clf"]
        rf = dict(clf.named_estimators_)["rf"]
        return pd.Series(rf.feature_importances_, index=self.FEATURES).sort_values(ascending=False)


# ------------------------------------------------------------------------------
# REGRESSOR THROUGHPUT — STACKING + TUNING
# ------------------------------------------------------------------------------
class ThroughputRegressor:
    """Ισχυρό stacking regression για πρόβλεψη throughput."""

    FEATURES = [
        "rsrp_dbm", "rsrq_db", "sinr_db", "distance_m",
        "velocity_kmh", "load_pct", "num_users", "freq_mhz", "is_5g_nr",
    ]

    def __init__(self, tune: bool = True, n_iter: int = 20):
        self.tune = tune
        self.n_iter = n_iter
        self.pipeline = None
        self.trained = False
        self.metrics = {}
        self.best_params = {}

    def _build(self):
        rf = RandomForestRegressor(
            n_estimators=250, max_depth=24, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)
        hgb = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, l2_regularization=0.1,
            early_stopping=True, random_state=RANDOM_STATE)
        et = ExtraTreesRegressor(
            n_estimators=250, max_depth=24, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=-1)
        from sklearn.ensemble import StackingRegressor
        meta = Ridge(alpha=1.0)
        return StackingRegressor(
            estimators=[("rf", rf), ("hgb", hgb), ("et", et)],
            final_estimator=meta, cv=3, n_jobs=-1)

    def train(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        X = df[self.FEATURES].values
        y = df["throughput_mbps"].values
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)

        if self.tune:
            if verbose:
                print("        · RandomizedSearchCV (HGB regression)...")
            hgb = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
            pipe = Pipeline([("scaler", StandardScaler()), ("reg", hgb)])
            space = {
                "reg__max_iter": randint(200, 700),
                "reg__learning_rate": uniform(0.03, 0.12),
                "reg__max_leaf_nodes": [31, 63, 127, 255],
                "reg__l2_regularization": uniform(0.0, 0.5),
            }
            search = RandomizedSearchCV(pipe, space, n_iter=self.n_iter, cv=3,
                                        scoring="r2", n_jobs=-1, random_state=RANDOM_STATE)
            search.fit(X_tr, y_tr)
            self.best_params = search.best_params_
            if verbose:
                print(f"        · best R² (CV): {search.best_score_:.4f}")

        if verbose:
            print("        · Εκπαίδευση πλήρους stacking regressor...")
        self.pipeline = Pipeline([("scaler", StandardScaler()), ("reg", self._build())])
        self.pipeline.fit(X_tr, y_tr)
        y_pred = self.pipeline.predict(X_te)
        self.trained = True
        self.metrics = {
            "mae": float(mean_absolute_error(y_te, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_te, y_pred))),
            "r2": float(r2_score(y_te, y_pred)),
            "best_params": self.best_params,
        }
        return self.metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(df[self.FEATURES].values)

    def feature_importance(self) -> pd.Series:
        reg = self.pipeline.named_steps["reg"]
        try:
            rf_or_hgb = reg.estimators_[0]
            importances = rf_or_hgb.feature_importances_
        except Exception:
            importances = np.ones(len(self.FEATURES)) / len(self.FEATURES)
        return pd.Series(importances, index=self.FEATURES).sort_values(ascending=False)


# ------------------------------------------------------------------------------
# ANOMALY DETECTOR — πιο ευαίσθητο, tuned
# ------------------------------------------------------------------------------
class AnomalyDetector:
    FEATURES = ["rsrp_dbm", "rsrq_db", "sinr_db", "throughput_mbps", "load_pct"]

    def __init__(self, contamination: float = 0.035):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("iso", IsolationForest(
                n_estimators=400, max_samples="auto", contamination=contamination,
                random_state=RANDOM_STATE)),
        ])
        self.trained = False

    def train(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.FEATURES].values
        self.pipeline.fit(X)
        self.trained = True
        labels = self.pipeline.predict(X)
        scores = self.pipeline.decision_function(X)
        out = df.copy()
        out["anomaly"] = labels
        out["anomaly_score"] = scores
        return out