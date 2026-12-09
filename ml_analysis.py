# -*- coding: utf-8 -*-
"""
================================================================================
 ML ANALYSIS SYSTEM — ΚΕΝΤΡΟ ΕΚΠΟΜΠΗΣ ΘΕΣΣΑΛΟΝΙΚΗΣ (Καρόλου Ντυλ)
================================================================================
 Σύστημα ανάλυσης ραδιοκάλυψης δικτύου κινητών επικοινωνιών με Μηχανική Μάθηση.

 Επιστημονικός στόχος:
   - Πρόβλεψη SINR (παλινδρόμηση) από μετρήσιμα μεγέθη που ΔΕΝ περιέχουν SINR.
   - Πρόβλεψη Throughput (παλινδρόμηση).
   - Κατηγοριοποίηση ποιότητας κάλυψης (4 κλάσεις) — με ρητό έλεγχο leakage.
   - Ανίχνευση ανωμαλιών (Isolation Forest).
   - Ομαδοποίηση περιοχών (k-means).
   - CRN-style δείκτες (spectral efficiency, spectrum opportunity).

 Μεθοδολογία:
   - Holdout split (75/25) + 5-fold cross-validation.
   - Baseline σύγκριση μοντέλων (Dummy, Linear, RF/HGB) για αιτιολόγηση επιλογής.
   - Προαιρετικό RandomizedSearchCV hyperparameter tuning.
   - Πλούσιες μετρικές (balanced acc, macro-F1, AUC, MAE/RMSE/R²/MAPE).

 Το σύστημα διαβάζει dataset μετρήσεων από το --data.

 Χρήση:
     python ml_analysis.py --data measurements.csv
     python ml_analysis.py --data measurements.csv --tune
     python ml_analysis.py --data measurements.csv --no-charts
     python ml_analysis.py --test

 Implementation: Damianos Ougkrenidis - Digital Systems Engineer
================================================================================
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, HistGradientBoostingClassifier,
    HistGradientBoostingRegressor, IsolationForest,
)
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error,
)
from scipy.stats import randint

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

CENTER_LAT = 40.6265
CENTER_LON = 22.9515

POPULATION_URBAN = 1_300_000
SUBSCRIBERS_REGION = 950_000
ACTIVE_RATIO = 0.35
CENTRAL_SHARE = 0.06

COVERAGE_CLASSES = ["Κακή", "Μέτρια", "Καλή", "Άριστη"]

REQUIRED_COLUMNS = [
    "lat", "lon", "band", "freq_mhz", "bw_mhz", "rsrp_dbm", "rsrq_db",
    "sinr_db", "throughput_mbps", "distance_m", "velocity_kmh", "load_pct", "num_users",
]

AUTHOR = "Damianos Ougkrenidis - Digital Systems Engineer"


# ==============================================================================
# Φόρτωση & έλεγχος δεδομένων
# ==============================================================================

def validate_schema(df: pd.DataFrame) -> None:
    """Ελέγχει ότι το dataset έχει τις απαιτούμενες στήλες και έγκυρες τιμές."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Το dataset λείπει στήλες: " + ", ".join(missing) +
                         "\nΑπαιτούμενες: " + ", ".join(REQUIRED_COLUMNS))
    if len(df) == 0:
        raise ValueError("Το dataset είναι κενό.")
    nulls = df[REQUIRED_COLUMNS].isna().sum()
    bad = nulls[nulls > 0]
    if len(bad) > 0:
        raise ValueError("Υπάρχουν NaN στις στήλες: " +
                         ", ".join(f"{c}={int(v)}" for c, v in bad.items()))


def load_dataset(path: str) -> pd.DataFrame:
    """Φορτώνει dataset (parquet ή csv), επικυρώνει και βελτιστοποιεί τύπους."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"Δεν βρέθηκε dataset: {path}\n"
            f"Δώσε υπάρχον dataset: python ml_analysis.py --data <αρχείο.csv|parquet>")
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    validate_schema(df)
    floats = df.select_dtypes(include=["float64"]).columns
    df[floats] = df[floats].astype("float32")
    return df


# ==============================================================================
# Feature engineering
# ==============================================================================

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Προσθέτει παράγωγα χαρακτηριστικά και ετικέτες ποιότητας κάλυψης."""
    df = df.copy()
    dlat = (df["lat"] - CENTER_LAT) * 111_320.0
    dlon = (df["lon"] - CENTER_LON) * 111_320.0 * np.cos(np.radians(CENTER_LAT))
    df["dist_center_m"] = np.sqrt(dlat ** 2 + dlon ** 2)
    df["is_5g_nr"] = (df["band"] == "N3500").astype(int)
    df["is_low_band"] = df["freq_mhz"].le(900).astype(int)
    df["noise_dbm"] = -174.0 + 10 * np.log10(df["freq_mhz"] * 1e6)
    df["spectral_efficiency"] = df["throughput_mbps"] / df["bw_mhz"].clip(lower=1)
    theta = 0.1
    rate = df["throughput_mbps"].clip(lower=0.01)
    df["effective_capacity"] = -(1.0 / theta) * np.log(np.exp(-theta * rate) + 1e-12)
    s = df["sinr_db"].values
    df["coverage_quality"] = np.select(
        [s < 3, s < 10, s < 20], ["Κακή", "Μέτρια", "Καλή"], default="Άριστη")
    df["handover_risk"] = (
        (df["rsrp_dbm"] < -110) | ((df["velocity_kmh"] > 60) & (df["rsrp_dbm"] < -100))
    ).astype(int)
    return df


RADIO_FEATURES = [
    "rsrp_dbm", "rsrq_db", "distance_m", "velocity_kmh", "load_pct",
    "num_users", "freq_mhz", "bw_mhz", "is_5g_nr", "is_low_band", "dist_center_m",
]


# ==============================================================================
# Βοηθητικά αξιολόγησης
# ==============================================================================

def _cv_scores(pipeline, X, y, scoring, cv=5):
    """Cross-validation scores με στατιστικά."""
    s = cross_val_score(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return {"mean": float(s.mean()), "std": float(s.std())}


# ==============================================================================
# Κατηγοριοποίηση ποιότητας κάλυψης
# ==============================================================================

class CoverageClassifier:
    """Ταξινομητής ποιότητας κάλυψης με baseline σύγκριση (χωρίς leakage)."""

    FEATURES = RADIO_FEATURES

    def __init__(self, tune: bool = False, n_iter: int = 15):
        self.tune = tune
        self.n_iter = n_iter
        self.le = LabelEncoder()
        self.model = None
        self.metrics: dict = {}
        self.baselines: dict = {}

    def _candidates(self):
        return {
            "Dummy(most_frequent)": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", DummyClassifier(strategy="most_frequent"))]),
            "LogisticRegression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", n_jobs=-1))]),
            "RandomForest": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(
                    n_estimators=200, max_depth=24, min_samples_leaf=3,
                    class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1))]),
        }

    def _tune_rf(self, Xtr, ytr):
        base = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(class_weight="balanced",
                                           random_state=RANDOM_STATE, n_jobs=-1))])
        space = {
            "clf__n_estimators": randint(150, 400),
            "clf__max_depth": [12, 20, 28, None],
            "clf__min_samples_leaf": randint(1, 6),
        }
        search = RandomizedSearchCV(base, space, n_iter=self.n_iter, cv=3,
                                    scoring="f1_macro", n_jobs=-1, random_state=RANDOM_STATE)
        search.fit(Xtr, ytr)
        return search.best_estimator_

    def train(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        """Εκπαιδεύει baseline + τελικό μοντέλο και επιστρέφει μετρικές."""
        X = df[self.FEATURES].values
        y = self.le.fit_transform(df["coverage_quality"].values)
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)

        n_cmp = min(len(Xtr), 50_000)
        cmp_idx = pd.RangeIndex(len(Xtr)).to_series().sample(n=n_cmp, random_state=RANDOM_STATE).values
        for name, pipe in self._candidates().items():
            res = _cv_scores(pipe, Xtr[cmp_idx], ytr[cmp_idx], "f1_macro", cv=3)
            self.baselines[name] = res["mean"]
            if verbose:
                print(f"        · baseline {name:<22}: F1-macro={res['mean']:.4f}")

        self.model = self._tune_rf(Xtr, ytr) if self.tune else self._candidates()["RandomForest"]
        if self.tune and verbose:
            print("        · RandomizedSearchCV ολοκληρώθηκε")
        self.model.fit(Xtr, ytr)
        yp = self.model.predict(Xte)
        try:
            auc = float(roc_auc_score(yte, self.model.predict_proba(Xte),
                                      multi_class="ovr", average="macro"))
        except Exception:
            auc = float("nan")
        cv = _cv_scores(self.model, Xtr, ytr, "f1_macro", cv=5)
        self.metrics = {
            "accuracy": float(accuracy_score(yte, yp)),
            "balanced_accuracy": float(balanced_accuracy_score(yte, yp)),
            "f1_macro": float(f1_score(yte, yp, average="macro")),
            "auc_macro": auc,
            "cv_mean": cv["mean"], "cv_std": cv["std"],
            "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
            "report": classification_report(yte, yp, target_names=self.le.classes_, output_dict=True),
            "confusion": confusion_matrix(yte, yp).tolist(),
            "classes": self.le.classes_.tolist(),
            "baselines": dict(self.baselines),
        }
        return self.metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Προβλέπει κλάση ποιότητας."""
        return self.le.inverse_transform(self.model.predict(df[self.FEATURES].values))

    def feature_importance(self) -> pd.Series:
        """Σημαντικότητα χαρακτηριστικών."""
        try:
            clf = self.model.named_steps["clf"]
            return pd.Series(clf.feature_importances_, index=self.FEATURES).sort_values(ascending=False)
        except Exception:
            return pd.Series(np.ones(len(self.FEATURES)) / len(self.FEATURES), index=self.FEATURES)


# ==============================================================================
# Παλινδρόμηση SINR (χωρίς leakage)
# ==============================================================================

class SINRRegressor:
    """Πρόβλεψη SINR (dB) από ανεξάρτητες μετρήσεις (όχι SINR εισόδου)."""

    FEATURES = RADIO_FEATURES

    def __init__(self, tune: bool = False):
        self.tune = tune
        self.model = None
        self.metrics: dict = {}
        self.baselines: dict = {}

    def _hgb(self):
        return Pipeline([("scaler", StandardScaler()),
                         ("reg", HistGradientBoostingRegressor(
                             max_iter=300, learning_rate=0.08, l2_regularization=0.1,
                             early_stopping=True, random_state=RANDOM_STATE))])

    def train(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        """Εκπαιδεύει baseline + HGB."""
        X = df[self.FEATURES].values
        y = df["sinr_db"].values
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)
        for name, est in [("Dummy(mean)", DummyRegressor(strategy="mean")),
                          ("Ridge", Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]))]:
            r2 = float(cross_val_score(est, Xtr, ytr, cv=3, scoring="r2", n_jobs=-1).mean())
            self.baselines[name] = r2
            if verbose:
                print(f"        · baseline {name:<12}: R²={r2:.4f}")
        self.model = self._hgb()
        self.model.fit(Xtr, ytr)
        yp = self.model.predict(Xte)
        cv = _cv_scores(self.model, Xtr, ytr, "r2", cv=5)
        self.metrics = {
            "mae": float(mean_absolute_error(yte, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yte, yp))),
            "r2": float(r2_score(yte, yp)),
            "mape": float(mean_absolute_percentage_error(yte, yp) * 100),
            "cv_r2": cv["mean"], "cv_r2_std": cv["std"], "n_test": int(len(Xte)),
            "baselines": dict(self.baselines),
        }
        return self.metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Προβλέπει SINR (dB)."""
        return self.model.predict(df[self.FEATURES].values)


# ==============================================================================
# Παλινδρόμηση Throughput
# ==============================================================================

class ThroughputRegressor:
    """Πρόβλεψη throughput (Mbps)."""

    FEATURES = RADIO_FEATURES + ["sinr_db"]

    def __init__(self):
        self.model = None
        self.metrics: dict = {}

    def train(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        """Εκπαιδεύει HGB."""
        X = df[self.FEATURES].values
        y = df["throughput_mbps"].values
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)
        self.model = Pipeline([("scaler", StandardScaler()),
                               ("reg", HistGradientBoostingRegressor(
                                   max_iter=250, learning_rate=0.08, l2_regularization=0.1,
                                   early_stopping=True, random_state=RANDOM_STATE))])
        self.model.fit(Xtr, ytr)
        yp = self.model.predict(Xte)
        self.metrics = {
            "mae": float(mean_absolute_error(yte, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yte, yp))),
            "r2": float(r2_score(yte, yp)),
            "mape": float(mean_absolute_percentage_error(yte, yp) * 100),
            "n_test": int(len(Xte)),
        }
        return self.metrics

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Προβλέπει throughput (Mbps)."""
        return self.model.predict(df[self.FEATURES].values)


# ==============================================================================
# Ανίχνευση ανωμαλιών
# ==============================================================================

class AnomalyDetector:
    """Isolation Forest για ασυνήθιστες μετρήσεις."""

    FEATURES = ["rsrp_dbm", "rsrq_db", "sinr_db", "throughput_mbps", "load_pct"]

    def __init__(self, contamination: float = 0.05):
        self.model = Pipeline([("scaler", StandardScaler()),
                               ("iso", IsolationForest(n_estimators=200,
                                                       contamination=contamination,
                                                       random_state=RANDOM_STATE))])

    def train(self, df: pd.DataFrame) -> pd.DataFrame:
        """Επιστρέφει df με στήλες anomaly και anomaly_score."""
        X = df[self.FEATURES].values
        self.model.fit(X)
        out = df.copy()
        out["anomaly"] = self.model.predict(X)
        out["anomaly_score"] = self.model.decision_function(X)
        return out


# ==============================================================================
# Ομαδοποίηση περιοχών
# ==============================================================================

class AreaClusterer:
    """k-means για ομαδοποίηση περιοχών βάσει ραδιο-προφίλ."""

    FEATURES = ["rsrp_dbm", "sinr_db", "load_pct", "throughput_mbps"]

    def __init__(self, n_clusters: int = 4):
        self.scaler = StandardScaler()
        self.km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Αναθέτει cluster."""
        X = self.scaler.fit_transform(df[self.FEATURES].values)
        out = df.copy()
        out["cluster"] = self.km.fit_predict(X)
        return out

    def silhouette(self, df: pd.DataFrame, sample_n: int = 15000) -> float:
        """Silhouette score σε δείγμα."""
        from sklearn.metrics import silhouette_score
        sub = df.sample(n=min(len(df), sample_n), random_state=RANDOM_STATE)
        X = self.scaler.transform(sub[self.FEATURES].values)
        labels = sub["cluster"].values if "cluster" in sub.columns else self.km.predict(X)
        return float(silhouette_score(X, labels)) if len(set(labels)) > 1 else float("nan")


# ==============================================================================
# CRN & πληθυσμός
# ==============================================================================

def crn_metrics(df: pd.DataFrame) -> dict:
    """Δείκτες CRN."""
    beta = 0.75
    sinr_lin = np.power(10.0, df["sinr_db"].values / 10.0)
    shannon_bps_hz = np.log2(1 + beta * sinr_lin)
    shannon_mbps = df["bw_mhz"].values * shannon_bps_hz
    eff = np.clip(df["throughput_mbps"].values / np.clip(shannon_mbps, 0.01, None), 0, 1.5)
    return {
        "mean_sinr": float(df["sinr_db"].mean()),
        "mean_se": float(np.mean(shannon_bps_hz)),
        "mean_eff": float(np.mean(eff)),
        "opp_ratio": float(np.mean(df["rsrp_dbm"].values < -100)),
    }


def population_analysis(df: pd.DataFrame) -> dict:
    """Προβολή ποσοστών σε πληθυσμό Θεσσαλονίκης."""
    total_active = int(SUBSCRIBERS_REGION * ACTIVE_RATIO)
    central_active = int(total_active * CENTRAL_SHARE)
    dist = df["coverage_quality"].value_counts(normalize=True)
    breakdown = {}
    for cls in COVERAGE_CLASSES:
        p = float(dist.get(cls, 0.0))
        breakdown[cls] = {
            "share_pct": 100 * p,
            "urban_users": int(POPULATION_URBAN * p),
            "active_users_region": int(total_active * p),
            "active_users_central": int(central_active * p),
        }
    mean_tput = float(df["throughput_mbps"].mean())
    return {
        "population_urban": POPULATION_URBAN,
        "subscribers_region": SUBSCRIBERS_REGION,
        "active_users_total": total_active,
        "central_active_users": central_active,
        "mean_throughput_mbps": mean_tput,
        "central_demand_gbps": central_active * mean_tput / 1000.0,
        "bad_coverage_users_region": int(total_active * float(dist.get("Κακή", 0.0))),
        "breakdown": breakdown,
    }


# ==============================================================================
# Σχεδιαγράμματα (PNG)
# ==============================================================================

def render_charts(df: pd.DataFrame, results: dict, open_files: bool = True) -> list[str]:
    """Παράγει 8 σχεδιαγράμματα PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import rcParams

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    BG, CARD, INK, MUTED = "#0a0e23", "#151a35", "#e8ecff", "#9fb0d9"
    ACC, ACC2, ACC3, AMBER, RED, GREEN = "#4DE1C1", "#7C6CFF", "#FF7AC6", "#FFCC66", "#FF6B6B", "#3EE08A"
    rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": CARD, "savefig.facecolor": BG,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": "#2b3568", "grid.color": "#202a55", "font.size": 10,
        "axes.titleweight": "bold", "axes.titlesize": 12,
    })
    paths = []

    def _save(fig, name):
        p = os.path.join(OUTPUT_DIR, name)
        fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths.append(p)

    d = df.sample(n=min(len(df), 4000), random_state=RANDOM_STATE)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, label, color) in zip(axes, [("rsrp_dbm", "RSRP (dBm)", ACC),
                                              ("sinr_db", "SINR (dB)", ACC2),
                                              ("throughput_mbps", "Throughput (Mbps)", ACC3)]):
        data = df[col].clip(upper=df[col].quantile(0.99))
        ax.hist(data, bins=40, color=color, alpha=0.85, edgecolor="none")
        ax.set_title(f"Κατανομή {label}", color=color); ax.set_xlabel(label); ax.set_ylabel("Πλήθος")
        ax.grid(axis="y", alpha=0.4)
    fig.suptitle("Κατανομές Ραδιο-μετρήσεων", color=INK, fontsize=14, fontweight="bold")
    _save(fig, "01_distributions.png")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    qc = df["coverage_quality"].value_counts()
    labels = [k for k in COVERAGE_CLASSES if k in qc.index]
    vals = [int(qc[k]) for k in labels]; cols = [RED, AMBER, ACC, ACC2][:len(labels)]
    w, _ = ax.pie(vals, colors=cols, startangle=90, counterclock=False,
                  wedgeprops=dict(width=0.42, edgecolor=CARD, linewidth=3))
    ax.text(0, 0, f"{len(df):,}\nμετρήσεις", ha="center", va="center", color=INK, fontsize=11, fontweight="bold")
    ax.legend(w, [f"{l}: {100*v/len(df):.1f}%" for l, v in zip(labels, vals)],
              loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, labelcolor=MUTED)
    ax.set_title("Ποιότητα Κάλυψης", color=ACC)
    _save(fig, "02_coverage_quality.png")

    bands = sorted(df["band"].unique().tolist())
    bs = [df.loc[df["band"] == b, "sinr_db"].mean() for b in bands]
    bt = [df.loc[df["band"] == b, "throughput_mbps"].mean() for b in bands]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(bands, bs, color=ACC, alpha=0.85); axes[0].set_title("Μέσο SINR ανά ζώνη", color=ACC)
    axes[0].set_ylabel("SINR (dB)"); axes[0].grid(axis="y", alpha=0.4)
    axes[1].bar(bands, bt, color=ACC3, alpha=0.85); axes[1].set_title("Μέσο Throughput ανά ζώνη", color=ACC3)
    axes[1].set_ylabel("Mbps"); axes[1].grid(axis="y", alpha=0.4)
    for ax in axes: ax.tick_params(axis="x", rotation=30)
    _save(fig, "03_bands.png")

    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(d["lon"], d["lat"], c=d["rsrp_dbm"], cmap="RdYlGn", s=8, alpha=0.7, vmin=-125, vmax=-65)
    ax.scatter([CENTER_LON], [CENTER_LAT], marker="*", s=420, c=ACC2, edgecolors="white", linewidths=1.4, label="Κέντρο εκπομπής")
    ax.set_title("Χάρτης Κάλυψης — RSRP", color=ACC); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend(loc="upper right")
    cb = fig.colorbar(sc, ax=ax); cb.set_label("RSRP (dBm)", color=MUTED); cb.ax.yaxis.set_tick_params(color=MUTED)
    _save(fig, "04_map_rsrp.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(d["sinr_db"], d["throughput_mbps"].clip(upper=d["throughput_mbps"].quantile(0.99)),
                    c=d["load_pct"], cmap="plasma", s=10, alpha=0.7)
    ax.set_title("Throughput vs SINR", color=ACC); ax.set_xlabel("SINR (dB)"); ax.set_ylabel("Throughput (Mbps)")
    cb = fig.colorbar(sc, ax=ax); cb.set_label("Φόρτος (%)", color=MUTED); cb.ax.yaxis.set_tick_params(color=MUTED)
    _save(fig, "05_tput_vs_sinr.png")

    imp = results.get("classifier", {}).get("importance")
    if imp is not None:
        top = imp.head(8)[::-1]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.barh([str(i) for i in top.index], top.values, color=ACC2, alpha=0.85)
        ax.set_title("Σημαντικότητα Χαρακτηριστικών — Ταξινομητής", color=ACC2)
        ax.set_xlabel("Σχετική σημαντικότητα"); ax.grid(axis="x", alpha=0.4)
        _save(fig, "06_feature_importance.png")

    if "clusters" in results:
        cd = results["clusters"]["data"]; cs = cd.sample(n=min(len(cd), 3000), random_state=RANDOM_STATE)
        palette = [ACC, ACC2, ACC3, AMBER, RED, GREEN]
        fig, ax = plt.subplots(figsize=(9, 8))
        for c in sorted(cs["cluster"].unique()):
            sub = cs[cs["cluster"] == c]
            ax.scatter(sub["lon"], sub["lat"], s=10, alpha=0.75,
                       color=palette[int(c) % len(palette)], label=f"Cluster {int(c)}")
        ax.scatter([CENTER_LON], [CENTER_LAT], marker="*", s=420, c="white",
                   edgecolors=ACC2, linewidths=1.4, label="Κέντρο εκπομπής")
        ax.set_title("Ομαδοποίηση Περιοχών (k-means)", color=ACC3)
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(loc="upper right", frameon=False, labelcolor=MUTED)
        _save(fig, "07_clusters.png")

    crn = results.get("crn", {})
    clf = results.get("classifier", {}).get("metrics", {})
    sr = results.get("sinr_regressor", {}).get("metrics", {})
    fig, ax = plt.subplots(figsize=(11, 4.5)); ax.axis("off")
    kpis = [
        ("Acc", f"{clf.get('accuracy', 0)*100:.1f}%", ACC),
        ("F1-macro", f"{clf.get('f1_macro', 0):.3f}", ACC2),
        ("AUC", f"{clf.get('auc_macro', 0):.3f}", ACC3),
        ("SINR R²", f"{sr.get('r2', 0):.3f}", AMBER),
        ("SINR MAE", f"{sr.get('mae', 0):.1f} dB", GREEN),
        ("Spectrum Opp.", f"{100*crn.get('opp_ratio', 0):.1f}%", RED),
    ]
    n = len(kpis)
    for i, (label, val, color) in enumerate(kpis):
        x = i / n
        ax.add_patch(plt.Rectangle((x + 0.005, 0.15), 1/n - 0.02, 0.7, transform=ax.transAxes,
                                   facecolor=CARD, edgecolor=color, linewidth=2))
        ax.text(x + 0.5/n, 0.62, val, transform=ax.transAxes, ha="center", va="center",
                color="white", fontsize=18, fontweight="bold")
        ax.text(x + 0.5/n, 0.30, label, transform=ax.transAxes, ha="center", va="center",
                color=color, fontsize=10, fontweight="bold")
    fig.suptitle("Σύνοψη Αποτελεσμάτων (KPI)", color=INK, fontsize=14, fontweight="bold")
    _save(fig, "08_kpi_summary.png")

    if open_files and paths:
        try:
            os.startfile(os.path.dirname(paths[0]))
        except Exception:
            pass
    return paths


# ==============================================================================
# Εμφάνιση αποτελεσμάτων
# ==============================================================================

def print_results(df: pd.DataFrame, results: dict) -> str:
    """Εμφανίζει τα αποτελέσματα στην κονσόλα."""
    L = []
    L.append("")
    L.append("=" * 74)
    L.append(" ΑΠΟΤΕΛΕΣΜΑΤΑ ΑΝΑΛΥΣΗΣ — Κέντρο Εκπομπής Θεσσαλονίκης (Καρόλου Ντυλ)")
    L.append("=" * 74)
    L.append(f" Περιοχή: {CENTER_LAT:.4f}, {CENTER_LON:.4f}")
    L.append(f" Σύνολο μετρήσεων: {len(df):,}")
    L.append(f" {AUTHOR}")
    L.append("-" * 74)
    L.append(" [1] Στατιστικά ραδιο-μετρήσεων (μέση / τυπ. απόκλιση)")
    for col, label in [("rsrp_dbm", "RSRP (dBm)"), ("rsrq_db", "RSRQ (dB)"),
                       ("sinr_db", "SINR (dB)"), ("throughput_mbps", "Throughput (Mbps)"),
                       ("load_pct", "Φόρτος (%)"), ("velocity_kmh", "Ταχύτητα (km/h)")]:
        L.append(f"     {label:<20}: {df[col].mean():8.2f}  ± {df[col].std():6.2f}")
    L.append("")
    L.append(" [2] Κατανομή ποιότητας κάλυψης")
    qc = df["coverage_quality"].value_counts()
    for k in COVERAGE_CLASSES:
        if k in qc.index:
            L.append(f"     {k:<10}: {qc[k]:>10,}  ({100*qc[k]/len(df):5.2f}%)")
    L.append("")

    if "classifier" in results:
        m = results["classifier"]["metrics"]
        L.append(" [3] Κατηγοριοποίηση ποιότητας κάλυψης (baseline-validated)")
        for name, val in m.get("baselines", {}).items():
            L.append(f"     baseline {name:<22}: F1-macro {val:.4f}")
        L.append(f"     >>> RF: Accuracy {m['accuracy']:.4f} · Balanced {m['balanced_accuracy']:.4f} "
                 f"· F1 {m['f1_macro']:.4f} · AUC {m.get('auc_macro', float('nan')):.4f}")
        L.append(f"     CV-F1(5-fold): {m['cv_mean']:.4f} ± {m['cv_std']:.4f}  "
                 f"(train={m['n_train']:,}, test={m['n_test']:,})")
        imp = results["classifier"]["importance"].head(5)
        L.append("     Χαρακτηριστικά: " + ", ".join(f"{f}={v:.3f}" for f, v in imp.items()))
        if "confusion" in m:
            cls = m["classes"]; cm = m["confusion"]
            L.append("     Confusion matrix:")
            L.append("        " + "".join(f"{c:>10}" for c in cls))
            for i, c in enumerate(cls):
                L.append(f"        {c:<8}" + "".join(f"{v:>10,}" for v in cm[i]))
        L.append("")

    if "sinr_regressor" in results:
        m = results["sinr_regressor"]["metrics"]
        L.append(" [4] Πρόβλεψη SINR από ανεξάρτητες μετρήσεις (χωρίς leakage)")
        for name, val in m.get("baselines", {}).items():
            L.append(f"     baseline {name:<12}: R² {val:.4f}")
        L.append(f"     >>> HGB: MAE {m['mae']:.2f} dB · RMSE {m['rmse']:.2f} · R² {m['r2']:.4f} · MAPE {m['mape']:.1f}%")
        L.append(f"     CV-R²(5-fold): {m['cv_r2']:.4f} ± {m['cv_r2_std']:.4f}  (n_test={m['n_test']:,})")
        L.append("")

    if "regressor" in results:
        m = results["regressor"]["metrics"]
        L.append(" [5] Πρόβλεψη Throughput")
        L.append(f"     MAE {m['mae']:.2f} Mbps · RMSE {m['rmse']:.2f} · R² {m['r2']:.4f} · MAPE {m['mape']:.1f}%")
        L.append("")

    if "anomalies" in results:
        adf = results["anomalies"]["data"]; n_a = int((adf["anomaly"] == -1).sum())
        L.append(" [6] Ανίχνευση ανωμαλιών")
        L.append(f"     Ανωμαλίες: {n_a:,}  ({100*n_a/len(adf):.2f}%)")
        L.append("")

    if "clusters" in results:
        cd = results["clusters"]["data"]
        L.append(" [7] Ομαδοποίηση περιοχών (k-means)")
        L.append(f"     Silhouette: {results['clusters']['silhouette']:.4f}")
        for c in sorted(cd["cluster"].unique()):
            s = cd[cd["cluster"] == c]
            L.append(f"     Cluster {c}: {len(s):>8,}  SINR {s['sinr_db'].mean():6.1f} dB  "
                     f"throughput {s['throughput_mbps'].mean():7.1f} Mbps")
        L.append("")

    if "crn" in results:
        c = results["crn"]
        L.append(" [8] CRN Analysis")
        L.append(f"     Μέσο SINR {c['mean_sinr']:.2f} dB · SE {c['mean_se']:.2f} b/s/Hz · "
                 f"vs Shannon {100*c['mean_eff']:.1f}% · Spectrum Opp {100*c['opp_ratio']:.1f}%")
        L.append("")

    if "population" in results:
        p = results["population"]
        L.append(" [9] Πληθυσμιακή ανάλυση — Θεσσαλονίκη")
        L.append(f"     Πληθυσμός {p['population_urban']:,} · Συνδρομητές {p['subscribers_region']:,} · "
                 f"Ενεργοί {p['active_users_total']:,} · Κέντρο {p['central_active_users']:,}")
        L.append(f"     Μέσο throughput/χρήστη {p['mean_throughput_mbps']:.1f} Mbps · "
                 f"Ζήτηση κέντρου {p['central_demand_gbps']:.1f} Gbps · "
                 f"Κακή κάλυψη {p['bad_coverage_users_region']:,} χρήστες")
        L.append("     Ποιότητα   Μερίδιο   Ενεργοί περιοχής   Ενεργοί κέντρου")
        for cls in COVERAGE_CLASSES:
            b = p["breakdown"].get(cls)
            if b:
                L.append(f"     {cls:<10} {b['share_pct']:6.1f}%   "
                         f"{b['active_users_region']:>14,}   {b['active_users_central']:>14,}")
        L.append("")

    L.append("=" * 74)
    L.append(" ΟΛΟΚΛΗΡΩΘΗΚΕ.")
    L.append("=" * 74)
    text = "\n".join(L)
    print(text)
    return text


# ==============================================================================
# Pipeline
# ==============================================================================

def run_pipeline(data_path: str, verbose: bool = True,
                 train_subsample: int | None = 400_000, tune: bool = False,
                 open_browser: bool = True) -> dict:
    """Εκτελεί το πλήρες pipeline."""
    results: dict = {}
    if verbose:
        print("=" * 74)
        print(" ML ANALYSIS SYSTEM — ΚΕΝΤΡΟ ΕΚΠΟΜΠΗΣ ΘΕΣΣΑΛΟΝΙΚΗΣ (Καρόλου Ντυλ)")
        print(f" {AUTHOR}")
        print("=" * 74)

    if verbose:
        print("[1/7] Φόρτωση dataset...")
    df = add_features(load_dataset(data_path))
    if verbose:
        print(f"      -> {len(df):,} μετρήσεις")
    train_df = df.sample(n=train_subsample, random_state=RANDOM_STATE) \
        if (train_subsample and len(df) > train_subsample) else df
    if verbose:
        print(f"      -> Δείγμα εκπαίδευσης: {len(train_df):,}")

    if verbose:
        print("[2/7] Κατηγοριοποίηση κάλυψης (baseline + RF)...")
    clf = CoverageClassifier(tune=tune)
    cm_ = clf.train(train_df, verbose=verbose)
    results["classifier"] = {"metrics": cm_, "importance": clf.feature_importance()}
    if verbose:
        print(f"      -> Accuracy {cm_['accuracy']:.4f} · F1 {cm_['f1_macro']:.4f}")

    if verbose:
        print("[3/7] Πρόβλεψη SINR...")
    sr = SINRRegressor()
    sm = sr.train(train_df, verbose=verbose)
    results["sinr_regressor"] = {"metrics": sm}
    if verbose:
        print(f"      -> R² {sm['r2']:.4f} · MAE {sm['mae']:.2f} dB")

    if verbose:
        print("[4/7] Πρόβλεψη throughput...")
    reg = ThroughputRegressor()
    rm = reg.train(train_df, verbose=verbose)
    results["regressor"] = {"metrics": rm}
    if verbose:
        print(f"      -> R² {rm['r2']:.4f} · MAE {rm['mae']:.2f} Mbps")

    if verbose:
        print("[5/7] Ανίχνευση ανωμαλιών...")
    adf = AnomalyDetector().train(train_df)
    results["anomalies"] = {"data": adf}
    if verbose:
        print(f"      -> Ανωμαλίες: {int((adf['anomaly'] == -1).sum()):,}")

    if verbose:
        print("[6/7] Ομαδοποίηση περιοχών...")
    clusterer = AreaClusterer(4)
    cdf = clusterer.fit_predict(train_df)
    sil = clusterer.silhouette(cdf)
    results["clusters"] = {"data": cdf, "silhouette": sil}
    if verbose:
        print(f"      -> Silhouette: {sil:.4f}")

    if verbose:
        print("[7/7] CRN & πληθυσμιακή ανάλυση...")
    results["crn"] = crn_metrics(df)
    results["population"] = population_analysis(df)
    if verbose:
        print(f"      -> Ενεργοί κέντρου: {results['population']['central_active_users']:,}")

    print_results(df, results)

    try:
        charts = render_charts(df, results, open_files=open_browser)
        if charts:
            print(f"\n[+] Δημιουργήθηκαν {len(charts)} σχεδιαγράμματα στο: {OUTPUT_DIR}")
    except Exception as e:
        print(f"\n[!] Αποτυχία σχεδιαγραμμάτων: {e}")

    return results


# ==============================================================================
# CLI
# ==============================================================================

def main():
    ap = argparse.ArgumentParser(
        description=f"ML Analysis System — Thessaloniki Cell Analysis | {AUTHOR}")
    ap.add_argument("--data", type=str, required=False, help="Dataset path (csv/parquet)")
    ap.add_argument("--train-subsample", type=int, default=400_000, help="Training sample (0=all)")
    ap.add_argument("--tune", action="store_true", help="Hyperparameter tuning (slower)")
    ap.add_argument("--no-charts", dest="open_browser", action="store_false", default=True,
                    help="Do not open charts folder automatically")
    ap.add_argument("--test", action="store_true", help="Run unit tests and exit")
    ap.add_argument("--version", action="version", version=f"ML Analysis System — {AUTHOR}")
    args = ap.parse_args()

    if args.test:
        import unittest
        suite = unittest.TestLoader().discover(BASE_DIR, pattern="test_*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    if not args.data:
        ap.error("--data is required (or use --test)")

    ts = args.train_subsample if args.train_subsample > 0 else None
    run_pipeline(data_path=args.data, verbose=True, train_subsample=ts,
                 tune=args.tune, open_browser=args.open_browser)


if __name__ == "__main__":
    main()