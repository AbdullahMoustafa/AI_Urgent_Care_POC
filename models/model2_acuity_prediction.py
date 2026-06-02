"""
Model 2: Acuity & Disposition Prediction.

Predicts disposition (Home / Ward / ICU) at triage from vitals, demographics,
arrival mode, and nurse-assigned CTAS. Output probabilities drive parallel
resource preparation (bed requests, specialist consults, fast-track).

Pipeline:
    ColumnTransformer (one-hot + numeric passthrough)  ->  Gradient Boosting

Run:
    python models/model2_acuity_prediction.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "ed_encounters.csv"
MODEL_PATH = Path(__file__).resolve().parent / "trained" / "model2_acuity_prediction.joblib"

TARGET = "disposition"
CLASSES = ["Home", "Ward", "ICU"]

NUMERIC_FEATURES = ["age", "sbp", "dbp", "hr", "rr", "spo2", "temp", "nurse_ctas"]
CATEGORICAL_FEATURES = ["sex", "arrival_mode", "icd10"]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Run data/generate_synthetic_data.py first — missing {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    # LWBS is a workflow outcome (patient leaves), not a clinical disposition — exclude
    df = df[df[TARGET].isin(CLASSES)].copy()
    return df


def build_pipeline() -> Pipeline:
    # OneHotEncoder API changed across sklearn versions — use sparse_output where available
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # older sklearn
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", ohe, CATEGORICAL_FEATURES),
    ])

    return Pipeline([
        ("pre", pre),
        ("clf", GradientBoostingClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
        )),
    ])


def train() -> None:
    df = load_data()
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = df[TARGET].astype(str).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    print("Classification report (Home / Ward / ICU):")
    print(classification_report(y_test, y_pred, digits=3))

    proba = pipe.predict_proba(X_test)
    # One-vs-rest macro AUC
    auc = roc_auc_score(y_test, proba, multi_class="ovr", average="macro", labels=pipe.classes_)
    print(f"Macro one-vs-rest AUC: {auc:.3f}")
    print(f"{'PASS' if auc >= 0.70 else 'FAIL'} — POC target AUC >= 0.70")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipe,
        "classes": list(pipe.classes_),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
    }, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Run models/model2_acuity_prediction.py first — missing {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict_disposition(features: dict) -> dict:
    """Predict disposition probabilities for a single encounter.

    `features` must contain all keys in NUMERIC_FEATURES + CATEGORICAL_FEATURES.
    """
    bundle = load_model()
    pipe: Pipeline = bundle["pipeline"]
    classes = bundle["classes"]
    row = pd.DataFrame([features], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    proba = pipe.predict_proba(row)[0]
    idx = int(np.argmax(proba))
    return {
        "predicted_disposition": classes[idx],
        "probability": float(proba[idx]),
        "probabilities": {classes[i]: float(p) for i, p in enumerate(proba)},
    }


if __name__ == "__main__":
    train()
