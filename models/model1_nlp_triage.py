"""
Model 1: NLP Triage — read free-text triage notes to detect hidden high-acuity cases.

Pipeline:
    TF-IDF (word 1-2 grams)  ->  Logistic Regression (multinomial)

Targets one of: stroke | sepsis | mi | mild | minor
The first three trigger "pathway activation" recommendations. The Streamlit
app uses the predicted class + probability to mimic slide 11 of the POC deck.

Run:
    python models/model1_nlp_triage.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "triage_notes.csv"
MODEL_PATH = Path(__file__).resolve().parent / "trained" / "model1_nlp_triage.joblib"

CRITICAL_PATTERNS = {"stroke", "sepsis", "mi"}

# Minimum probability before a critical-pattern prediction is treated as actionable.
# The model has no "benign/well" class, so out-of-distribution notes (e.g. "patient is well")
# still get bucketed into one of the five classes — often a critical one with weak evidence.
# Below this threshold, fall back to agreeing with the nurse instead of escalating.
CRITICAL_CONFIDENCE_THRESHOLD = 0.50


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Run data/generate_synthetic_data.py first — missing {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=2.0,
            class_weight="balanced",
            n_jobs=-1,
        )),
    ])


def train() -> None:
    df = load_data()
    X = df["triage_note"].astype(str).values
    y = df["true_pattern"].astype(str).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    # Multi-class accuracy + per-class report
    y_pred = pipe.predict(X_test)
    print("Classification report (multi-class):")
    print(classification_report(y_test, y_pred, digits=3))

    # Binary AUC for "critical pattern" detection (stroke|sepsis|mi vs rest)
    y_test_bin = np.isin(y_test, list(CRITICAL_PATTERNS)).astype(int)
    proba = pipe.predict_proba(X_test)
    classes = list(pipe.named_steps["clf"].classes_)
    crit_idx = [classes.index(p) for p in CRITICAL_PATTERNS if p in classes]
    score_critical = proba[:, crit_idx].sum(axis=1)
    auc = roc_auc_score(y_test_bin, score_critical)
    print(f"Binary AUC (critical vs non-critical): {auc:.3f}")
    print(f"{'PASS' if auc >= 0.70 else 'FAIL'} — POC target AUC >= 0.70")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipe, "classes": classes, "critical_classes": list(CRITICAL_PATTERNS)},
                MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")


# ---------------------------------------------------------------------------
# Inference helpers used by the Streamlit app
# ---------------------------------------------------------------------------

# Map each clinical pattern to the CTAS level it should trigger and a routing string.
PATTERN_TO_RECOMMENDATION = {
    "stroke": {"ctas": 2, "alert": "STROKE — pathway activation recommended",
               "routing": "Stroke alert · direct to CT · neurology consult"},
    "sepsis": {"ctas": 2, "alert": "SEPSIS — early goal-directed therapy recommended",
               "routing": "Sepsis bundle · lactate · broad-spectrum antibiotics within 1h"},
    "mi": {"ctas": 2, "alert": "POSSIBLE MI — cardiac pathway activation",
           "routing": "STEMI protocol · ECG · troponin · cath lab on standby"},
    "mild": {"ctas": 3, "alert": None, "routing": "Standard ED workup"},
    "minor": {"ctas": 4, "alert": None, "routing": "Fast-track or UCC redirect candidate"},
}


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Run models/model1_nlp_triage.py first — missing {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def predict_note(text: str, nurse_ctas: int | None = None) -> dict:
    """Predict the clinical pattern for a free-text triage note.

    Returns a dict suitable for direct rendering in the Streamlit app:
        - predicted_pattern, probability
        - recommended_ctas (escalation if pattern is critical)
        - escalate (bool) — recommended_ctas < nurse_ctas
        - alert text and routing recommendation
        - all_probabilities for the bar display
    """
    bundle = load_model()
    pipe: Pipeline = bundle["pipeline"]
    classes = bundle["classes"]

    proba = pipe.predict_proba([text])[0]
    idx = int(np.argmax(proba))
    predicted = classes[idx]
    top_prob = float(proba[idx])

    # If the model picks a critical pattern without strong evidence, the note is
    # likely benign or out-of-distribution. Downgrade to the best non-critical class.
    low_confidence_critical = (
        predicted in CRITICAL_PATTERNS and top_prob < CRITICAL_CONFIDENCE_THRESHOLD
    )
    if low_confidence_critical:
        non_critical_idx = [i for i, c in enumerate(classes) if c not in CRITICAL_PATTERNS]
        if non_critical_idx:
            idx = max(non_critical_idx, key=lambda i: proba[i])
            predicted = classes[idx]

    rec = PATTERN_TO_RECOMMENDATION[predicted]

    escalate = nurse_ctas is not None and rec["ctas"] < nurse_ctas

    return {
        "predicted_pattern": predicted,
        "probability": float(proba[idx]),
        "recommended_ctas": rec["ctas"],
        "alert": rec["alert"],
        "routing": rec["routing"],
        "escalate": bool(escalate),
        "nurse_ctas": nurse_ctas,
        "low_confidence": low_confidence_critical,
        "all_probabilities": {classes[i]: float(p) for i, p in enumerate(proba)},
    }


if __name__ == "__main__":
    train()
