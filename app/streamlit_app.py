"""
Urgent Care AI POC — landing page.

Run:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make project root importable so `models.*` works regardless of CWD
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Urgent Care AI POC",
    page_icon=":hospital:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Urgent Care AI POC")
st.caption("ED Triage & Operational Forecasting — three machine-learning models supporting clinical staff and ED operations")

ENCOUNTERS_PATH = PROJECT_ROOT / "data" / "ed_encounters.csv"
ARRIVALS_PATH = PROJECT_ROOT / "data" / "arrivals_hourly.csv"
MODELS_DIR = PROJECT_ROOT / "models" / "trained"

# ---------------------------------------------------------------------------
# Data status panel
# ---------------------------------------------------------------------------
missing = []
if not ENCOUNTERS_PATH.exists() or not ARRIVALS_PATH.exists():
    missing.append("Synthetic data not found — run `python data/generate_synthetic_data.py`")
for name in ("model1_nlp_triage.joblib", "model2_acuity_prediction.joblib", "model3_forecasting.joblib"):
    if not (MODELS_DIR / name).exists():
        missing.append(f"Missing trained model: `{name}` — run `python models/{name.replace('.joblib', '.py')}`")

if missing:
    st.warning("Setup needed:\n\n" + "\n\n".join(f"- {m}" for m in missing))
    st.stop()

# ---------------------------------------------------------------------------
# Top-line KPIs from the synthetic dataset
# ---------------------------------------------------------------------------
enc_df = pd.read_csv(ENCOUNTERS_PATH)
arr_df = pd.read_csv(ARRIVALS_PATH, parse_dates=["timestamp"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Encounters in dataset", f"{len(enc_df):,}")
col2.metric("Admit rate", f"{(enc_df['disposition'].isin(['Ward', 'ICU']).mean()):.1%}")
col3.metric("LWBS rate", f"{(enc_df['disposition'] == 'LWBS').mean():.1%}")
col4.metric("Mean arrivals / hour", f"{arr_df['arrivals'].mean():.1f}")

st.divider()

# ---------------------------------------------------------------------------
# Use-case cards
# ---------------------------------------------------------------------------
st.subheader("The three AI models")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("#### 1. NLP Triage")
    st.markdown(
        "Reads free-text nurse notes to detect hidden high-acuity cases — "
        "stroke, sepsis, MI — that may be undercoded at triage. "
        "Triggers pathway activation when a critical pattern is detected."
    )
    st.markdown("**Tech:** TF-IDF + Logistic Regression")
    st.page_link("pages/1_NLP_Triage.py", label="Open Triage AI", icon=":material/medication:")

with c2:
    st.markdown("#### 2. Acuity & Disposition Prediction")
    st.markdown(
        "At triage, predicts the probability of admission "
        "(Home / Ward / ICU) so beds, specialists and transport can be "
        "lined up in parallel with the physician encounter."
    )
    st.markdown("**Tech:** Gradient Boosting (vitals + CTAS + demographics)")
    st.page_link("pages/2_Acuity_Prediction.py", label="Open Acuity Prediction", icon=":material/monitor_heart:")

with c3:
    st.markdown("#### 3. Operational Forecasting")
    st.markdown(
        "Forecasts hourly ED arrivals 24-72h ahead with day-of-week and "
        "holiday awareness. Surfaces a stress-index heatmap so staffing "
        "decisions can be made before the surge arrives."
    )
    st.markdown("**Tech:** Gradient Boosting with cyclical + lag features")
    st.page_link("pages/3_Operational_Forecast.py", label="Open Forecast", icon=":material/show_chart:")

st.divider()

with st.expander("About this POC"):
    st.markdown(
        """
        This is a portfolio recreation of the SAS Health Holding Urgent Care POC.
        All data shown is **synthetic** — generated locally to mirror the schemas
        described in the original proposal. The models target the same success
        criteria specified in the original deck:

        - NLP Triage and Acuity Prediction: AUC ≥ 0.70
        - Operational Forecasting: MAPE < 20%

        Each page demonstrates one model end-to-end: data view, an interactive
        scenario, and the resulting AI output rendered for clinical or operational
        decision support.
        """
    )
