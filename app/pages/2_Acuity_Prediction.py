"""
Page 2: Acuity & Disposition Prediction.

Shows the slide-13 patient-flow visualization (CTAS Sankey, baseline vs
AI-augmented routing) and a single-patient prediction form.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model2_acuity_prediction import predict_disposition  # noqa: E402

st.set_page_config(page_title="Acuity Prediction", layout="wide")
st.title("Acuity & Disposition Prediction")
st.caption("Predicts admission probability at triage so beds, specialists and transport can be prepped in parallel")

ENCOUNTERS = pd.read_csv(PROJECT_ROOT / "data" / "ed_encounters.csv")

# ---------------------------------------------------------------------------
# Sankey: CTAS  ->  outcome, baseline vs AI-augmented
# ---------------------------------------------------------------------------
st.subheader("Patient flow by CTAS")
st.caption("Same encounters, two routing strategies — baseline today vs AI-augmented triage")

def _ctas_outcome_counts(df: pd.DataFrame, augmented: bool) -> dict:
    """Aggregate CTAS  ->  routing target counts.

    Baseline: most arrivals dumped into the main ED queue; LWBS is high.
    AI-augmented: CTAS 4-5 routed to fast-track / UCC, LWBS shrinks.
    """
    counts = {}
    for ctas, sub in df.groupby("nurse_ctas"):
        n = len(sub)
        if not augmented:
            # Heuristic baseline split
            counts[(ctas, "Main ED queue")] = int(n * 0.85)
            counts[(ctas, "Fast-track")] = int(n * 0.05)
            counts[(ctas, "UCC redirect")] = int(n * 0.02)
            counts[(ctas, "LWBS")] = n - counts[(ctas, "Main ED queue")] - counts[(ctas, "Fast-track")] - counts[(ctas, "UCC redirect")]
        else:
            if ctas <= 2:
                counts[(ctas, "Main ED queue")] = n
            elif ctas == 3:
                counts[(ctas, "Main ED queue")] = int(n * 0.80)
                counts[(ctas, "Fast-track")] = int(n * 0.15)
                counts[(ctas, "UCC redirect")] = n - counts[(ctas, "Main ED queue")] - counts[(ctas, "Fast-track")]
            elif ctas == 4:
                counts[(ctas, "Main ED queue")] = int(n * 0.30)
                counts[(ctas, "Fast-track")] = int(n * 0.45)
                counts[(ctas, "UCC redirect")] = n - counts[(ctas, "Main ED queue")] - counts[(ctas, "Fast-track")]
            else:  # CTAS 5
                counts[(ctas, "Main ED queue")] = int(n * 0.10)
                counts[(ctas, "Fast-track")] = int(n * 0.30)
                counts[(ctas, "UCC redirect")] = n - counts[(ctas, "Main ED queue")] - counts[(ctas, "Fast-track")]
    return counts


def _build_sankey(counts: dict, title: str):
    sources_labels = sorted({f"CTAS {c}" for (c, _) in counts.keys()})
    target_labels = ["Main ED queue", "Fast-track", "UCC redirect", "LWBS"]
    labels = sources_labels + target_labels
    label_to_idx = {l: i for i, l in enumerate(labels)}
    source, target, value = [], [], []
    for (ctas, dest), v in counts.items():
        if v <= 0:
            continue
        source.append(label_to_idx[f"CTAS {ctas}"])
        target.append(label_to_idx[dest])
        value.append(v)
    node_colors = ["#e74c3c", "#f39c12", "#f1c40f", "#27ae60", "#16a085"][:len(sources_labels)] + \
                  ["#1f77b4", "#9467bd", "#17becf", "#7f7f7f"]
    fig = go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(label=labels, pad=18, thickness=18, color=node_colors,
                  line=dict(color="black", width=0.4)),
        link=dict(source=source, target=target, value=value),
    ))
    fig.update_layout(title_text=title, height=420, margin=dict(l=10, r=10, t=40, b=10))
    return fig


col_a, col_b = st.columns(2)
with col_a:
    st.plotly_chart(_build_sankey(_ctas_outcome_counts(ENCOUNTERS, augmented=False),
                                  "Current state (baseline)"), use_container_width=True)
with col_b:
    st.plotly_chart(_build_sankey(_ctas_outcome_counts(ENCOUNTERS, augmented=True),
                                  "With AI Triage"), use_container_width=True)

# Summary KPIs comparing baseline vs AI-augmented
base = _ctas_outcome_counts(ENCOUNTERS, augmented=False)
ai = _ctas_outcome_counts(ENCOUNTERS, augmented=True)
base_main = sum(v for (_, d), v in base.items() if d == "Main ED queue")
ai_main = sum(v for (_, d), v in ai.items() if d == "Main ED queue")
base_lwbs = sum(v for (_, d), v in base.items() if d == "LWBS")
ai_lwbs = sum(v for (_, d), v in ai.items() if d == "LWBS")

k1, k2, k3 = st.columns(3)
k1.metric("Main ED queue", f"{ai_main:,}", f"{ai_main - base_main:,} vs baseline")
k2.metric("LWBS", f"{ai_lwbs:,}", f"{ai_lwbs - base_lwbs:,} vs baseline", delta_color="inverse")
k3.metric("Fast-track + UCC redirect", f"{len(ENCOUNTERS) - ai_main - ai_lwbs:,}",
          f"+{(len(ENCOUNTERS) - ai_main - ai_lwbs) - (len(ENCOUNTERS) - base_main - base_lwbs):,}")

st.divider()

# ---------------------------------------------------------------------------
# Single-encounter predictor
# ---------------------------------------------------------------------------
st.subheader("Predict disposition for a single encounter")
st.caption("Enter the patient's vitals and CTAS at triage")

with st.form("encounter_form"):
    cols = st.columns(4)
    age = cols[0].number_input("Age", 1, 110, 65)
    sex = cols[1].selectbox("Sex", ["M", "F"])
    arrival_mode = cols[2].selectbox("Arrival mode", ["Walk-in", "EMS", "Transfer"])
    nurse_ctas = cols[3].selectbox("Nurse CTAS", [1, 2, 3, 4, 5], index=2)

    cols = st.columns(6)
    sbp = cols[0].number_input("SBP", 60, 240, 142)
    dbp = cols[1].number_input("DBP", 30, 140, 88)
    hr = cols[2].number_input("HR", 30, 220, 95)
    rr = cols[3].number_input("RR", 6, 50, 18)
    spo2 = cols[4].number_input("SpO2 %", 60, 100, 96)
    temp = cols[5].number_input("Temp °C", 34.0, 42.0, 37.0, step=0.1)

    icd10 = st.selectbox("Provisional ICD-10 (first 3 chars)",
                         ["I63", "I21", "A41", "R10", "S93", "J18", "K35"])
    submitted = st.form_submit_button("Predict disposition", use_container_width=True)

if submitted:
    result = predict_disposition({
        "age": age, "sex": sex, "sbp": sbp, "dbp": dbp, "hr": hr, "rr": rr,
        "spo2": spo2, "temp": temp, "nurse_ctas": nurse_ctas,
        "arrival_mode": arrival_mode, "icd10": icd10,
    })

    st.success(
        f"Predicted disposition: **{result['predicted_disposition']}** "
        f"({result['probability']:.0%} confidence)"
    )

    probs = result["probabilities"]
    fig = go.Figure(go.Bar(
        x=list(probs.values()),
        y=list(probs.keys()),
        orientation="h",
        marker_color=["#1f77b4" if k == "Ward" else "#d62728" if k == "ICU" else "#2ca02c"
                      for k in probs.keys()],
        text=[f"{v:.0%}" for v in probs.values()],
        textposition="outside",
    ))
    fig.update_layout(height=220, xaxis=dict(range=[0, 1], tickformat=".0%"),
                      margin=dict(l=10, r=40, t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    if result["predicted_disposition"] == "ICU":
        st.error("Trigger: ICU bed request · critical care consult · early lactate/labs")
    elif result["predicted_disposition"] == "Ward":
        st.warning("Trigger: ward bed request · admission orders · discharge planning")
    else:
        st.info("Likely discharge from ED — fast-track candidate")
