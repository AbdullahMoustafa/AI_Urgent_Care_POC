"""
Page 1: NLP Triage — recreates the slide-11 visual.

Nurse enters a free-text triage note; the NLP model classifies the clinical
pattern and recommends a CTAS level + downstream pathway. Model 2 layers in
disposition probabilities so the same screen mirrors slide 11 end-to-end.

Analysis is triggered by an explicit "Run AI Analysis" button.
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

from models.model1_nlp_triage import predict_note  # noqa: E402
from models.model2_acuity_prediction import predict_disposition  # noqa: E402

st.set_page_config(page_title="NLP Triage", layout="wide")
st.title("NLP Triage — Hidden severity detection")
st.caption("Reads free-text nurse notes to catch under-coded acuity and trigger clinical pathways")

# ---------------------------------------------------------------------------
# Sample cases (sidebar)
# ---------------------------------------------------------------------------
SAMPLES = {
    "Slide 11 case (stroke)": {
        "text": "68F. Husband says she's been 'talking funny' since dinner. Right arm feels weak. Doesn't think there's any pain. Last felt well around 19:00.",
        "age": 68, "sex": "F", "sbp": 165, "dbp": 92, "hr": 88, "rr": 18,
        "spo2": 97, "temp": 36.8, "nurse_ctas": 3, "arrival_mode": "Walk-in", "icd10": "I63",
    },
    "Septic patient": {
        "text": "72M from nursing home, altered mentation, hypotensive on arrival. Three days of fever. Lactate sent.",
        "age": 72, "sex": "M", "sbp": 88, "dbp": 52, "hr": 122, "rr": 24,
        "spo2": 91, "temp": 39.2, "nurse_ctas": 3, "arrival_mode": "EMS", "icd10": "A41",
    },
    "Crushing chest pain": {
        "text": "59M. Crushing central chest pain radiating to left arm, diaphoretic, nauseated. 45min duration.",
        "age": 59, "sex": "M", "sbp": 150, "dbp": 90, "hr": 102, "rr": 20,
        "spo2": 96, "temp": 36.8, "nurse_ctas": 3, "arrival_mode": "EMS", "icd10": "I21",
    },
    "Minor (twisted ankle)": {
        "text": "23M twisted ankle playing football this evening. Swollen, can bear partial weight.",
        "age": 23, "sex": "M", "sbp": 124, "dbp": 78, "hr": 78, "rr": 16,
        "spo2": 99, "temp": 36.6, "nurse_ctas": 4, "arrival_mode": "Walk-in", "icd10": "S93",
    },
}

INPUT_KEYS = ["text", "age", "sex", "sbp", "dbp", "hr", "rr", "spo2", "temp",
              "nurse_ctas", "arrival_mode", "icd10"]


def _apply_sample(sample: dict) -> None:
    """Overwrite all input_* keys from a sample case (used by the sidebar button)."""
    for k, v in sample.items():
        st.session_state[f"input_{k}"] = v
    # Reset previous analysis so the right column returns to the empty state
    st.session_state.pop("nlp_result", None)
    st.session_state.pop("disp_result", None)
    st.session_state.pop("analyzed_case", None)


# Idempotent initialization: every input_* key is guaranteed to exist.
# `setdefault` only writes when the key is missing, so it's safe to run every
# rerun and never overwrites the user's edits.
_DEFAULTS = SAMPLES["Slide 11 case (stroke)"]
for _k, _v in _DEFAULTS.items():
    st.session_state.setdefault(f"input_{_k}", _v)

with st.sidebar:
    st.subheader("Try a sample case")
    sample_name = st.selectbox("Pick a scenario", list(SAMPLES.keys()))
    if st.button("Load sample", use_container_width=True):
        _apply_sample(SAMPLES[sample_name])
        st.rerun()

# ---------------------------------------------------------------------------
# Top vitals strip — reflects the CURRENT form values
# ---------------------------------------------------------------------------
strip = st.container(border=True)
with strip:
    cols = st.columns(7)
    cols[0].markdown(f"**Age/Sex**\n\n{st.session_state.input_age} / {st.session_state.input_sex}")
    cols[1].markdown(f"**Arrival**\n\n{st.session_state.input_arrival_mode}")
    cols[2].markdown(f"**BP**\n\n{st.session_state.input_sbp}/{st.session_state.input_dbp}")
    cols[3].markdown(f"**HR**\n\n{st.session_state.input_hr}")
    cols[4].markdown(f"**SpO2**\n\n{st.session_state.input_spo2}%")
    cols[5].markdown(f"**Temp**\n\n{st.session_state.input_temp}°C")
    cols[6].markdown(f"**Nurse CTAS**\n\n{st.session_state.input_nurse_ctas}")

st.divider()

# ---------------------------------------------------------------------------
# Two-column layout: nurse note + form on the left, AI analysis on the right
# ---------------------------------------------------------------------------
left, right = st.columns([1, 1])

with left:
    st.markdown("##### TRIAGE NOTE")
    with st.form("triage_form", border=False):
        st.text_area(
            "Nurse input",
            key="input_text",
            height=180,
            label_visibility="collapsed",
        )
        with st.expander("Edit vitals & demographics"):
            c1, c2 = st.columns(2)
            c1.number_input("Age", 1, 110, key="input_age")
            c2.selectbox("Sex", ["M", "F"], key="input_sex")
            c1.number_input("Systolic BP", 60, 240, key="input_sbp")
            c2.number_input("Diastolic BP", 30, 140, key="input_dbp")
            c1.number_input("Heart rate", 30, 220, key="input_hr")
            c2.number_input("Resp rate", 6, 50, key="input_rr")
            c1.number_input("SpO2 %", 60, 100, key="input_spo2")
            c2.number_input("Temp °C", 34.0, 42.0, step=0.1, key="input_temp")
            c1.selectbox("Nurse CTAS", [1, 2, 3, 4, 5], key="input_nurse_ctas")
            c2.selectbox("Arrival mode", ["Walk-in", "EMS", "Transfer"], key="input_arrival_mode")
            st.selectbox(
                "Provisional ICD-10 (first 3 chars)",
                ["I63", "I21", "A41", "R10", "S93", "J18", "K35"],
                key="input_icd10",
            )

        submitted = st.form_submit_button(
            "Run AI Analysis",
            use_container_width=True,
            type="primary",
        )

if submitted:
    case = {k: st.session_state[f"input_{k}"] for k in INPUT_KEYS}
    st.session_state.nlp_result = predict_note(case["text"], nurse_ctas=case["nurse_ctas"])
    st.session_state.disp_result = predict_disposition({
        "age": case["age"], "sex": case["sex"], "sbp": case["sbp"], "dbp": case["dbp"],
        "hr": case["hr"], "rr": case["rr"], "spo2": case["spo2"], "temp": case["temp"],
        "nurse_ctas": case["nurse_ctas"], "arrival_mode": case["arrival_mode"], "icd10": case["icd10"],
    })
    st.session_state.analyzed_case = case

with right:
    st.markdown("##### AI ANALYSIS")

    if "nlp_result" not in st.session_state:
        st.info(
            "Edit the triage note (and optionally vitals) on the left, "
            "then click **Run AI Analysis** to see the model's recommendation."
        )
    else:
        nlp = st.session_state.nlp_result
        disp = st.session_state.disp_result

        if nlp["escalate"]:
            st.error(
                f"**AI suggests CTAS {nlp['recommended_ctas']}** — escalate from nurse's CTAS {nlp['nurse_ctas']}  \n"
                f"*See physician immediately*"
            )
        elif nlp.get("low_confidence"):
            st.info(
                f"**No critical pattern detected with confidence** — deferring to nurse's CTAS {nlp['nurse_ctas']}  \n"
                f"*Note appears benign or out-of-distribution for the trained patterns*"
            )
        else:
            st.info(f"**AI agrees with CTAS {nlp['nurse_ctas']}** — no escalation needed")

        if nlp["alert"]:
            st.markdown(
                f"<div style='padding:12px;border:1px solid #d9534f;border-radius:8px;background-color:#fdecea;'>"
                f"<b style='color:#c0392b'>{nlp['alert']}</b><br>"
                f"<span style='font-size:0.9em;color:#555'>Confidence: {nlp['probability']:.0%}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        st.write("")

        st.markdown("**Disposition probability**")
        order = ["Ward", "ICU", "Home"]
        color_map = {"Ward": "#1f77b4", "ICU": "#d62728", "Home": "#2ca02c"}
        probs = disp["probabilities"]
        values = [probs.get(label, 0.0) for label in order]
        fig = go.Figure(go.Bar(
            y=order,
            x=values,
            orientation="h",
            marker_color=[color_map[l] for l in order],
            text=[f"{v:.0%}" for v in values],
            textposition="outside",
            cliponaxis=False,
        ))
        fig.update_layout(
            height=220,
            margin=dict(l=10, r=50, t=10, b=10),
            xaxis=dict(range=[0, 1.05], tickformat=".0%", showgrid=False, title=""),
            yaxis=dict(autorange="reversed"),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            f"<div style='padding:10px;border-radius:6px;background:#1f6feb;color:white;'>"
            f"<b>Recommended routing:</b> {nlp['routing']}"
            f"</div>",
            unsafe_allow_html=True,
        )

if "nlp_result" in st.session_state:
    with st.expander("Model details — per-pattern probabilities"):
        nlp = st.session_state.nlp_result
        probs_df = pd.DataFrame({
            "Clinical pattern": list(nlp["all_probabilities"].keys()),
            "Probability": [f"{p:.1%}" for p in nlp["all_probabilities"].values()],
        }).sort_values("Probability", ascending=False)
        st.dataframe(probs_df, hide_index=True, use_container_width=True)
