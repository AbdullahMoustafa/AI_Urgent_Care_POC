"""
Page 3: Operational Forecasting — slide-16 hourly heatmap recreation.

Forecasts the next 7 days of hourly arrivals, classifies each hour into
SAFE/AMBER/RED zones, and shows the stress-index heatmap that drives
proactive staffing decisions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model3_forecasting import forecast_next_week  # noqa: E402

st.set_page_config(page_title="Operational Forecast", layout="wide")
st.title("Operational Forecasting")
st.caption("Predicting hourly ED arrivals 24–168h ahead to drive proactive staffing")

ARRIVALS_PATH = PROJECT_ROOT / "data" / "arrivals_hourly.csv"
arr_df = pd.read_csv(ARRIVALS_PATH, parse_dates=["timestamp"])
arr_df = arr_df.sort_values("timestamp").reset_index(drop=True)

# Use the last 14 days of history to seed the forecast
history = arr_df.tail(24 * 14).copy()

@st.cache_data(show_spinner=False)
def _forecast(history_df: pd.DataFrame, hours_ahead: int) -> pd.DataFrame:
    return forecast_next_week(history_df, hours_ahead=hours_ahead)


horizon = st.slider("Forecast horizon (hours)", 24, 168, 168, step=24)

with st.spinner(f"Forecasting next {horizon}h..."):
    fc = _forecast(history, hours_ahead=horizon)

# ---------------------------------------------------------------------------
# Stress-index heatmap (slide 16)
# ---------------------------------------------------------------------------
st.subheader("Stress-index heatmap")
st.caption("Each cell is one forecast hour. Red zones are intervention windows — staffing decisions must be made now.")

fc["date"] = fc["timestamp"].dt.date
fc["hour"] = fc["timestamp"].dt.hour
fc["dow"] = fc["timestamp"].dt.day_name()

# Define thresholds relative to the dataset (so zones are meaningful for any dataset)
amber = arr_df["arrivals"].quantile(0.75)
red = arr_df["arrivals"].quantile(0.90)


def _zone(v: float) -> str:
    if v >= red:
        return "red"
    if v >= amber:
        return "amber"
    return "safe"


fc["zone"] = fc["forecast"].apply(_zone)

heat = fc.pivot_table(index="date", columns="hour", values="forecast", aggfunc="mean")
heat = heat.reindex(columns=range(24))

fig_heat = go.Figure(go.Heatmap(
    z=heat.values,
    x=[f"{h:02d}:00" for h in heat.columns],
    y=[d.strftime("%a %b %d") for d in heat.index],
    colorscale=[
        [0.0, "#d1e7dd"],   # very calm
        [0.4, "#a3d9a5"],   # safe
        [0.65, "#fde7a3"],  # amber
        [0.85, "#f5a06a"],
        [1.0, "#c0392b"],   # red
    ],
    colorbar=dict(title="Arrivals"),
    hovertemplate="%{y} %{x}<br>Forecast: %{z:.1f} arrivals<extra></extra>",
))
fig_heat.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Hour of day", yaxis_title="")
st.plotly_chart(fig_heat, use_container_width=True)

# Zone summary KPIs
zone_counts = fc["zone"].value_counts()
c1, c2, c3 = st.columns(3)
c1.metric("RED zone hours", int(zone_counts.get("red", 0)),
          help=f"Forecast >= {red:.1f} arrivals/hour (90th percentile of history)")
c2.metric("AMBER zone hours", int(zone_counts.get("amber", 0)),
          help=f"Between {amber:.1f} and {red:.1f} arrivals/hour")
c3.metric("SAFE zone hours", int(zone_counts.get("safe", 0)),
          help=f"Forecast < {amber:.1f} arrivals/hour")

st.divider()

# ---------------------------------------------------------------------------
# Forecast vs recent history line chart
# ---------------------------------------------------------------------------
st.subheader("Recent history vs forecast")
recent = history.tail(24 * 7).copy()

fig_line = go.Figure()
fig_line.add_trace(go.Scatter(
    x=recent["timestamp"], y=recent["arrivals"], mode="lines",
    name="History (actual)", line=dict(color="#34495e", width=1.5),
))
fig_line.add_trace(go.Scatter(
    x=fc["timestamp"], y=fc["forecast"], mode="lines",
    name="Forecast", line=dict(color="#e74c3c", width=2, dash="dot"),
))
fig_line.add_hline(y=red, line_dash="dash", line_color="#c0392b",
                   annotation_text="RED threshold", annotation_position="top right")
fig_line.add_hline(y=amber, line_dash="dash", line_color="#f39c12",
                   annotation_text="AMBER threshold", annotation_position="bottom right")
fig_line.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="", yaxis_title="Arrivals/hour",
                       legend=dict(orientation="h", y=1.1))
st.plotly_chart(fig_line, use_container_width=True)

with st.expander("Forecast table"):
    table = fc[["timestamp", "forecast", "zone"]].copy()
    table["forecast"] = table["forecast"].round(1)
    st.dataframe(table, use_container_width=True, hide_index=True)
