"""
Model 3: Operational Forecasting — predict hourly ED arrivals 24-72h ahead.

Pipeline:
    Cyclical time features (sin/cos hour, dow, doy) + holiday flag + lag features
    ->  Gradient Boosting Regressor

Train on calendar-year history, hold out the most recent month for evaluation.
Success criterion: MAPE < 20% on the hold-out.

Run:
    python models/model3_forecasting.py
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "arrivals_hourly.csv"
MODEL_PATH = Path(__file__).resolve().parent / "trained" / "model3_forecasting.joblib"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Run data/generate_synthetic_data.py first — missing {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cyclical encodings + lag features.

    Lag-168 (one week) and lag-24 (one day) capture the strongest seasonalities
    in ED arrival patterns. Rows where lags are unavailable are dropped.
    """
    out = df.copy()
    ts = out["timestamp"]
    out["hour"] = ts.dt.hour
    out["dow"] = ts.dt.dayofweek
    out["doy"] = ts.dt.dayofyear
    out["month"] = ts.dt.month

    # Cyclical encodings
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7)
    out["doy_sin"] = np.sin(2 * np.pi * out["doy"] / 365)
    out["doy_cos"] = np.cos(2 * np.pi * out["doy"] / 365)

    # Lag features
    out["lag_24"] = out["arrivals"].shift(24)
    out["lag_168"] = out["arrivals"].shift(168)
    out["roll_24_mean"] = out["arrivals"].shift(1).rolling(24).mean()

    # Drop rows where lag features are unavailable (first 168 hours).
    # Crucially we do NOT drop on `arrivals` itself — forecast rows have
    # `arrivals` set to NaN as a placeholder until the model fills them in.
    out = out.dropna(subset=["lag_24", "lag_168", "roll_24_mean"]).reset_index(drop=True)
    return out


FEATURE_COLS = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "is_holiday", "lag_24", "lag_168", "roll_24_mean", "month",
]


def train() -> None:
    df = load_data()
    features = build_features(df)

    # Hold out the last 30 days for evaluation
    cutoff = features["timestamp"].max() - pd.Timedelta(days=30)
    train_df = features[features["timestamp"] < cutoff]
    test_df = features[features["timestamp"] >= cutoff]

    X_train = train_df[FEATURE_COLS]
    y_train = train_df["arrivals"]
    X_test = test_df[FEATURE_COLS]
    y_test = test_df["arrivals"]

    model = GradientBoostingRegressor(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    # Avoid div-by-zero in MAPE for hours with zero arrivals
    mask = y_test > 0
    mape = mean_absolute_percentage_error(y_test[mask], y_pred[mask])
    mae = mean_absolute_error(y_test, y_pred)

    print(f"Hold-out window: {test_df['timestamp'].min()}  ->  {test_df['timestamp'].max()}")
    print(f"MAE:  {mae:.2f} arrivals/hour")
    print(f"MAPE: {mape:.1%}")
    print(f"{'PASS' if mape < 0.20 else 'FAIL'} — POC target MAPE < 20%")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_cols": FEATURE_COLS,
        "last_train_ts": train_df["timestamp"].max(),
    }, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Run models/model3_forecasting.py first — missing {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def forecast_next_week(history: pd.DataFrame, hours_ahead: int = 168) -> pd.DataFrame:
    """Iteratively forecast the next `hours_ahead` hours after the history's last timestamp.

    `history` must contain ['timestamp', 'arrivals', 'is_holiday'] sorted ascending,
    with at least 168 trailing rows so lag features can be built.
    """
    bundle = load_model()
    model = bundle["model"]
    feat_cols = bundle["feature_cols"]

    holidays: set[str] = set()  # forecast horizon assumed non-holiday for the synthetic demo

    work = history.copy().sort_values("timestamp").reset_index(drop=True)
    work["arrivals"] = work["arrivals"].astype(float)
    history_len = len(work)

    last_ts = work["timestamp"].iloc[-1]
    future_rows = [
        {
            "timestamp": last_ts + pd.Timedelta(hours=step),
            "arrivals": np.nan,
            "is_holiday": int((last_ts + pd.Timedelta(hours=step)).strftime("%Y-%m-%d") in holidays),
        }
        for step in range(1, hours_ahead + 1)
    ]
    work = pd.concat([work, pd.DataFrame(future_rows)], ignore_index=True)

    # Iterate over the forecast rows, filling each one in turn so subsequent
    # lag features see the predicted value.
    for i in range(history_len, len(work)):
        feats = build_features(work.iloc[: i + 1])
        x = feats.iloc[[-1]][feat_cols]
        yhat = float(max(0.0, model.predict(x)[0]))
        work.at[i, "arrivals"] = yhat

    forecast = work.iloc[history_len:][["timestamp", "arrivals"]].rename(
        columns={"arrivals": "forecast"}
    ).reset_index(drop=True)
    return forecast


def stress_zone(value: float) -> str:
    """Map an hourly arrival count to a stress zone label used by the heatmap."""
    if value >= 13:
        return "red"
    if value >= 10:
        return "amber"
    return "safe"


if __name__ == "__main__":
    train()
