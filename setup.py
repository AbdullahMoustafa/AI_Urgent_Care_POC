"""
One-shot setup: generate synthetic data + train all three models.

Run:
    python setup.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Generate synthetic data", [sys.executable, "data/generate_synthetic_data.py"]),
    ("Train Model 1 (NLP Triage)", [sys.executable, "models/model1_nlp_triage.py"]),
    ("Train Model 2 (Acuity Prediction)", [sys.executable, "models/model2_acuity_prediction.py"]),
    ("Train Model 3 (Operational Forecasting)", [sys.executable, "models/model3_forecasting.py"]),
]


def main() -> int:
    for label, cmd in STEPS:
        print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            print(f"\nStep failed: {label}")
            return result.returncode

    print("\n" + "=" * 70)
    print("Setup complete. Launch the dashboard with:")
    print("    streamlit run app/streamlit_app.py")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
