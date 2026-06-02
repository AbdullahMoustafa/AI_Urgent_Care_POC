# Urgent Care AI POC — ED Triage & Operational Forecasting

A portfolio recreation of the SAS Health Holding Urgent Care POC. Three machine-learning models work together to support emergency-department (ED) clinical staff and operations:

| # | Model | Goal |
|---|-------|------|
| 1 | **NLP Triage** | Read free-text triage notes to detect hidden high-acuity cases (stroke, sepsis, MI) that may be undercoded by nursing staff. |
| 2 | **Acuity & Disposition Prediction** | At triage, predict probability of admission (Home / Ward / ICU) so beds, specialists, and transport can be lined up in parallel. |
| 3 | **Operational Forecasting** | Forecast hourly ED arrivals 24-72h ahead to drive proactive staffing and surge planning. |

All data is **synthetic** — generated locally to match the schemas described in the original POC document. No real patient data is used.

## Project structure

```
POC/
├── data/
│   ├── generate_synthetic_data.py   # Creates the three datasets
│   ├── ed_encounters.csv            # Demographics, vitals, CTAS, disposition
│   ├── triage_notes.csv             # Free-text nurse notes
│   └── arrivals_hourly.csv          # Hourly time-series for forecasting
├── models/
│   ├── model1_nlp_triage.py
│   ├── model2_acuity_prediction.py
│   ├── model3_forecasting.py
│   └── trained/                     # Pickled models written here
├── app/
│   ├── streamlit_app.py             # Landing page
│   └── pages/
│       ├── 1_NLP_Triage.py
│       ├── 2_Acuity_Prediction.py
│       └── 3_Operational_Forecast.py
├── requirements.txt
└── README.md
```

## Quick start

```powershell
# 1. Install dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Generate data + train all three models in one shot
python setup.py

# 3. Launch the dashboard
streamlit run app/streamlit_app.py
```

Or run each step individually:

```powershell
python data/generate_synthetic_data.py    # synthetic data -> data/*.csv
python models/model1_nlp_triage.py        # prints AUC, saves model
python models/model2_acuity_prediction.py # prints AUC, saves model
python models/model3_forecasting.py       # prints MAPE, saves model
streamlit run app/streamlit_app.py
```

The Streamlit app opens in your browser at http://localhost:8501.

## Success criteria (from the original POC)

| Model | Target |
|-------|--------|
| NLP Triage | AUC ≥ 0.70 on hold-out |
| Acuity Prediction | AUC ≥ 0.70 on hold-out |
| Operational Forecasting | MAPE < 20% on hold-out |

Training scripts print these metrics so you can verify each model meets the bar.

## Notes

- Synthetic data is seeded for reproducibility — you'll get the same numbers each run.
- The NLP model uses TF-IDF + Logistic Regression for fast, explainable predictions. Swap in a transformer (e.g. `sentence-transformers`) for higher accuracy at the cost of speed.
- The forecasting model uses Gradient Boosting on cyclical time features (hour, day-of-week, holiday flag) plus lag features. Prophet/ARIMA are reasonable swaps.
