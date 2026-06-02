"""
Synthetic ED data generator for the Urgent Care AI POC.

Produces three CSVs:
  - ed_encounters.csv     Patient-level encounter records (demographics, vitals, CTAS, disposition)
  - triage_notes.csv      Free-text nurse notes, some encoding hidden high-acuity patterns
  - arrivals_hourly.csv   Hourly arrival counts with seasonality, weekday/weekend, holiday effects

Run:
    python data/generate_synthetic_data.py
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(seed=42)
DATA_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Encounter + triage-note generation
# ---------------------------------------------------------------------------

# Each clinical pattern carries phrases that look like real nurse-shorthand and
# a "true acuity" that the NLP model should be able to recover from the text.
CLINICAL_PATTERNS = {
    "stroke": {
        "true_ctas": 2,
        "icd": "I63",
        "p_admit_icu": 0.35,
        "p_admit_ward": 0.55,
        "phrases": [
            "{age}{sex}. Family says she's been 'talking funny' since dinner. Right arm feels weak. Last well around {lwt}.",
            "{age}{sex} brought in by EMS, slurred speech noted en route, facial droop on left side. FAST positive.",
            "{age}{sex}. Sudden onset right-sided weakness ~2h ago, slurred words, no chest pain. Within tPA window.",
            "{age}{sex} c/o numbness left arm + leg since this morning. Speech a bit garbled. Husband called 911.",
            "{age}{sex}. Witnessed left-sided facial droop and arm drift at home. NIHSS pending. Stroke alert.",
        ],
    },
    "sepsis": {
        "true_ctas": 2,
        "icd": "A41",
        "p_admit_icu": 0.30,
        "p_admit_ward": 0.60,
        "phrases": [
            "{age}{sex}. Fever 39.2, rigors, BP 88/52, tachy 118. Looks unwell. Possible UTI source.",
            "{age}{sex} from nursing home, altered mentation, hypotensive on arrival. Lactate sent.",
            "{age}{sex}. Three days fever, productive cough, RR 24, SpO2 91% on RA. Concern for pneumonia/sepsis.",
            "{age}{sex} post-op day 5, wound red and warm, febrile to 38.9, tachycardic. Septic workup started.",
            "{age}{sex}. Chills since yesterday, BP 90/55, HR 122, lactate 3.4. Sepsis criteria met.",
        ],
    },
    "mi": {
        "true_ctas": 2,
        "icd": "I21",
        "p_admit_icu": 0.40,
        "p_admit_ward": 0.55,
        "phrases": [
            "{age}{sex}. Crushing central chest pain radiating to left arm, diaphoretic, nauseated. 45min duration.",
            "{age}{sex} c/o substernal pressure since this morning, SOB on exertion. Hx HTN, smoker. ECG pending.",
            "{age}{sex}. Sudden severe chest pain at rest, radiates to jaw. Pale, sweaty. Possible STEMI.",
            "{age}{sex} chest tightness x 2h, worse with exertion, relieved partially with rest. Troponin sent.",
            "{age}{sex}. Pressure-like chest pain + left arm numbness, diaphoresis. Cath lab on standby.",
        ],
    },
    "minor": {
        "true_ctas": 4,
        "icd": "S93",
        "p_admit_icu": 0.00,
        "p_admit_ward": 0.05,
        "phrases": [
            "{age}{sex} twisted ankle playing football this evening. Swollen, can bear partial weight.",
            "{age}{sex} fell off bike, scraped knee. Tetanus up to date. No LOC.",
            "{age}{sex}. Sore throat x 3 days, mild fever, no SOB. Eating and drinking ok.",
            "{age}{sex} c/o lower back pain after lifting boxes. No red flags, no neuro deficit.",
            "{age}{sex}. Rash on forearm, itchy, started after gardening. No systemic symptoms.",
        ],
    },
    "mild": {
        "true_ctas": 3,
        "icd": "R10",
        "p_admit_icu": 0.02,
        "p_admit_ward": 0.20,
        "phrases": [
            "{age}{sex} c/o abdominal pain RLQ x 1 day, no fever, no vomiting. Tenderness on palpation.",
            "{age}{sex}. Headache x 2 days, mild photophobia, no neuro deficits. Hx migraines.",
            "{age}{sex} mild SOB on exertion, no chest pain, no fever. Hx asthma, used inhaler at home.",
            "{age}{sex} vomiting x 6h, mild epigastric pain. Tolerating sips. No blood in vomit.",
            "{age}{sex}. Dizziness on standing since yesterday. BP a bit low. No focal deficits.",
        ],
    },
}

PATTERN_WEIGHTS = {"stroke": 0.04, "sepsis": 0.05, "mi": 0.04, "mild": 0.42, "minor": 0.45}


def _age_sex_str(age: int, sex: str) -> str:
    return f"{age}{sex}"


def _last_well_time(arrival: datetime) -> str:
    hours_ago = RNG.integers(1, 8)
    return (arrival - timedelta(hours=int(hours_ago))).strftime("%H:%M")


def _generate_vitals(pattern: str, age: int) -> dict:
    """Vitals correlated with the underlying pattern, with realistic noise."""
    if pattern == "sepsis":
        sbp = RNG.normal(92, 8); dbp = RNG.normal(55, 6)
        hr = RNG.normal(118, 10); rr = RNG.normal(24, 3)
        spo2 = RNG.normal(92, 3); temp = RNG.normal(38.8, 0.6)
    elif pattern == "mi":
        sbp = RNG.normal(150, 15); dbp = RNG.normal(92, 8)
        hr = RNG.normal(98, 12); rr = RNG.normal(20, 3)
        spo2 = RNG.normal(96, 2); temp = RNG.normal(36.8, 0.3)
    elif pattern == "stroke":
        sbp = RNG.normal(170, 18); dbp = RNG.normal(95, 10)
        hr = RNG.normal(88, 10); rr = RNG.normal(18, 2)
        spo2 = RNG.normal(97, 2); temp = RNG.normal(36.8, 0.3)
    elif pattern == "mild":
        sbp = RNG.normal(128, 12); dbp = RNG.normal(80, 7)
        hr = RNG.normal(86, 10); rr = RNG.normal(18, 2)
        spo2 = RNG.normal(98, 1.5); temp = RNG.normal(37.0, 0.5)
    else:  # minor
        sbp = RNG.normal(122, 10); dbp = RNG.normal(78, 6)
        hr = RNG.normal(80, 10); rr = RNG.normal(16, 2)
        spo2 = RNG.normal(98, 1.2); temp = RNG.normal(36.8, 0.3)

    # Age correction
    sbp += (age - 50) * 0.3

    return {
        "sbp": int(np.clip(sbp, 70, 220)),
        "dbp": int(np.clip(dbp, 40, 130)),
        "hr": int(np.clip(hr, 40, 180)),
        "rr": int(np.clip(rr, 8, 40)),
        "spo2": int(np.clip(spo2, 80, 100)),
        "temp": round(float(np.clip(temp, 35.0, 41.0)), 1),
    }


def _nurse_ctas(true_ctas: int) -> int:
    """Simulate human triage: usually correct, but sometimes undercodes high-acuity cases."""
    if true_ctas <= 2:
        # 30% chance nurse undercodes (the problem the NLP model solves)
        roll = RNG.random()
        if roll < 0.30:
            return min(true_ctas + RNG.integers(1, 3), 5)
        return true_ctas
    # Lower-acuity patterns are coded close to truth
    delta = RNG.choice([-1, 0, 0, 0, 1], p=[0.05, 0.40, 0.30, 0.15, 0.10])
    return int(np.clip(true_ctas + delta, 1, 5))


def _disposition(pattern: str) -> str:
    cfg = CLINICAL_PATTERNS[pattern]
    r = RNG.random()
    if r < cfg["p_admit_icu"]:
        return "ICU"
    if r < cfg["p_admit_icu"] + cfg["p_admit_ward"]:
        return "Ward"
    # 5% chance of LWBS proportional to crowding (simplified)
    if RNG.random() < 0.07:
        return "LWBS"
    return "Home"


def generate_encounters(n: int = 5000, start: str = "2025-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    start_dt = datetime.fromisoformat(start)
    encounters = []
    notes = []

    patterns = list(CLINICAL_PATTERNS.keys())
    pattern_probs = [PATTERN_WEIGHTS[p] for p in patterns]

    for i in range(n):
        pattern = RNG.choice(patterns, p=pattern_probs)
        cfg = CLINICAL_PATTERNS[pattern]

        # Sicker patterns skew older
        if pattern in ("stroke", "mi"):
            age = int(np.clip(RNG.normal(68, 12), 25, 95))
        elif pattern == "sepsis":
            age = int(np.clip(RNG.normal(60, 18), 18, 95))
        else:
            age = int(np.clip(RNG.normal(42, 18), 1, 90))

        sex = RNG.choice(["M", "F"])
        arrival = start_dt + timedelta(minutes=int(i * (365 * 24 * 60) / n) + int(RNG.integers(-30, 30)))
        vitals = _generate_vitals(pattern, age)
        true_ctas = cfg["true_ctas"]
        nurse_ctas = _nurse_ctas(true_ctas)
        disposition = _disposition(pattern)
        arrival_mode = RNG.choice(["Walk-in", "EMS", "Transfer"], p=[0.70, 0.25, 0.05])

        encounter_id = f"ENC{100000 + i}"
        encounters.append({
            "encounter_id": encounter_id,
            "patient_id": f"PT{200000 + i}",
            "age": age,
            "sex": sex,
            "arrival_dt": arrival.isoformat(timespec="minutes"),
            "arrival_mode": arrival_mode,
            "nurse_ctas": nurse_ctas,
            "true_ctas": true_ctas,
            "icd10": cfg["icd"],
            "disposition": disposition,
            "true_pattern": pattern,
            **vitals,
        })

        # Generate note text
        template = RNG.choice(cfg["phrases"])
        sex_word = "F" if sex == "F" else "M"
        note_text = template.format(
            age=age,
            sex=sex_word,
            lwt=_last_well_time(arrival),
        )
        notes.append({
            "encounter_id": encounter_id,
            "triage_note": note_text,
            "hidden_severity": int(pattern in ("stroke", "sepsis", "mi") and nurse_ctas >= 3),
            "true_pattern": pattern,
        })

    return pd.DataFrame(encounters), pd.DataFrame(notes)


# ---------------------------------------------------------------------------
# Hourly arrivals generation
# ---------------------------------------------------------------------------

HOLIDAYS_2025 = {
    "2025-01-01", "2025-04-18", "2025-04-20", "2025-05-26",
    "2025-07-04", "2025-09-01", "2025-11-27", "2025-12-25",
}


def generate_hourly_arrivals(start: str = "2025-01-01", end: str = "2026-01-31") -> pd.DataFrame:
    """Hourly arrival counts shaped by hour-of-day, day-of-week, and holidays."""
    timestamps = pd.date_range(start=start, end=end, freq="h", inclusive="left")
    records = []
    for ts in timestamps:
        # Base hourly profile: low overnight, peak afternoon
        hour_profile = {
            0: 3, 1: 2, 2: 2, 3: 2, 4: 2, 5: 2, 6: 3, 7: 4,
            8: 5, 9: 7, 10: 9, 11: 10, 12: 11, 13: 12, 14: 13, 15: 13,
            16: 12, 17: 11, 18: 10, 19: 9, 20: 8, 21: 7, 22: 5, 23: 4,
        }
        base = hour_profile[ts.hour]
        # Day-of-week effect: Monday peak, weekends lighter overnight
        dow = ts.dayofweek  # 0=Mon
        dow_multiplier = {0: 1.20, 1: 1.05, 2: 1.05, 3: 1.05, 4: 1.10, 5: 0.95, 6: 0.85}[dow]
        # Holiday effect: surge on holidays
        if ts.strftime("%Y-%m-%d") in HOLIDAYS_2025:
            holiday_mult = 1.40
        else:
            holiday_mult = 1.0
        # Seasonal: respiratory bump in winter (Dec-Feb)
        if ts.month in (12, 1, 2):
            seasonal = 1.15
        else:
            seasonal = 1.0

        mean = base * dow_multiplier * holiday_mult * seasonal
        arrivals = max(0, int(RNG.poisson(mean)))
        records.append({
            "timestamp": ts,
            "arrivals": arrivals,
            "facility": "Main ED",
            "is_holiday": int(ts.strftime("%Y-%m-%d") in HOLIDAYS_2025),
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating encounters and triage notes...")
    encounters_df, notes_df = generate_encounters(n=5000)
    encounters_df.to_csv(DATA_DIR / "ed_encounters.csv", index=False)
    notes_df.to_csv(DATA_DIR / "triage_notes.csv", index=False)
    print(f"  encounters: {len(encounters_df):,} rows  ->  {DATA_DIR / 'ed_encounters.csv'}")
    print(f"  notes:      {len(notes_df):,} rows  ->  {DATA_DIR / 'triage_notes.csv'}")
    print(f"  hidden-severity positive rate: {notes_df['hidden_severity'].mean():.1%}")
    print(f"  disposition mix: {encounters_df['disposition'].value_counts().to_dict()}")

    print("\nGenerating hourly arrivals...")
    arrivals_df = generate_hourly_arrivals()
    arrivals_df.to_csv(DATA_DIR / "arrivals_hourly.csv", index=False)
    print(f"  arrivals: {len(arrivals_df):,} rows  ->  {DATA_DIR / 'arrivals_hourly.csv'}")
    print(f"  mean/hr: {arrivals_df['arrivals'].mean():.1f}  max/hr: {arrivals_df['arrivals'].max()}")

    print("\nDone.")


if __name__ == "__main__":
    main()
