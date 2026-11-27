"""Synthetic clinical rows in the logger's CSV schema.

Primary mode: smoothed bootstrap of real NHANES adults, so age/sex/BMI/HbA1c/glucose keep
their real joint distribution per class. Fallback (no NHANES download): independent
normals from config/tabular_fallback (marked in the output).
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from common import PUBLIC, load_config

NHANES_CSV = PUBLIC / "nhanes" / "nhanes_adults.csv"


def _from_nhanes(n_ctrl, n_dm, rng):
    df = pd.read_csv(NHANES_CSV)
    df = df[df.fasting_glucose.notna()]  # keep rows with a measured fasting glucose
    parts = []
    for label, n in ((0, n_ctrl), (1, n_dm)):
        pool = df[df.diabetic == label]
        s = pool.sample(n, replace=True, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
        # Jitter so no row is an exact copy of a NHANES participant.
        s["age"] = np.clip(s.age + rng.normal(0, 2, n), 18, 85).round()
        s["bmi"] = np.clip(s.bmi * rng.normal(1, 0.03, n), 15, 70).round(1)
        s["hba1c"] = np.clip(s.hba1c + rng.normal(0, 0.1, n), 4.0, 16).round(1)
        s["fasting_glucose"] = np.clip(s.fasting_glucose * rng.normal(1, 0.03, n), 50, 500).round()
        parts.append(s)
    out = pd.concat(parts, ignore_index=True)
    out["tabular_source"] = "nhanes_bootstrap"
    return out


def _from_fallback(n_ctrl, n_dm, rng, cfg):
    fb = cfg["tabular_fallback"]
    parts = []
    for label, n, p in ((0, n_ctrl, fb["control"]), (1, n_dm, fb["diabetic"])):
        parts.append(pd.DataFrame(dict(
            age=np.clip(rng.normal(*p["age"], n), 18, 85).round(),
            sex=rng.choice(["M", "F"], n),
            bmi=np.clip(rng.normal(*p["bmi"], n), 16, 60).round(1),
            hba1c=np.clip(rng.normal(*p["hba1c"], n), 4.0, 14).round(1),
            fasting_glucose=np.clip(rng.normal(*p["glucose"], n), 60, 450).round(),
            diabetic=label)))
    out = pd.concat(parts, ignore_index=True)
    # keep labels consistent with ADA thresholds
    out.loc[out.diabetic == 0, "hba1c"] = out.loc[out.diabetic == 0, "hba1c"].clip(upper=6.4)
    out.loc[out.diabetic == 0, "fasting_glucose"] = out.loc[out.diabetic == 0, "fasting_glucose"].clip(upper=125)
    out["tabular_source"] = "fallback_assumed"
    return out


def generate(n, diabetic_ratio=0.5, seed=42, cfg=None, prefix="SYN", start_index=1):
    cfg = cfg or load_config()
    rng = np.random.default_rng(seed)
    n_dm = int(round(n * diabetic_ratio))
    n_ctrl = n - n_dm
    base = _from_nhanes(n_ctrl, n_dm, rng) if NHANES_CSV.exists() else _from_fallback(n_ctrl, n_dm, rng, cfg)
    base = base.sample(frac=1, random_state=seed).reset_index(drop=True)

    env = cfg["environment"]
    t0 = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
    rows = []
    for i, r in base.iterrows():
        idx = start_index + i
        start = t0 + timedelta(minutes=10 * idx)
        dur = int(rng.integers(120, 420))
        stop = start + timedelta(seconds=dur)
        atm = float(np.clip(rng.normal(env["atmospheric_c"]["mean"], env["atmospheric_c"]["sd"]),
                            env["atmospheric_c"]["low"], env["atmospheric_c"]["high"]))
        rows.append({
            "Record_Number": idx,
            "Patient_Name": f"{prefix}-{idx:06d}",
            "Diabetic": int(r.diabetic),
            "Glucose_mgdL": int(r.fasting_glucose),
            "Glucose_Type": "Fasting",
            "HbA1c_pct": float(r.hba1c),
            "Emissivity": env["emissivity"]["value"],
            "Relative_Humidity_pct": int(rng.integers(env["humidity_pct"]["low"], env["humidity_pct"]["high"] + 1)),
            "Atmospheric_Temp_C": round(atm, 1),
            "Object_Distance_m": round(float(rng.uniform(env["distance_m"]["low"], env["distance_m"]["high"])), 2),
            "Session_Start_UTC": start.isoformat().replace("+00:00", "Z"),
            "Session_Stop_UTC": stop.isoformat().replace("+00:00", "Z"),
            "Duration_Seconds": dur,
            "Created_At": stop.isoformat().replace("+00:00", "Z"),
            "subject_id": f"{prefix}{idx:06d}",
            "age": int(r.age),
            "sex": r.sex,
            "bmi": float(r.bmi),
            "tabular_source": r.tabular_source,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate(10)
    print(df[["subject_id", "Diabetic", "Glucose_mgdL", "HbA1c_pct", "age", "sex", "bmi",
              "Atmospheric_Temp_C", "tabular_source"]])
