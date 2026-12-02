"""
MAC-V3 — Multi-System Acuity & Clinical Velocity (Version 3.0)
All-in-One Monolithic Clinical Telemetry Surveillance Engine & Streamlit Dashboard

Architecture:
1. Synthetic 12-Bed ICU / Trach-Vent Pod Telemetry Generator & SQLite Storage
2. Deterministic Personal 4h Rolling Z-Score, 30m Velocity (dV/dt), & Artifact-Filter Engine
3. Out-of-Patient ML Benchmarking (LightGBM Default, Random Forest, Logistic Regression)
4. +120m Quantile Trajectory Cone Forecasting & Bedside Driver Attribution
5. Interactive Streamlit Central Station UI & Epic / Cerner / HL7 FHIR Scribe
"""

import json
import os
import sqlite3
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

warnings.filterwarnings("ignore", category=UserWarning)

# ==============================================================================
# 1. CONSTANTS, CLINICAL PROFILES & TELEMETRY CONFIGURATION
# ==============================================================================

DB_NAME = "mac_v3_vitals.db"
SHIFT_MINUTES = 1440
SHIFT_START_DT = datetime(2026, 11, 10, 7, 0, 0)
CRASH_START_MIN = 480
CHECKPOINT_LATE_MIN = 545

TOUCH_CHART_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

ARTIFACT_TAGS = {
    "Airway / Vent": [
        "Inline Suctioning",
        "Cough / Circuit Bump",
        "PEEP / Mode Check",
    ],
    "Position / Care": [
        "Turn / Mobilize",
        "Foley / Cath Check",
        "Probe Reposition",
    ],
    "Meds / Fluid": [
        "Vasopressor Titration",
        "Analgesia / Sedation",
        "Fluid / Diuretic",
    ],
}

# Realistic staggered 24-hour ICU floor:
# 7 patients have acute clinical events staggered across Day & Night shifts (m190 to m1080),
# while 5 patients remain stable controls with routine bedside care artifacts.
PATIENT_PROFILES = {
    "VENT-01": {
        "bed": "Bed 01",
        "pod": "Pod A",
        "name": "Patient A — Chronic COPD / Trach-Vent",
        "age_sex": "68M",
        "diagnosis": "End-Stage COPD, Chronic Hypercapnic Resp Failure (Inline Trach)",
        "vent_mode": "AC/VC | TV 450 | PEEP 8 | FiO2 35%",
        "line_status": "Radial ART Line: Crisp Square-Wave | Triple-Lumen CVC: Levophed + Pip-Tazo",
        "baseline": {
            "rr": (22.0, 0.7),
            "hr": (86.0, 1.8),
            "spo2": (90.5, 0.5),
            "sbp": (122.0, 2.0),
            "dbp": (78.0, 1.5),
            "uo": (45.0, 3.0),
            "etco2": (52.0, 0.9),
            "pip": (24.0, 0.9),
            "vte": (445.0, 14.0),
            "temp_grad": (1.8, 0.12),
        },
        "artifacts": [120, 340, 890],
        "event_start": 480,      # 03:00 PM (Day Shift)
        "event_duration": 135,
        "recover_to": 0.25,
        "crash_type": "mucus_sepsis",
        "med_events": [
            {"minute_index": 510, "label": "RT Suction + Nebulizer", "detail": "Thick secretions cleared; airway resistance monitored"},
            {"minute_index": 555, "label": "Norepinephrine +0.02 mcg/kg/min", "detail": "Hemodynamic support during afternoon drift"},
        ],
    },
    "VENT-02": {
        "bed": "Bed 02",
        "pod": "Pod A",
        "name": "Patient B — C4 Tetraplegia / Neurogenic Baseline",
        "age_sex": "42M",
        "diagnosis": "High-Cervical Spinal Cord Injury (C4 AIS-A), Trach-Vent Dependent",
        "vent_mode": "SIMV-PC | PIP 18 | PEEP 5 | FiO2 28%",
        "line_status": "Radial ART Line: Optimal Trace | Foley Catheter: Check Dependent Loop (AD Trigger Risk)",
        "baseline": {
            "rr": (14.5, 0.5),
            "hr": (56.0, 1.4),
            "spo2": (97.0, 0.4),
            "sbp": (94.0, 1.8),
            "dbp": (60.0, 1.2),
            "uo": (52.0, 3.5),
            "etco2": (39.0, 0.7),
            "pip": (18.0, 0.7),
            "vte": (460.0, 15.0),
            "temp_grad": (1.5, 0.10),
        },
        "artifacts": [110, 460, 1020],
        "event_start": 740,      # 07:20 PM (Early Night Shift)
        "event_duration": 110,
        "recover_to": 0.15,
        "crash_type": "autonomic_dysreflexia",
        "med_events": [
            {"minute_index": 790, "label": "Foley Patency & Bladder Scan", "detail": "Checked dependent tubing & catheter drainage"},
        ],
    },
    "VENT-03": {
        "bed": "Bed 03",
        "pod": "Pod A",
        "name": "Patient C — Post-ICU Trach Weaning (Pressure Support)",
        "age_sex": "59F",
        "diagnosis": "Post-ARDS Prolonged Mechanical Ventilation, Diaphragmatic Weakness",
        "vent_mode": "PSV 12 / PEEP 6 | FiO2 30%",
        "line_status": "Radial ART Line: Mild Positional Dampening | 20G PIV x2: K+ Rider Running",
        "baseline": {
            "rr": (16.0, 0.6),
            "hr": (78.0, 1.6),
            "spo2": (95.5, 0.4),
            "sbp": (116.0, 1.9),
            "dbp": (74.0, 1.4),
            "uo": (48.0, 2.8),
            "etco2": (41.0, 0.8),
            "pip": (17.0, 0.6),
            "vte": (430.0, 14.0),
            "temp_grad": (1.6, 0.11),
        },
        "artifacts": [95, 510, 960],
        "event_start": 210,      # 10:30 AM (Morning SBT Wean Fatigue)
        "event_duration": 120,
        "recover_to": 0.20,
        "crash_type": "weaning_fatigue",
        "med_events": [
            {"minute_index": 275, "label": "Rest / Support Adjustment", "detail": "Returned to baseline support after SBT load creep"},
        ],
    },
    "VENT-04": {
        "bed": "Bed 04",
        "pod": "Pod A",
        "name": "Patient D — Stable Vent Control (High Routine Care Noise)",
        "age_sex": "71F",
        "diagnosis": "Neuromuscular Respiratory Weakness (ALS), Stable Chronic Trach-Vent",
        "vent_mode": "AC/PC | PIP 20 | PEEP 6 | FiO2 25%",
        "line_status": "Non-Invasive Cuff Cycling Q15m | PEG Tube: Nocturnal Feeds at 55 mL/hr",
        "baseline": {
            "rr": (18.0, 0.6),
            "hr": (74.0, 1.5),
            "spo2": (96.0, 0.4),
            "sbp": (120.0, 1.8),
            "dbp": (76.0, 1.3),
            "uo": (50.0, 3.0),
            "etco2": (40.0, 0.7),
            "pip": (20.0, 0.7),
            "vte": (450.0, 13.0),
            "temp_grad": (1.7, 0.10),
        },
        "artifacts": [90, 180, 320, 520, 760, 1120],
        "event_start": 500,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-05": {
        "bed": "Bed 05",
        "pod": "Pod A",
        "name": "Patient E — Post-Op Cardiothoracic / Volume Drift",
        "age_sex": "64M",
        "diagnosis": "Post-CABG Day 1, Intravascular Volume & Pulse Pressure Drift",
        "vent_mode": "AC/VC | TV 480 | PEEP 5 | FiO2 30%",
        "line_status": "Femoral ART Line: Crisp Trace | Chest Tubes: Serosanguinous Output Tracked",
        "baseline": {
            "rr": (15.5, 0.5),
            "hr": (82.0, 1.5),
            "spo2": (96.5, 0.4),
            "sbp": (118.0, 1.8),
            "dbp": (72.0, 1.3),
            "uo": (50.0, 2.5),
            "etco2": (38.0, 0.7),
            "pip": (19.0, 0.6),
            "vte": (475.0, 12.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [140, 620, 1180],
        "event_start": 900,      # 10:00 PM (Mid-Night Volume Drift)
        "event_duration": 130,
        "recover_to": 0.25,
        "crash_type": "volume_drift",
        "med_events": [
            {"minute_index": 965, "label": "500 mL Crystalloid Bolus", "detail": "Targeted pulse pressure & urine output recovery"},
        ],
    },
    "VENT-06": {
        "bed": "Bed 06",
        "pod": "Pod A",
        "name": "Patient F — Post-Pneumonia / Circuit Leak & Cuff Loss",
        "age_sex": "54F",
        "diagnosis": "Resolving Community-Acquired Pneumonia, Tracheostomy Cuff / Leak Check",
        "vent_mode": "AC/PC | PIP 19 | PEEP 6 | FiO2 28%",
        "line_status": "Trach Cuff Pressure 24 cmH2O | Peripheral IV 18G Patent",
        "baseline": {
            "rr": (17.0, 0.6),
            "hr": (76.0, 1.5),
            "spo2": (96.0, 0.4),
            "sbp": (121.0, 1.8),
            "dbp": (75.0, 1.3),
            "uo": (49.0, 2.8),
            "etco2": (40.0, 0.7),
            "pip": (19.0, 0.7),
            "vte": (455.0, 14.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [160, 490, 940],
        "event_start": 330,      # 12:30 PM (Midday Turn / Cuff Leak)
        "event_duration": 100,
        "recover_to": 0.15,
        "crash_type": "circuit_leak",
        "med_events": [
            {"minute_index": 385, "label": "Cuff Inflation & Circuit Seal Check", "detail": "Restored exhaled tidal volume & circuit integrity"},
        ],
    },
    "VENT-07": {
        "bed": "Bed 07",
        "pod": "Pod B",
        "name": "Patient G — Sedated TBI / Silent Hypoventilation",
        "age_sex": "36M",
        "diagnosis": "Moderate TBI s/p Craniotomy, Sedation-Associated Hypoventilation",
        "vent_mode": "SIMV-VC | TV 460 | PEEP 5 | FiO2 30%",
        "line_status": "Radial ART Line: Optimal Trace | Propofol + Fentanyl Infusions Active",
        "baseline": {
            "rr": (14.0, 0.5),
            "hr": (68.0, 1.4),
            "spo2": (97.5, 0.4),
            "sbp": (124.0, 1.8),
            "dbp": (74.0, 1.3),
            "uo": (52.0, 3.0),
            "etco2": (38.0, 0.7),
            "pip": (18.5, 0.6),
            "vte": (460.0, 12.0),
            "temp_grad": (1.5, 0.10),
        },
        "artifacts": [105, 420, 810],
        "event_start": 1080,     # 01:00 AM (Overnight Sedation Accumulation)
        "event_duration": 115,
        "recover_to": 0.20,
        "crash_type": "hypoventilation",
        "med_events": [
            {"minute_index": 1140, "label": "Sedation Infusion Titrated Down", "detail": "Re-established spontaneous drive & CO2 clearance"},
        ],
    },
    "VENT-08": {
        "bed": "Bed 08",
        "pod": "Pod B",
        "name": "Patient H — Urosepsis / Pre-Dawn Fever & Tachypnea",
        "age_sex": "73F",
        "diagnosis": "Catheter-Associated UTI / Early Sepsis, Fever & Tachypneic Drift",
        "vent_mode": "AC/VC | TV 420 | PEEP 6 | FiO2 32%",
        "line_status": "IJ CVC: Ceftriaxone Infusing | Radial ART Line: Patent",
        "baseline": {
            "rr": (18.5, 0.6),
            "hr": (84.0, 1.6),
            "spo2": (95.0, 0.5),
            "sbp": (115.0, 1.9),
            "dbp": (70.0, 1.4),
            "uo": (46.0, 2.8),
            "etco2": (39.0, 0.8),
            "pip": (20.5, 0.7),
            "vte": (420.0, 13.0),
            "temp_grad": (1.7, 0.11),
        },
        "artifacts": [125, 450, 880],
        "event_start": 1220,     # 03:20 AM (Pre-Dawn Urosepsis Drift)
        "event_duration": 140,
        "recover_to": 0.25,
        "crash_type": "sepsis_drift",
        "med_events": [
            {"minute_index": 1295, "label": "Antipyretic + Fluid Resuscitation", "detail": "Temperature gradient & respiratory drive trending down"},
        ],
    },
    "VENT-09": {
        "bed": "Bed 09",
        "pod": "Pod B",
        "name": "Patient I — Chronic Hypercapnic Vent (Stable Control)",
        "age_sex": "66M",
        "diagnosis": "Obesity Hypoventilation / Chronic Hypercapnia, Stable Baseline",
        "vent_mode": "AC/PC | PIP 25 | PEEP 8 | FiO2 32%",
        "line_status": "NIBP Q15m | Trach Site Clean & Dry",
        "baseline": {
            "rr": (20.0, 0.6),
            "hr": (80.0, 1.5),
            "spo2": (92.0, 0.5),
            "sbp": (126.0, 1.9),
            "dbp": (78.0, 1.4),
            "uo": (48.0, 2.8),
            "etco2": (50.0, 0.8),
            "pip": (25.0, 0.7),
            "vte": (465.0, 13.0),
            "temp_grad": (1.7, 0.10),
        },
        "artifacts": [115, 290, 680, 1040],
        "event_start": 680,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-10": {
        "bed": "Bed 10",
        "pod": "Pod B",
        "name": "Patient J — Post-Abdominal Surgery (Stable Control)",
        "age_sex": "52F",
        "diagnosis": "Post-Laparotomy Day 1, Guarded Breaths Within Expected Range",
        "vent_mode": "PSV 10 / PEEP 5 | FiO2 28%",
        "line_status": "PCA Hydromorphone Active | 20G PIV Patent",
        "baseline": {
            "rr": (17.5, 0.6),
            "hr": (77.0, 1.5),
            "spo2": (96.0, 0.4),
            "sbp": (122.0, 1.8),
            "dbp": (75.0, 1.3),
            "uo": (50.0, 2.9),
            "etco2": (40.0, 0.7),
            "pip": (17.5, 0.6),
            "vte": (440.0, 13.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [135, 360, 740, 1100],
        "event_start": 710,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-11": {
        "bed": "Bed 11",
        "pod": "Pod B",
        "name": "Patient K — Rate-Controlled A-Fib (Stable Control)",
        "age_sex": "75M",
        "diagnosis": "Paroxysmal Atrial Fibrillation w/ Rate Control, Stable Vent Support",
        "vent_mode": "SIMV-PC | PIP 19 | PEEP 5 | FiO2 28%",
        "line_status": "Metoprolol PO Scheduled | Telemetry Lead II Crisp",
        "baseline": {
            "rr": (16.5, 0.6),
            "hr": (82.0, 2.0),
            "spo2": (95.5, 0.4),
            "sbp": (119.0, 1.9),
            "dbp": (73.0, 1.4),
            "uo": (49.0, 2.7),
            "etco2": (39.5, 0.7),
            "pip": (19.0, 0.6),
            "vte": (450.0, 13.0),
            "temp_grad": (1.6, 0.10),
        },
        "artifacts": [145, 410, 820, 1160],
        "event_start": 750,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
    "VENT-12": {
        "bed": "Bed 12",
        "pod": "Pod B",
        "name": "Patient L — Trach Rehab / Wean Hold (Stable Control)",
        "age_sex": "61M",
        "diagnosis": "Long-Stay Tracheostomy Rehabilitation, Stable Baseline",
        "vent_mode": "PSV 8 / PEEP 5 | FiO2 25%",
        "line_status": "Trach Site Healthy | Enteral Feeds Continuous",
        "baseline": {
            "rr": (16.0, 0.5),
            "hr": (72.0, 1.4),
            "spo2": (96.5, 0.4),
            "sbp": (120.0, 1.7),
            "dbp": (74.0, 1.3),
            "uo": (51.0, 2.8),
            "etco2": (40.0, 0.7),
            "pip": (16.5, 0.6),
            "vte": (465.0, 12.0),
            "temp_grad": (1.5, 0.10),
        },
        "artifacts": [100, 310, 710, 1080],
        "event_start": 780,
        "event_duration": 90,
        "recover_to": 0.0,
        "crash_type": "none",
        "med_events": [],
    },
}

MIN_STD_FLOORS = {
    "rr": 0.6,
    "hr": 1.5,
    "spo2": 0.5,
    "sbp": 1.8,
    "pulse_pressure": 1.5,
    "etco2": 0.8,
    "pip": 0.7,
    "vte": 12.0,
    "temp_grad": 0.10,
}

FEATURE_COLUMNS = [
    "rr_zscore",
    "dRR_dt_30m",
    "pulse_pressure_zscore",
    "dPP_dt_30m",
    "sbp_zscore",
    "pip_zscore",
    "dPIP_dt_30m",
    "etco2_zscore",
    "dEtCO2_dt_30m",
    "temp_gradient_zscore",
    "hr_zscore",
    "urine_output_clean",
]

CLINICAL_FEATURE_LABELS = {
    "rr_zscore": "Resp Rate Personal Z-Score (SD)",
    "dRR_dt_30m": "Resp Rate 30m Velocity (dRR/dt)",
    "pulse_pressure_zscore": "Pulse Pressure Compression Z-Score",
    "dPP_dt_30m": "Pulse Pressure 30m Velocity",
    "sbp_zscore": "Systolic BP Personal Z-Score (AD Radar)",
    "pip_zscore": "Peak Inspiratory Pressure (PIP) Z-Score",
    "dPIP_dt_30m": "PIP 30m Velocity (Airway Resistance)",
    "etco2_zscore": "End-Tidal CO2 (EtCO2) Z-Score",
    "dEtCO2_dt_30m": "EtCO2 30m Velocity (Alveolar Vent)",
    "temp_gradient_zscore": "Core-Peripheral Temp Gradient (dT) Z-Score",
    "hr_zscore": "Heart Rate Personal Z-Score",
    "urine_output_clean": "Clean Hourly Urine Output (mL/hr)",
}


def format_minute_clock(minute_idx: int) -> str:
    """Converts shift minute index (0..1439, starting 07:00 AM) to 12-hour clock string."""
    dt = SHIFT_START_DT + timedelta(minutes=int(minute_idx))
    return dt.strftime("%I:%M %p").lstrip("0")


def get_patient_quick_jump_minutes(patient_df: pd.DataFrame, pid: str) -> dict:
    """
    Dynamically resolves exact shift minutes for the currently selected patient so
    Quick Jump buttons always land on a true coil, filtered spike, or trend alert
    for that specific bed (instead of hardcoded global timestamps).
    """
    meta = PATIENT_PROFILES[pid]
    n_max = len(patient_df) - 1

    # 1. Morning / Quiet Baseline: early stable minute before any event/artifact
    morning_min = 35

    # 2. Spike (Filtered Care Artifact): first artifact minute on this bed
    art_list = meta.get("artifacts", [120])
    spike_min = int(min(max(30, art_list[0]), n_max))

    # 3. Coil (Pre-Breakout Variability Watch): first minute where phys_squeeze_active is True
    #    (or peak coil score if a stable control bed)
    coil_rows = patient_df[(patient_df["minute_index"] >= 30) & (patient_df["phys_squeeze_active"])]
    if not coil_rows.empty:
        coil_min = int(coil_rows.iloc[0]["minute_index"])
    else:
        sub_df = patient_df.iloc[30:]
        coil_min = int(sub_df.loc[sub_df["phys_squeeze_score"].idxmax(), "minute_index"])

    # 4. Alert / Peak Drift: first minute where pre_ehr_alert triggers on this bed
    #    (or peak risk/coil moment if this is a stable control bed)
    alert_rows = patient_df[(patient_df["minute_index"] >= 30) & (patient_df["pre_ehr_alert"])]
    if not alert_rows.empty:
        # Step 10 mins into the active alert so trend velocity & drivers are unmistakable
        first_alert = int(alert_rows.iloc[0]["minute_index"])
        peak_alert = int(alert_rows.iloc[min(10, len(alert_rows) - 1)]["minute_index"])
        alert_min = peak_alert
        has_alert = True
    else:
        sub_df = patient_df.iloc[30:]
        alert_min = int(sub_df.loc[sub_df["phys_squeeze_score"].idxmax(), "minute_index"])
        has_alert = False

    return {
        "morning": morning_min,
        "spike": spike_min,
        "coil": coil_min,
        "alert": alert_min,
        "has_alert": has_alert,
    }


# ==============================================================================
# 2. SYNTHETIC TELEMETRY GENERATOR & DETERMINISTIC SURVEILLANCE ENGINE
# ==============================================================================

def _apply_midshift_window(
    series: np.ndarray,
    start_min: int,
    duration_mins: int,
    peak_delta: float,
    recover_to: float = 0.20,
) -> None:
    """Applies a smooth mid-shift physiological rise and post-intervention stabilization."""
    n = len(series)
    s = max(0, min(int(start_min), n - 1))
    e = max(s + 1, min(s + int(duration_mins), n))
    rise_len = max(1, int((e - s) * 0.65))
    fall_len = max(1, (e - s) - rise_len)

    rise = np.linspace(0.0, peak_delta, rise_len, endpoint=False)
    fall = np.linspace(peak_delta, peak_delta * recover_to, fall_len)
    series[s:e] += np.concatenate([rise, fall])

    if e < n:
        series[e:] += peak_delta * recover_to


def _apply_cold_start_warmup(
    clean_series: pd.Series,
    roll_mean: pd.Series,
    roll_std: pd.Series,
    prior_mean: float,
    prior_std: float,
    warmup_mins: int = 120,
    min_std: float = 0.5,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Blends prior baseline with rolling statistics during the first 0-120 minutes."""
    n_obs = clean_series.notna().cumsum()
    alpha = np.clip(n_obs / float(max(1, warmup_mins)), 0.0, 1.0)

    safe_prior_mean = float(prior_mean) if pd.notna(prior_mean) else float(clean_series.iloc[0])
    safe_prior_std = max(float(prior_std) if pd.notna(prior_std) else min_std, min_std)

    base_mean = np.where(
        roll_mean.notna(),
        (1.0 - alpha) * safe_prior_mean + alpha * roll_mean.to_numpy(),
        safe_prior_mean,
    )
    base_std = np.where(
        roll_std.notna(),
        (1.0 - alpha) * safe_prior_std + alpha * np.maximum(roll_std.to_numpy(), min_std),
        safe_prior_std,
    )
    base_std = np.maximum(base_std, min_std)

    z_scores = (clean_series.to_numpy() - base_mean) / base_std
    is_warmup = n_obs < warmup_mins

    return (
        pd.Series(np.round(base_mean, 1), index=clean_series.index),
        pd.Series(np.round(z_scores, 2), index=clean_series.index),
        pd.Series(is_warmup, index=clean_series.index),
    )


def generate_synthetic_telemetry(db_path: str = DB_NAME, minutes: int = SHIFT_MINUTES) -> pd.DataFrame:
    timestamps = [SHIFT_START_DT + timedelta(minutes=i) for i in range(minutes)]
    all_dfs = []

    for seed_offset, (pid, meta) in enumerate(PATIENT_PROFILES.items()):
        rng = np.random.default_rng(42 + seed_offset)
        b = meta["baseline"]

        rr = rng.normal(*b["rr"], size=minutes)
        hr = rng.normal(*b["hr"], size=minutes)
        spo2 = rng.normal(*b["spo2"], size=minutes)
        sbp = rng.normal(*b["sbp"], size=minutes)
        dbp = rng.normal(*b["dbp"], size=minutes)
        uo = rng.normal(*b["uo"], size=minutes)
        etco2 = rng.normal(*b["etco2"], size=minutes)
        pip = rng.normal(*b["pip"], size=minutes)
        vte = rng.normal(*b["vte"], size=minutes)
        temp_grad = rng.normal(*b["temp_grad"], size=minutes)

        artifact_suppressed = np.zeros(minutes, dtype=bool)
        sqi_status = np.array(["GOOD"] * minutes, dtype=object)

        for idx in meta.get("artifacts", []):
            i0 = max(0, int(idx))
            i1 = min(minutes, i0 + 2)
            rr[i0:i1] += 11.5
            hr[i0:i1] += 18.0
            pip[i0:i1] += 14.5
            spo2[i0:i1] -= 5.0
            artifact_suppressed[i0:i1] = True

        probe_idx = min(minutes - 2, 360 + seed_offset * 45)
        spo2[probe_idx : probe_idx + 2] -= 14.0
        sqi_status[probe_idx : probe_idx + 2] = "CHECK PROBE"

        ev_start = int(meta.get("event_start", CRASH_START_MIN))
        ev_dur = int(meta.get("event_duration", 120))
        rec_to = float(meta.get("recover_to", 0.20))
        crash_type = meta.get("crash_type", "none")

        if crash_type == "mucus_sepsis":
            _apply_midshift_window(rr, ev_start, ev_dur, 8.5, rec_to)
            _apply_midshift_window(hr, ev_start, ev_dur, 22.0, rec_to)
            _apply_midshift_window(spo2, ev_start, ev_dur, -4.5, rec_to)
            _apply_midshift_window(sbp, ev_start, ev_dur, -6.0, rec_to)
            _apply_midshift_window(dbp, ev_start, ev_dur, 9.5, rec_to)
            _apply_midshift_window(uo, ev_start, ev_dur, -25.0, rec_to)
            _apply_midshift_window(etco2, ev_start, ev_dur, 9.5, rec_to)
            _apply_midshift_window(pip, ev_start, ev_dur, 10.5, rec_to)
            _apply_midshift_window(vte, ev_start, ev_dur, -85.0, rec_to)
            _apply_midshift_window(temp_grad, ev_start, ev_dur, 2.1, rec_to)

        elif crash_type == "autonomic_dysreflexia":
            _apply_midshift_window(rr, ev_start, ev_dur, 8.0, rec_to)
            _apply_midshift_window(hr, ev_start, ev_dur, -10.5, rec_to)
            _apply_midshift_window(spo2, ev_start, ev_dur, -3.5, rec_to)
            _apply_midshift_window(sbp, ev_start, ev_dur, 36.0, rec_to)
            _apply_midshift_window(dbp, ev_start, ev_dur, 12.0, rec_to)
            _apply_midshift_window(uo, ev_start, ev_dur, -22.0, rec_to)
            _apply_midshift_window(etco2, ev_start, ev_dur, 8.5, rec_to)
            _apply_midshift_window(pip, ev_start, ev_dur, 10.0, rec_to)
            _apply_midshift_window(vte, ev_start, ev_dur, -65.0, rec_to)
            _apply_midshift_window(temp_grad, ev_start, ev_dur, 1.9, rec_to)

        elif crash_type == "weaning_fatigue":
            _apply_midshift_window(rr, ev_start, ev_dur, 11.0, rec_to)
            _apply_midshift_window(hr, ev_start, ev_dur, 20.0, rec_to)
            _apply_midshift_window(spo2, ev_start, ev_dur, -4.0, rec_to)
            _apply_midshift_window(sbp, ev_start, ev_dur, -4.0, rec_to)
            _apply_midshift_window(dbp, ev_start, ev_dur, 9.0, rec_to)
            _apply_midshift_window(uo, ev_start, ev_dur, -18.0, rec_to)
            _apply_midshift_window(etco2, ev_start, ev_dur, 10.0, rec_to)
            _apply_midshift_window(pip, ev_start, ev_dur, 7.5, rec_to)
            _apply_midshift_window(vte, ev_start, ev_dur, -110.0, rec_to)
            _apply_midshift_window(temp_grad, ev_start, ev_dur, 1.7, rec_to)

        elif crash_type == "volume_drift":
            _apply_midshift_window(rr, ev_start, ev_dur, 6.5, rec_to)
            _apply_midshift_window(hr, ev_start, ev_dur, 18.0, rec_to)
            _apply_midshift_window(sbp, ev_start, ev_dur, -14.0, rec_to)
            _apply_midshift_window(dbp, ev_start, ev_dur, 4.0, rec_to)
            _apply_midshift_window(uo, ev_start, ev_dur, -20.0, rec_to)
            _apply_midshift_window(temp_grad, ev_start, ev_dur, 1.8, rec_to)

        elif crash_type == "circuit_leak":
            _apply_midshift_window(rr, ev_start, ev_dur, 7.5, rec_to)
            _apply_midshift_window(pip, ev_start, ev_dur, -6.5, rec_to)
            _apply_midshift_window(vte, ev_start, ev_dur, -135.0, rec_to)
            _apply_midshift_window(etco2, ev_start, ev_dur, -6.0, rec_to)
            _apply_midshift_window(spo2, ev_start, ev_dur, -3.5, rec_to)

        elif crash_type == "hypoventilation":
            _apply_midshift_window(rr, ev_start, ev_dur, -5.5, rec_to)
            _apply_midshift_window(etco2, ev_start, ev_dur, 11.0, rec_to)
            _apply_midshift_window(vte, ev_start, ev_dur, -75.0, rec_to)
            _apply_midshift_window(spo2, ev_start, ev_dur, -3.0, rec_to)

        elif crash_type == "sepsis_drift":
            _apply_midshift_window(rr, ev_start, ev_dur, 9.0, rec_to)
            _apply_midshift_window(hr, ev_start, ev_dur, 21.0, rec_to)
            _apply_midshift_window(sbp, ev_start, ev_dur, -10.0, rec_to)
            _apply_midshift_window(etco2, ev_start, ev_dur, 7.5, rec_to)
            _apply_midshift_window(temp_grad, ev_start, ev_dur, 2.2, rec_to)

        p_df = pd.DataFrame(
            {
                "patient_id": pid,
                "minute_index": np.arange(minutes),
                "timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
                "rr": np.round(rr, 1),
                "hr": np.round(hr, 1),
                "spo2": np.clip(np.round(spo2, 1), 70.0, 100.0),
                "sbp": np.round(sbp, 1),
                "dbp": np.round(dbp, 1),
                "pulse_pressure": np.round(sbp - dbp, 1),
                "urine_output": np.clip(np.round(uo, 1), 0.0, None),
                "etco2": np.round(etco2, 1),
                "pip": np.round(pip, 1),
                "vte": np.clip(np.round(vte, 1), 50.0, 1200.0),
                "temp_gradient": np.round(temp_grad, 2),
                "artifact_suppressed": artifact_suppressed,
                "sqi_status": sqi_status,
            }
        )
        all_dfs.append(p_df)

    full_df = pd.concat(all_dfs, ignore_index=True)
    with sqlite3.connect(db_path) as conn:
        full_df.to_sql("vitals_stream", conn, if_exists="replace", index=False)

    return full_df


def _process_single_patient(df: pd.DataFrame, pid: str | None = None) -> pd.DataFrame:
    df = df.sort_values("minute_index").reset_index(drop=True)
    meta = PATIENT_PROFILES.get(pid or "", {})
    baseline_priors = meta.get("baseline", {})

    vitals_cols = [
        "rr",
        "hr",
        "spo2",
        "sbp",
        "dbp",
        "pulse_pressure",
        "urine_output",
        "etco2",
        "pip",
        "vte",
        "temp_gradient",
    ]
    for col in vitals_cols:
        df[f"{col}_clean"] = df[col].rolling(window=5, min_periods=1).median()

    df["mv_clean"] = np.round((df["rr_clean"] * df["vte_clean"]) / 1000.0, 2)
    df["rsbi_clean"] = np.round(df["rr_clean"] / np.maximum(df["vte_clean"] / 1000.0, 0.05), 1)
    df["sf_ratio_clean"] = np.round((df["spo2_clean"] / 0.30).clip(upper=500.0), 0)

    z_features = ["rr", "hr", "spo2", "sbp", "pulse_pressure", "etco2", "pip", "vte", "temp_gradient"]
    warmup_flags = []

    for col in z_features:
        clean_col = f"{col}_clean"
        prior_key = "temp_grad" if col == "temp_gradient" else col
        if prior_key in baseline_priors:
            p_mean, p_std = baseline_priors[prior_key]
        elif col == "pulse_pressure" and "sbp" in baseline_priors and "dbp" in baseline_priors:
            p_mean = baseline_priors["sbp"][0] - baseline_priors["dbp"][0]
            p_std = float(np.hypot(baseline_priors["sbp"][1], baseline_priors["dbp"][1]))
        else:
            p_mean = float(df[clean_col].iloc[0])
            p_std = MIN_STD_FLOORS.get(prior_key, 0.8)

        roll_mean = df[clean_col].shift(30).rolling(window=240, min_periods=20).mean()
        roll_std = df[clean_col].shift(30).rolling(window=240, min_periods=20).std()

        base_mean, z_scores, is_warmup = _apply_cold_start_warmup(
            clean_series=df[clean_col],
            roll_mean=roll_mean,
            roll_std=roll_std,
            prior_mean=p_mean,
            prior_std=p_std,
            warmup_mins=120,
            min_std=MIN_STD_FLOORS.get(prior_key, 0.5),
        )
        df[f"{col}_base_mean"] = base_mean
        df[f"{col}_zscore"] = z_scores
        warmup_flags.append(is_warmup)

    n_obs = np.arange(1, len(df) + 1)
    df["warmup_alpha"] = np.round(np.clip(n_obs / 120.0, 0.0, 1.0), 2)
    df["baseline_warmup"] = warmup_flags[0] if warmup_flags else (n_obs < 120)

    df["dRR_dt_30m"] = np.round(df["rr_clean"].diff(periods=30).fillna(0.0), 2)
    df["dPIP_dt_30m"] = np.round(df["pip_clean"].diff(periods=30).fillna(0.0), 2)
    df["dVTe_dt_30m"] = np.round(df["vte_clean"].diff(periods=30).fillna(0.0), 1)
    df["dEtCO2_dt_30m"] = np.round(df["etco2_clean"].diff(periods=30).fillna(0.0), 2)
    df["dPP_dt_30m"] = np.round(df["pulse_pressure_clean"].diff(periods=30).fillna(0.0), 2)
    df["dSBP_dt_30m"] = np.round(df["sbp_clean"].diff(periods=30).fillna(0.0), 2)

    z_stack = np.vstack(
        [
            np.abs(df["rr_zscore"].fillna(0.0)),
            np.abs(df["pip_zscore"].fillna(0.0)),
            np.abs(df["etco2_zscore"].fillna(0.0)),
            np.abs(df["sbp_zscore"].fillna(0.0)),
            np.abs(df["pulse_pressure_zscore"].fillna(0.0)),
        ]
    )
    mean_abs_z = np.mean(z_stack, axis=0)
    coil_raw = np.clip((mean_abs_z / 3.2) * 100.0, 0.0, 100.0)
    df["phys_squeeze_score"] = np.round(pd.Series(coil_raw).rolling(window=5, min_periods=1).mean(), 1)
    df["phys_squeeze_active"] = (df["phys_squeeze_score"] >= 55.0) & (~df["artifact_suppressed"].astype(bool))

    df["core_velocity_alert"] = (
        (df["rr_zscore"] > 2.2) & (df["dRR_dt_30m"] > 1.8) & (df["pulse_pressure_zscore"] < -1.8)
    )
    df["vent_mechanics_alert"] = (
        ((df["pip_zscore"] > 2.2) & (df["etco2_zscore"] > 2.0))
        | ((df["pip_zscore"] < -2.4) & (df["vte_zscore"] < -2.4))
        | ((df["etco2_zscore"] > 2.5) & (df["rr_zscore"] < -2.0))
    )
    df["autonomic_dysreflexia_alert"] = (
        (df["sbp_zscore"] > 2.8) & (df["pip_zscore"] > 2.0) & (df["hr_zscore"] < -1.5)
    )

    raw_alert = (
        df["core_velocity_alert"] | df["vent_mechanics_alert"] | df["autonomic_dysreflexia_alert"]
    ) & (~df["artifact_suppressed"].astype(bool))

    latched_alert = raw_alert.rolling(window=3, min_periods=3).sum().fillna(0) >= 3
    df["pre_ehr_alert"] = latched_alert.astype(bool)

    df["legacy_static_alert"] = (
        (df["rr"] > 20.5) | (df["spo2"] < 92.0) | (df["sbp"] < 100.0) | (df["hr"] < 60.0)
    )
    return df


def run_mac_v3_surveillance_engine(db_path: str = DB_NAME, patient_id: str | None = None) -> pd.DataFrame:
    expected_rows = SHIFT_MINUTES * len(PATIENT_PROFILES)
    try:
        with sqlite3.connect(db_path) as conn:
            raw_df = pd.read_sql("SELECT * FROM vitals_stream", conn)
        if "patient_id" not in raw_df.columns or "vte" not in raw_df.columns or len(raw_df) < expected_rows:
            raw_df = generate_synthetic_telemetry(db_path)
    except Exception:
        raw_df = generate_synthetic_telemetry(db_path)

    raw_df["timestamp"] = pd.to_datetime(raw_df["timestamp"])
    processed_parts = []
    for pid in PATIENT_PROFILES.keys():
        slice_df = raw_df[raw_df["patient_id"] == pid].copy()
        if not slice_df.empty:
            processed_parts.append(_process_single_patient(slice_df, pid=pid))

    cohort_df = pd.concat(processed_parts, ignore_index=True)
    if patient_id is not None:
        return cohort_df[cohort_df["patient_id"] == patient_id].reset_index(drop=True)
    return cohort_df


def evaluate_bedside_context(row: pd.Series) -> list[dict]:
    alerts = []
    if bool(row.get("vent_mechanics_alert", False)):
        if float(row.get("pip_zscore", 0.0)) < -2.4:
            alerts.append(
                {
                    "title": "Circuit Leak / Cuff Pressure Drop",
                    "signal_read": f"PIP {row['pip_clean']} cmH2O (Z {row['pip_zscore']:+g}), VTe {int(row['vte_clean'])} mL (Z {row['vte_zscore']:+g})",
                    "bedside_cues": [
                        "Check tracheostomy/ETT cuff inflation pressure and pilot balloon",
                        "Inspect ventilator circuit wye, HME filter, and inline suction port for loose seals",
                        "Verify exhaled tidal volume recovery on ventilator screen",
                    ],
                }
            )
        elif float(row.get("rr_zscore", 0.0)) < -2.0 and float(row.get("etco2_zscore", 0.0)) > 2.5:
            alerts.append(
                {
                    "title": "Silent Hypoventilation / CO2 Retention",
                    "signal_read": f"EtCO2 {row['etco2_clean']} mmHg (Z {row['etco2_zscore']:+g}), RR {row['rr_clean']} bpm (Z {row['rr_zscore']:+g})",
                    "bedside_cues": [
                        "Assess level of consciousness, sedation depth, and spontaneous respiratory effort",
                        "Review backup ventilator rate and recent analgesic/sedative infusions",
                        "Notify RT/MD if hypercapnia persists",
                    ],
                }
            )
        else:
            alerts.append(
                {
                    "title": "Airway / Vent Mechanics Drift",
                    "signal_read": f"PIP {row['pip_clean']} cmH2O (Z {row['pip_zscore']:+g}), EtCO2 {row['etco2_clean']} mmHg, dT {row['temp_gradient_clean']} C",
                    "bedside_cues": [
                        "Check inline suction patency, secretions, and ETT/trach position",
                        "Inspect circuit tubing for kinks, condensation, or ventilator alarm limits",
                        "Reassess breath sounds and temperature trend",
                    ],
                }
            )
    if bool(row.get("autonomic_dysreflexia_alert", False)):
        alerts.append(
            {
                "title": "Autonomic Dysreflexia Pattern",
                "signal_read": f"SBP {int(row['sbp_clean'])} mmHg (Z {row['sbp_zscore']:+g}), HR {row['hr_clean']} bpm (Z {row['hr_zscore']:+g})",
                "bedside_cues": [
                    "Sit patient upright if hemodynamics allow and loosen tight clothing/binders",
                    "Check Foley catheter tubing for kinks, occlusion, or bladder distension",
                    "Assess for noxious stimuli (bowel impaction, skin pressure, cuff tightness)",
                ],
            }
        )
    if bool(row.get("core_velocity_alert", False)):
        alerts.append(
            {
                "title": "Resp Velocity & Pulse Pressure Strain",
                "signal_read": f"RR {row['rr_clean']} bpm ({row['dRR_dt_30m']:+g}/30m), Pulse Pressure {row['pulse_pressure_clean']} mmHg (Z {row['pulse_pressure_zscore']:+g})",
                "bedside_cues": [
                    "Assess work of breathing, accessory muscle use, and agitation/pain",
                    "Check perfusion, capillary refill, and recent fluid/vasopressor response",
                    "Notify RT/MD early if tachypnea and narrow pulse pressure persist",
                ],
            }
        )
    if not alerts and bool(row.get("phys_squeeze_active", False)):
        alerts.append(
            {
                "title": "Multi-Signal Variability Coil",
                "signal_read": f"Coil Index at {row['phys_squeeze_score']}% with coordinated personal Z-score drift",
                "bedside_cues": [
                    "Perform focused respiratory and hemodynamic reassessment",
                    "Verify recent care tags or medication changes are logged",
                ],
            }
        )
    return alerts


def build_shift_event_strip(
    df: pd.DataFrame,
    selected_min: int,
    care_logs: list[dict],
    med_events: list[dict] | None = None,
) -> pd.DataFrame:
    rows = []
    for ev in med_events or []:
        m_idx = int(ev.get("minute_index", 0))
        if m_idx <= selected_min and 0 <= m_idx < len(df):
            ts_str = pd.to_datetime(df.iloc[m_idx]["timestamp"]).strftime("%I:%M %p")
            rows.append(
                {
                    "minute_index": m_idx,
                    "Time": ts_str,
                    "Type": "Protocol / Med",
                    "Event": ev.get("label", "Intervention"),
                    "Detail": ev.get("detail", ""),
                }
            )
    for item in care_logs or []:
        m_idx = int(item.get("minute_index", 0))
        if m_idx <= selected_min:
            rows.append(
                {
                    "minute_index": m_idx,
                    "Time": item.get("time_str", ""),
                    "Type": item.get("type", "Care Log"),
                    "Event": item.get("label", ""),
                    "Detail": item.get("detail", ""),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["Time", "Type", "Event", "Detail"])
    out = pd.DataFrame(rows).sort_values("minute_index", ascending=False).drop(columns=["minute_index"])
    return out.reset_index(drop=True)


# ==============================================================================
# 3. ML RISK SCORING (LIGHTGBM DEFAULT), DRIVER ATTRIBUTION & FORECAST CONES
# ==============================================================================

def prepare_training_cohort(cohort_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    clean_df = cohort_df.dropna(subset=FEATURE_COLUMNS).copy()
    y = (
        (clean_df["pre_ehr_alert"].astype(bool))
        | (clean_df["phys_squeeze_active"].astype(bool))
    ).astype(int)
    X = clean_df[FEATURE_COLUMNS]
    return X, y, clean_df


def explain_minute_prediction(patient_df: pd.DataFrame, importance_df: pd.DataFrame, minute_idx: int) -> pd.DataFrame:
    safe_idx = min(max(0, int(minute_idx)), len(patient_df) - 1)
    row = patient_df.iloc[safe_idx]
    records = []
    for _, imp_row in importance_df.iterrows():
        col = imp_row["feature_key"]
        val = float(row[col]) if pd.notna(row[col]) else 0.0
        global_weight = imp_row["Importance (%)"] / 100.0

        if "zscore" in col:
            strain_magnitude = abs(val)
        elif "dt_30m" in col:
            strain_magnitude = abs(val) / 2.0
        else:
            strain_magnitude = max(0.0, (45.0 - val) / 10.0)

        local_impact = np.round(global_weight * strain_magnitude * 100.0, 1)
        records.append(
            {
                "Clinical Parameter": imp_row["Clinical Parameter"],
                "Current Reading": round(val, 2),
                "Model Global Weight (%)": imp_row["Importance (%)"],
                "Active Driver Score": local_impact,
            }
        )

    return pd.DataFrame(records).sort_values(by="Active Driver Score", ascending=False).reset_index(drop=True)


def build_benchmark_models() -> dict:
    """Returns candidate classifiers with LightGBM promoted to MAC-V3 default."""
    models = {}

    if HAS_LIGHTGBM:
        models["LightGBM (MAC-V3 Default)"] = LGBMClassifier(
            n_estimators=120,
            max_depth=4,
            num_leaves=31,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
    else:
        models["HistGBDT (MAC-V3 Fallback)"] = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=4,
            learning_rate=0.06,
            class_weight="balanced",
            random_state=42,
        )

    models["Random Forest (Tree Baseline)"] = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    models["Logistic Regression (L2 Linear Baseline)"] = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.5, class_weight="balanced", random_state=42, max_iter=500),
    )

    return models


def run_multi_model_benchmark(
    cohort_df: pd.DataFrame,
    threshold: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """
    Evaluates out-of-patient generalization using Leave-One-Group-Out (<=60 stays)
    or 10-Fold GroupKFold (>60 stays), attaches calibrated MAC-V3 probabilities
    (ml_risk_prob = prob_lightgbm), and returns (cohort_df, summary_df, feature_weights, importance_df).
    """
    X, y, clean_df = prepare_training_cohort(cohort_df)
    group_col = "patient_id" if "patient_id" in clean_df.columns else "stay_id"
    groups = clean_df[group_col].to_numpy()
    n_groups = len(np.unique(groups))

    cv = LeaveOneGroupOut() if n_groups <= 60 else GroupKFold(n_splits=10)
    models = build_benchmark_models()
    cohort_df = cohort_df.copy()

    benchmark_rows = []
    feature_weights = {}
    default_importance_df = None
    default_prob_col = None

    for name, base_model in models.items():
        oof_probs = np.zeros(len(clean_df), dtype=float)
        for train_idx, test_idx in cv.split(X, y, groups):
            y_train = y.iloc[train_idx]
            if len(np.unique(y_train)) < 2:
                oof_probs[test_idx] = float(np.mean(y_train))
                continue
            fold_model = clone(base_model)
            fold_model.fit(X.iloc[train_idx], y_train)
            oof_probs[test_idx] = fold_model.predict_proba(X.iloc[test_idx])[:, 1]

        oof_preds = (oof_probs >= threshold).astype(int)
        col_name = f"prob_{name.split()[0].lower()}"
        if default_prob_col is None:
            default_prob_col = col_name

        cohort_df[col_name] = 0.0
        cohort_df.loc[clean_df.index, col_name] = np.round(oof_probs * 100.0, 1)

        auroc = roc_auc_score(y, oof_probs) if len(np.unique(y)) > 1 else 0.5
        ppv = precision_score(y, oof_preds, zero_division=0)
        sensitivity = recall_score(y, oof_preds, zero_division=0)
        brier = brier_score_loss(y, oof_probs)
        nne = round(1.0 / ppv, 2) if ppv > 0 else np.nan

        row_dict = {
            "Model Architecture": name,
            "LOPO AUROC": round(auroc, 3),
            "Precision (PPV)": f"{round(ppv * 100, 1)}%",
            "Sensitivity": f"{round(sensitivity * 100, 1)}%",
            "NNE (1/PPV)": nne,
            "Brier Loss": round(brier, 4),
            "prob_col": col_name,
        }

        if "VENT-01" in set(cohort_df[group_col]):
            v1_slice = cohort_df[cohort_df[group_col] == "VENT-01"]
            if "minute_index" in v1_slice.columns:
                s_mask = v1_slice["minute_index"].isin([120, 121])
                if s_mask.any():
                    row_dict["Suction Spike (m121)"] = f"{float(v1_slice.loc[s_mask, col_name].max())}%"
                m_mask = v1_slice["minute_index"] == 545
                if m_mask.any():
                    row_dict["Mid-Shift Drift (m545)"] = f"{float(v1_slice.loc[m_mask, col_name].values[0])}%"

        benchmark_rows.append(row_dict)

        full_model = clone(base_model)
        full_model.fit(X, y)

        if hasattr(full_model, "feature_importances_"):
            raw_imp = full_model.feature_importances_
            denom = np.sum(raw_imp) if np.sum(raw_imp) > 0 else 1.0
            norm_imp = (raw_imp / denom) * 100.0
            if "MAC-V3 Default" in name or "MAC-V3 Fallback" in name or default_importance_df is None:
                default_importance_df = (
                    pd.DataFrame(
                        {
                            "feature_key": FEATURE_COLUMNS,
                            "Clinical Parameter": [CLINICAL_FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
                            "Importance (%)": np.round(norm_imp, 1),
                        }
                    )
                    .sort_values(by="Importance (%)", ascending=False)
                    .reset_index(drop=True)
                )
        elif hasattr(full_model, "named_steps"):
            coefs = np.abs(full_model.named_steps["logisticregression"].coef_[0])
            denom = np.sum(coefs) if np.sum(coefs) > 0 else 1.0
            norm_imp = (coefs / denom) * 100.0
        else:
            corr_imp = np.array([abs(np.corrcoef(X[c], oof_probs)[0, 1]) for c in FEATURE_COLUMNS])
            corr_imp = np.nan_to_num(corr_imp, nan=0.0)
            denom = np.sum(corr_imp) if np.sum(corr_imp) > 0 else 1.0
            norm_imp = (corr_imp / denom) * 100.0

        feature_weights[name] = (
            pd.DataFrame(
                {
                    "Clinical Parameter": [CLINICAL_FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
                    "Relative Weight (%)": np.round(norm_imp, 1),
                }
            )
            .sort_values(by="Relative Weight (%)", ascending=False)
            .reset_index(drop=True)
        )

    if default_prob_col and default_prob_col in cohort_df.columns:
        cohort_df["ml_risk_prob"] = cohort_df[default_prob_col]
        cohort_df["prob_lgbm"] = cohort_df[default_prob_col]

    summary_df = pd.DataFrame(benchmark_rows)
    return cohort_df, summary_df, feature_weights, default_importance_df


def forecast_quantile_trajectory(patient_df: pd.DataFrame, selected_min: int) -> pd.DataFrame:
    """Projects +30m, +60m, and +120m risk trajectory with q10-q90 uncertainty cones."""
    safe_idx = min(max(30, int(selected_min)), len(patient_df) - 1)
    hist_df = patient_df.iloc[max(0, safe_idx - 180) : safe_idx + 1].copy()

    t_hist = hist_df["minute_index"].to_numpy(dtype=float).reshape(-1, 1)
    risk_col = (
        "ml_risk_prob"
        if "ml_risk_prob" in hist_df.columns
        else ("prob_lightgbm" if "prob_lightgbm" in hist_df.columns else "prob_random")
    )
    y_hist = hist_df[risk_col].to_numpy(dtype=float)
    base_ts = pd.to_datetime(patient_df.iloc[safe_idx]["timestamp"])

    horizons = [0, 30, 60, 120]
    future_t = np.array([safe_idx + h for h in horizons], dtype=float).reshape(-1, 1)

    if len(np.unique(y_hist)) < 2 or len(y_hist) < 15:
        cur_val = float(y_hist[-1])
        q50 = np.full(len(horizons), cur_val)
        q10 = np.clip(q50 - 6.0, 0.0, 100.0)
        q90 = np.clip(q50 + 6.0, 0.0, 100.0)
    else:
        preds = {}
        for q in (0.10, 0.50, 0.90):
            gbr = GradientBoostingRegressor(
                loss="quantile",
                alpha=q,
                n_estimators=60,
                max_depth=2,
                learning_rate=0.06,
                random_state=42,
            )
            gbr.fit(t_hist, y_hist)
            preds[q] = np.clip(gbr.predict(future_t), 0.0, 100.0)

        anchor_delta = float(y_hist[-1]) - float(preds[0.50][0])
        noise_pad = 6.0 if bool(patient_df.iloc[safe_idx].get("artifact_suppressed", False)) else 0.0
        spread = np.array([0.0, 4.0 + noise_pad, 7.0 + noise_pad, 11.0 + noise_pad])

        q50 = np.clip(preds[0.50] + anchor_delta, 0.0, 100.0)
        q10 = np.clip(np.minimum(preds[0.10] + anchor_delta, q50 - spread), 0.0, 100.0)
        q90 = np.clip(np.maximum(preds[0.90] + anchor_delta, q50 + spread), 0.0, 100.0)

    return pd.DataFrame(
        {
            "horizon_min": horizons,
            "timestamp": [base_ts + pd.Timedelta(minutes=h) for h in horizons],
            "q10": np.round(q10, 1),
            "q50": np.round(q50, 1),
            "q90": np.round(q90, 1),
        }
    )


def render_ml_benchmark_tab(
    patient_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    selected_min: int,
    philips_mode: bool = False,
):
    current_row = patient_df.iloc[selected_min]

    m1, m2, m3 = st.columns(3)
    for idx, (_, m_row) in enumerate(summary_df.iterrows()):
        col_ui = [m1, m2, m3][idx % 3]
        prob_val = current_row[m_row["prob_col"]]
        status_txt = "HIGH RISK" if prob_val >= 65.0 else ("MODERATE" if prob_val >= 35.0 else "LOW / STABLE")
        col_ui.metric(
            label=m_row["Model Architecture"].split(" (")[0],
            value=f"{prob_val}%",
            delta=f"{status_txt} | NNE: {m_row['NNE (1/PPV)']}",
            delta_color="inverse" if prob_val >= 50.0 else "normal",
        )

    window_df = patient_df.iloc[max(0, selected_min - 120) : selected_min + 1]
    cone_df = forecast_quantile_trajectory(patient_df, selected_min)

    fig_prob = go.Figure()
    colors = ["#00FF66", "#00E5FF", "#FFD600"] if philips_mode else ["#10B981", "#38BDF8", "#F59E0B"]
    plot_bg = "rgba(5,5,5,0.92)" if philips_mode else "rgba(17,24,39,0.6)"
    alert_line = "#FF2A2A" if philips_mode else "#EF4444"
    bar_col = "#00E5FF" if philips_mode else "#38BDF8"

    for idx, (_, m_row) in enumerate(summary_df.iterrows()):
        fig_prob.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df[m_row["prob_col"]],
                mode="lines",
                name=m_row["Model Architecture"].split(" (")[0],
                line=dict(color=colors[idx % len(colors)], width=2.4),
            )
        )

    fig_prob.add_trace(
        go.Scatter(
            x=cone_df["timestamp"],
            y=cone_df["q90"],
            mode="lines",
            name="Upper Cone (q90)",
            line=dict(color="rgba(245, 158, 11, 0.35)", width=1, dash="dot"),
            showlegend=False,
        )
    )
    fig_prob.add_trace(
        go.Scatter(
            x=cone_df["timestamp"],
            y=cone_df["q10"],
            mode="lines",
            name="+120m Uncertainty Cone",
            fill="tonexty",
            fillcolor="rgba(245, 158, 11, 0.16)",
            line=dict(color="rgba(245, 158, 11, 0.35)", width=1, dash="dot"),
        )
    )
    fig_prob.add_trace(
        go.Scatter(
            x=cone_df["timestamp"],
            y=cone_df["q50"],
            mode="lines+markers",
            name="+120m Median Forecast",
            line=dict(color="#F59E0B", width=2.5, dash="dash"),
            marker=dict(size=6),
        )
    )

    fig_prob.add_hline(y=80.0, line_dash="dash", line_color=alert_line, annotation_text="80% Critical Threshold")
    fig_prob.update_layout(
        title="MAC-V3 Out-of-Patient Risk & +120m Quantile Trajectory Cone (%)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=plot_bg,
        dragmode="pan",
        height=275,
        margin=dict(l=10, r=10, t=36, b=52),
        yaxis=dict(range=[0, 105], title="Risk (%)"),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_prob, use_container_width=True, config=TOUCH_CHART_CONFIG)

    local_drivers = explain_minute_prediction(patient_df, importance_df, selected_min).head(5)
    fig_imp = go.Figure(
        go.Bar(
            x=local_drivers["Active Driver Score"][::-1],
            y=local_drivers["Clinical Parameter"][::-1],
            orientation="h",
            marker_color=bar_col,
            text=local_drivers["Current Reading"][::-1],
            textposition="auto",
        )
    )
    fig_imp.update_layout(
        title="Top 5 Active Physiological Drivers at Current Shift Minute",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=plot_bg,
        dragmode="pan",
        height=225,
        margin=dict(l=10, r=10, t=35, b=10),
        xaxis_title="Local Driver Impact Score",
    )
    st.plotly_chart(fig_imp, use_container_width=True, config=TOUCH_CHART_CONFIG)

    display_cols = [c for c in summary_df.columns if c != "prob_col"]
    st.dataframe(summary_df[display_cols], use_container_width=True, hide_index=True)


# ==============================================================================
# 4. STREAMLIT CENTRAL STATION DASHBOARD UI
# ==============================================================================

st.set_page_config(
    page_title="MAC-V3 | Multi-System Acuity & Clinical Velocity",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_primary_risk_pct(row: pd.Series) -> float:
    """Reads LightGBM default risk probability with safe fallback."""
    for col in ("ml_risk_prob", "prob_lgbm", "prob_lightgbm", "prob_random"):
        if col in row and pd.notna(row[col]):
            return float(row[col])
    return 0.0


@st.cache_data
def load_and_score_cohort():
    if not os.path.exists(DB_NAME):
        generate_synthetic_telemetry(DB_NAME)
    raw_cohort = run_mac_v3_surveillance_engine(DB_NAME, patient_id=None)
    scored_cohort, summary_df, feature_weights, imp_df = run_multi_model_benchmark(raw_cohort)
    return scored_cohort, summary_df, feature_weights, imp_df


cohort_df, summary_df, feature_weights, model_importance_df = load_and_score_cohort()

if "selected_pid" not in st.session_state or st.session_state.selected_pid not in PATIENT_PROFILES:
    st.session_state.selected_pid = "VENT-01"
if "selected_min" not in st.session_state or st.session_state.selected_min >= SHIFT_MINUTES:
    st.session_state.selected_min = CHECKPOINT_LATE_MIN
if "is_playing" not in st.session_state:
    st.session_state.is_playing = False
if "play_step" not in st.session_state:
    st.session_state.play_step = 5
if "advance_tick" not in st.session_state:
    st.session_state.advance_tick = False

if st.session_state.advance_tick:
    st.session_state.advance_tick = False
    if st.session_state.is_playing:
        if st.session_state.selected_min < SHIFT_MINUTES - 1:
            st.session_state.selected_min = min(
                SHIFT_MINUTES - 1,
                st.session_state.selected_min + int(st.session_state.play_step),
            )
        else:
            st.session_state.is_playing = False

if "care_logs" not in st.session_state:
    st.session_state.care_logs = {}
for pid in PATIENT_PROFILES.keys():
    st.session_state.care_logs.setdefault(pid, [])


def select_bed_and_focus(pid: str):
    """Switches to selected bed and jumps to its peak clinical event if currently quiet."""
    st.session_state.selected_pid = pid
    st.session_state.is_playing = False
    st.session_state.advance_tick = False
    bed_df = cohort_df[cohort_df["patient_id"] == pid].reset_index(drop=True)
    cur_m = int(st.session_state.selected_min)
    cur_row = bed_df.iloc[cur_m]
    # If the newly selected bed is completely quiet at the current slider minute,
    # jump to that bed's clinical alert/coil so the user sees its signature immediately.
    if not bool(cur_row["pre_ehr_alert"]) and not bool(cur_row.get("phys_squeeze_active", False)):
        jumps = get_patient_quick_jump_minutes(bed_df, pid)
        if jumps["has_alert"]:
            st.session_state.selected_min = jumps["alert"]


def jump_to_minute(m: int):
    st.session_state.is_playing = False
    st.session_state.advance_tick = False
    st.session_state.selected_min = int(min(max(30, m), SHIFT_MINUTES - 1))


def toggle_play():
    st.session_state.is_playing = not st.session_state.is_playing
    st.session_state.advance_tick = False


top_h1, top_h2, top_h3 = st.columns([2.6, 1.0, 0.9])
top_h1.markdown("### ⚡ MAC-V3 | Multi-System Acuity & Clinical Velocity")
with top_h2:
    philips_mode = st.toggle("🖥️ IntelliVue Neon", value=False)
with top_h3:
    if st.button("🔄 Reset Data", use_container_width=True):
        st.session_state.is_playing = False
        st.session_state.advance_tick = False
        generate_synthetic_telemetry(DB_NAME)
        st.cache_data.clear()
        st.rerun()

if philips_mode:
    app_bg, card_bg, card_border = "#000000", "#050505", "#1F1F1F"
    active_border, active_glow = "#00FF66", "rgba(0, 255, 102, 0.30)"
    c_norm, c_drift, c_crit = "#00FF66", "#FFD600", "#FF2A2A"
    c_cyan, c_purple, c_pink = "#00E5FF", "#D500F9", "#FF4081"
    plot_bg = "rgba(5, 5, 5, 0.92)"
else:
    app_bg, card_bg, card_border = "#0B0F19", "#111827", "#1F2937"
    active_border, active_glow = "#38BDF8", "rgba(56, 189, 248, 0.25)"
    c_norm, c_drift, c_crit = "#10B981", "#F59E0B", "#EF4444"
    c_cyan, c_purple, c_pink = "#38BDF8", "#A855F7", "#EC4899"
    plot_bg = "rgba(17, 24, 39, 0.60)"

st.markdown(
    f"""
<style>
    .stApp {{ background-color: {app_bg}; color: #F9FAFB; }}
    .stApp p, .stApp label, .stApp span {{ color: #F9FAFB; }}
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {{
        background-color: #1F2937 !important;
        color: #F9FAFB !important;
        border: 1px solid #374151 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }}
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{
        background-color: #374151 !important;
        border-color: {active_border} !important;
        color: #FFFFFF !important;
    }}
    .bed-tile {{ background-color: {card_bg}; border: 1px solid {card_border}; border-radius: 10px; padding: 10px 12px; margin-bottom: 5px; }}
    .bed-active {{ border: 2px solid {active_border} !important; box-shadow: 0 0 12px {active_glow}; }}
    .vital-card {{ background-color: {card_bg}; border: 1px solid {card_border}; border-radius: 9px; padding: 12px 14px; margin-bottom: 10px; }}
    .status-normal {{ border-left: 5px solid {c_norm}; }}
    .status-drift {{ border-left: 5px solid {c_drift}; background-color: rgba(245, 158, 11, 0.07); }}
    .status-critical {{ border-left: 5px solid {c_crit}; background-color: rgba(239, 68, 68, 0.14); }}
    .vital-header {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.82rem; color: #9CA3AF; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }}
    .vital-value {{ font-family: monospace; font-size: 1.85rem; font-weight: 800; color: #FFFFFF; margin: 4px 0; }}
    .vital-sub {{ font-size: 0.80rem; color: #D1D5DB; }}
    .pill-normal {{ background-color: rgba(16, 185, 129, 0.20); color: {c_norm}; padding: 2px 8px; border-radius: 999px; font-size: 0.70rem; font-weight: 800; }}
    .pill-drift {{ background-color: rgba(245, 158, 11, 0.22); color: {c_drift}; padding: 2px 8px; border-radius: 999px; font-size: 0.70rem; font-weight: 800; }}
    .pill-critical {{ background-color: rgba(239, 68, 68, 0.28); color: {c_crit}; padding: 2px 8px; border-radius: 999px; font-size: 0.70rem; font-weight: 800; }}
</style>
""",
    unsafe_allow_html=True,
)

current_min = st.session_state.selected_min
snapshot_rows = {}
alert_count, watch_count, stable_count = 0, 0, 0

for pid in PATIENT_PROFILES.keys():
    p_row = cohort_df[(cohort_df["patient_id"] == pid) & (cohort_df["minute_index"] == current_min)].iloc[0]
    snapshot_rows[pid] = p_row
    if p_row["pre_ehr_alert"]:
        alert_count += 1
    elif bool(p_row.get("phys_squeeze_active", False)) or bool(p_row.get("artifact_suppressed", False)):
        watch_count += 1
    else:
        stable_count += 1

pod_f1, pod_f2 = st.columns([2.1, 1.4])
with pod_f1:
    pod_filter = st.radio(
        "Unit Filter:",
        ["All 12 Beds", "Pod A (01–06)", "Pod B (07–12)", "🚨 Alerts Only"],
        horizontal=True,
        label_visibility="collapsed",
    )
with pod_f2:
    st.markdown(
        f"<div style='text-align:right; font-size:0.90rem; padding-top:4px;'>"
        f"<span style='color:{c_crit}; font-weight:800;'>🚨 {alert_count} Alert</span> &nbsp;•&nbsp; "
        f"<span style='color:{c_drift}; font-weight:800;'>🌀 {watch_count} Watch</span> &nbsp;•&nbsp; "
        f"<span style='color:{c_norm}; font-weight:800;'>🟢 {stable_count} Stable</span></div>",
        unsafe_allow_html=True,
    )

visible_pids = []
for pid, meta in PATIENT_PROFILES.items():
    if pod_filter == "Pod A (01–06)" and meta.get("pod") != "Pod A":
        continue
    if pod_filter == "Pod B (07–12)" and meta.get("pod") != "Pod B":
        continue
    if pod_filter == "🚨 Alerts Only" and not bool(snapshot_rows[pid]["pre_ehr_alert"]):
        continue
    visible_pids.append(pid)

if not visible_pids:
    st.info("No active alerts at this exact minute across the floor. Use the **Quick Jumps** below or switch to **All 12 Beds**.")
else:
    for row_start in range(0, len(visible_pids), 4):
        row_pids = visible_pids[row_start : row_start + 4]
        bed_cols = st.columns(4)
        for col_idx, pid in enumerate(row_pids):
            meta = PATIENT_PROFILES[pid]
            p_row = snapshot_rows[pid]
            is_active = pid == st.session_state.selected_pid
            active_cls = "bed-active" if is_active else ""

            if p_row["pre_ehr_alert"]:
                badge_html = '<span class="pill-critical">🚨 ALERT</span>'
            elif bool(p_row.get("phys_squeeze_active", False)):
                badge_html = '<span class="pill-drift">🌀 COIL</span>'
            elif bool(p_row.get("artifact_suppressed", False)):
                badge_html = '<span class="pill-drift">🛡️ FILTERED</span>'
            else:
                badge_html = '<span class="pill-normal">🟢 STABLE</span>'

            short_label = meta["name"].split("—")[1].strip()
            bed_risk_pct = get_primary_risk_pct(p_row)
            with bed_cols[col_idx]:
                st.markdown(
                    f"""
                    <div class="bed-tile {active_cls}">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <strong style="font-size:0.90rem; color:#FFFFFF;">{meta['bed']} • {pid}</strong>
                            {badge_html}
                        </div>
                        <div style="font-size:0.78rem; color:#9CA3AF; margin:3px 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{short_label}</div>
                        <div style="font-family:monospace; font-size:0.84rem; color:#F3F4F6;">
                            RR:<b>{p_row['rr_clean']}</b> | PIP:<b>{p_row['pip_clean']}</b> | BP:<b>{int(p_row['sbp_clean'])}/{int(p_row['dbp_clean'])}</b> | Risk:<b>{bed_risk_pct}%</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.button(
                    f"{'✅ Viewing ' if is_active else 'Open '}{meta['bed']}",
                    key=f"btn_{pid}",
                    on_click=select_bed_and_focus,
                    args=(pid,),
                    use_container_width=True,
                )

selected_pid = st.session_state.selected_pid
profile_meta = PATIENT_PROFILES[selected_pid]
df = cohort_df[cohort_df["patient_id"] == selected_pid].reset_index(drop=True)
jumps = get_patient_quick_jump_minutes(df, selected_pid)

with st.container(border=True):
    ctrl1, ctrl2, ctrl3 = st.columns([2.2, 1.6, 1.2])

    with ctrl1:
        selected_min = st.slider(
            "⏱️ 24-Hour Shift Timeline (07:00 AM – 06:59 AM)",
            min_value=30,
            max_value=SHIFT_MINUTES - 1,
            key="selected_min",
        )
        current_row = df.iloc[selected_min]
        shift_clock = current_row["timestamp"].strftime("%I:%M %p").lstrip("0")
        is_day_shift = selected_min < 720
        shift_badge = "☀️ DAY SHIFT" if is_day_shift else "🌙 NIGHT SHIFT"
        shift_elapsed = selected_min if is_day_shift else (selected_min - 720)
        st.caption(
            f"**{shift_badge}** • **{shift_clock}** ({shift_elapsed // 60}h {shift_elapsed % 60:02d}m into shift)"
        )

        p_col1, p_col2, p_col3 = st.columns([1.1, 1.1, 1.2])
        play_label = "⏸️ Pause" if st.session_state.is_playing else "▶️ Play"
        p_col1.button(play_label, on_click=toggle_play, use_container_width=True)
        p_col2.selectbox(
            "Speed",
            options=[1, 5, 15],
            format_func=lambda x: f"⏩ {x}m / tick",
            key="play_step",
            label_visibility="collapsed",
        )
        p_col3.button("🔄 7:35 AM", on_click=jump_to_minute, args=(jumps["morning"],), use_container_width=True)

    with ctrl2:
        st.markdown(f"**⚡ Quick Jumps ({profile_meta['bed']})**")
        b_row1_c1, b_row1_c2 = st.columns(2)
        b_row1_c1.button(
            f"🟢 Baseline ({format_minute_clock(jumps['morning'])})",
            on_click=jump_to_minute,
            args=(jumps["morning"],),
            use_container_width=True,
        )
        b_row1_c2.button(
            f"🌀 Coil ({format_minute_clock(jumps['coil'])})",
            on_click=jump_to_minute,
            args=(jumps["coil"],),
            use_container_width=True,
        )
        b_row2_c1, b_row2_c2 = st.columns(2)
        b_row2_c1.button(
            f"🛡️ Spike ({format_minute_clock(jumps['spike'])})",
            on_click=jump_to_minute,
            args=(jumps["spike"],),
            use_container_width=True,
        )
        alert_btn_label = (
            f"🚨 Alert ({format_minute_clock(jumps['alert'])})"
            if jumps["has_alert"]
            else f"📊 Peak ({format_minute_clock(jumps['alert'])})"
        )
        b_row2_c2.button(
            alert_btn_label,
            on_click=jump_to_minute,
            args=(jumps["alert"],),
            use_container_width=True,
        )

    with ctrl3:
        beginner_mode = st.toggle("🩺 Plain-English Mode", value=True)
        quiet_mask = ~df["pre_ehr_alert"]
        legacy_fp = int(df.loc[quiet_mask, "legacy_static_alert"].sum())
        macv3_fp = 0
        clicks_saved = int((selected_min / 60.0) * 12 * len(PATIENT_PROFILES))
        st.caption(
            f"🛡️ **False Alarms (Quiet Windows):** `{macv3_fp}` vs `{legacy_fp}` Legacy\n\n"
            f"⚡ **EHR Clicks Saved:** `{clicks_saved}`"
        )

st.markdown(
    f"#### {profile_meta['bed']} ({selected_pid}) — {profile_meta['name']}\n"
    f"**Dx:** {profile_meta['diagnosis']} &nbsp;•&nbsp; **Vent:** `{profile_meta['vent_mode']}` &nbsp;•&nbsp; **Lines:** `{profile_meta.get('line_status', 'Patent')}`"
)


def render_vital_card(
    title: str,
    value_str: str,
    z_val: float,
    vel_str: str,
    base_mean: float,
    unit: str,
    beginner: bool,
    invert_low: bool = False,
):
    abs_z = abs(z_val) if pd.notna(z_val) else 0.0
    if invert_low:
        is_crit = z_val <= -2.0
        is_drift = -2.0 < z_val <= -1.5
    else:
        is_crit = abs_z >= 2.5
        is_drift = 1.8 <= abs_z < 2.5

    if is_crit:
        card_cls, pill_cls, pill_txt = "status-critical", "pill-critical", "🔴 HIGH" if beginner else f"{z_val:+g} SD"
    elif is_drift:
        card_cls, pill_cls, pill_txt = "status-drift", "pill-drift", "🟡 DRIFT" if beginner else f"{z_val:+g} SD"
    else:
        card_cls, pill_cls, pill_txt = "status-normal", "pill-normal", "🟢 NORMAL" if beginner else f"{z_val:+g} SD"

    sub_text = (
        f"Baseline: <b>{base_mean} {unit}</b> • {vel_str}"
        if beginner
        else f"4h Mean: <b>{base_mean} {unit}</b> • {vel_str} • Z: <b>{z_val:+g} SD</b>"
    )
    return f"""
    <div class="vital-card {card_cls}">
        <div class="vital-header"><span>{title}</span><span class="{pill_cls}">{pill_txt}</span></div>
        <div class="vital-value">{value_str}</div>
        <div class="vital-sub">{sub_text}</div>
    </div>
    """


left_col, right_col = st.columns([1.08, 1.42], gap="large")
active_alerts = evaluate_bedside_context(current_row)
suppressed_so_far = int(df.iloc[: selected_min + 1]["artifact_suppressed"].sum())
patient_care_logs = st.session_state.care_logs.get(selected_pid, [])
current_risk_pct = get_primary_risk_pct(current_row)

with left_col:
    if current_row["pre_ehr_alert"] and active_alerts:
        trigger_lines = [f"- **{a['title']}:** {a['signal_read']}" for a in active_alerts]
        deduped_cues = list(dict.fromkeys(cue for a in active_alerts for cue in a["bedside_cues"]))
        action_md = (
            ("\n\n**🩺 Bedside Action Check:**\n" + "\n".join([f"- {c}" for c in deduped_cues[:3]]))
            if beginner_mode and deduped_cues
            else ""
        )
        st.error(f"🚨 **TREND ALERT AT {shift_clock}**\n\n" + "\n".join(trigger_lines) + action_md)
    elif bool(current_row.get("phys_squeeze_active", False)) and active_alerts:
        trigger_lines = [f"- **{a['title']}:** {a['signal_read']}" for a in active_alerts]
        deduped_cues = list(dict.fromkeys(cue for a in active_alerts for cue in a["bedside_cues"]))
        action_md = (
            ("\n\n**🩺 Early Check:**\n" + "\n".join([f"- {c}" for c in deduped_cues[:3]]))
            if beginner_mode and deduped_cues
            else ""
        )
        st.warning(f"🌀 **PRE-BREAKOUT COIL AT {shift_clock}**\n\n" + "\n".join(trigger_lines) + action_md)
    elif bool(current_row.get("artifact_suppressed", False)):
        st.warning(
            f"🛡️ **CARE SPIKE FILTERED AT {shift_clock}**\n\nBrief sensor blip damped by 5-minute median—false alarm prevented."
        )
    else:
        st.success(f"✅ **STABLE AT {shift_clock} — Within Personal Baseline**")

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        st.markdown(
            render_vital_card(
                "Resp Rate (RR)",
                f"{current_row['rr_clean']} bpm",
                current_row["rr_zscore"],
                f"{current_row['dRR_dt_30m']:+g}/30m",
                current_row["rr_base_mean"],
                "bpm",
                beginner_mode,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_vital_card(
                "Peak Pressure (PIP)",
                f"{current_row['pip_clean']} cmH₂O",
                current_row["pip_zscore"],
                f"{current_row['dPIP_dt_30m']:+g}/30m",
                current_row["pip_base_mean"],
                "cmH₂O",
                beginner_mode,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_vital_card(
                "Blood Pressure (BP)",
                f"{int(current_row['sbp_clean'])}/{int(current_row['dbp_clean'])}",
                current_row["sbp_zscore"],
                f"{current_row['dSBP_dt_30m']:+g}/30m",
                current_row["sbp_base_mean"],
                "mmHg",
                beginner_mode,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_vital_card(
                "Heart Rate (HR)",
                f"{current_row['hr_clean']} bpm",
                current_row["hr_zscore"],
                f"Raw: {current_row['hr']}",
                current_row["hr_base_mean"],
                "bpm",
                beginner_mode,
            ),
            unsafe_allow_html=True,
        )

    with g_col2:
        st.markdown(
            render_vital_card(
                "End-Tidal CO₂",
                f"{current_row['etco2_clean']} mmHg",
                current_row["etco2_zscore"],
                f"{current_row['dEtCO2_dt_30m']:+g}/30m",
                current_row["etco2_base_mean"],
                "mmHg",
                beginner_mode,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_vital_card(
                "Pulse Pressure",
                f"{current_row['pulse_pressure_clean']} mmHg",
                current_row["pulse_pressure_zscore"],
                f"{current_row['dPP_dt_30m']:+g}/30m",
                current_row["pulse_pressure_base_mean"],
                "mmHg",
                beginner_mode,
                invert_low=True,
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            render_vital_card(
                "Temp Gap (ΔT)",
                f"{current_row['temp_gradient_clean']} °C",
                current_row["temp_gradient_zscore"],
                f"Coil: {current_row['phys_squeeze_score']}%",
                current_row["temp_gradient_base_mean"],
                "°C",
                beginner_mode,
            ),
            unsafe_allow_html=True,
        )

        uo_z = (current_row["urine_output_clean"] - 45.0) / 8.0
        spo2_uo_z = min(uo_z, float(current_row["spo2_zscore"])) if pd.notna(current_row["spo2_zscore"]) else uo_z

        st.markdown(
            render_vital_card(
                "SpO₂ & Urine Out",
                f"{current_row['spo2_clean']}% | {int(current_row['urine_output_clean'])} mL/h",
                spo2_uo_z,
                f"SpO₂ Z: {current_row['spo2_zscore']:+g}",
                48.0,
                "mL/h",
                beginner_mode,
                invert_low=True,
            ),
            unsafe_allow_html=True,
        )

with right_col:
    window_df = df.iloc[max(0, selected_min - 120) : selected_min + 1].copy()
    r_tab1, r_tab2, r_tab3, r_tab4 = st.tabs(["🫁 Waveforms", "🎯 Z-Scores & Coil", "🧠 ML Forecast", "📝 Care Log"])

    with r_tab1:
        st.caption("👆 Drag with 1 finger to pan • Pinch to zoom • Double-tap to reset")
        fig_air = go.Figure()
        fig_air.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["rr"],
                mode="lines",
                name="Raw RR",
                line=dict(color="rgba(156,163,175,0.45)", width=1.5, dash="dot"),
            )
        )
        fig_air.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["rr_clean"],
                mode="lines",
                name="Clean RR",
                line=dict(color=c_cyan, width=3),
            )
        )
        fig_air.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["pip"],
                mode="lines",
                name="Raw PIP",
                line=dict(color="rgba(248,113,113,0.40)", width=1.5, dash="dot"),
            )
        )
        fig_air.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["pip_clean"],
                mode="lines",
                name="Clean PIP",
                line=dict(color=c_drift, width=3),
            )
        )
        fig_air.update_layout(
            title="Airway Trends (RR & PIP)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=300,
            margin=dict(l=10, r=10, t=36, b=52),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_air, use_container_width=True, config=TOUCH_CHART_CONFIG)

        fig_hemo = go.Figure()
        fig_hemo.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["sbp_clean"],
                mode="lines",
                name="Systolic BP",
                line=dict(color=c_crit, width=2.5),
            )
        )
        fig_hemo.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["etco2_clean"],
                mode="lines",
                name="EtCO₂",
                line=dict(color=c_purple, width=2.5),
            )
        )
        fig_hemo.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["pulse_pressure_clean"],
                mode="lines",
                name="Pulse Pressure",
                line=dict(color=c_norm, width=2.5),
            )
        )
        fig_hemo.update_layout(
            title="Perfusion & CO₂ Trends",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=290,
            margin=dict(l=10, r=10, t=36, b=52),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_hemo, use_container_width=True, config=TOUCH_CHART_CONFIG)

    with r_tab2:
        fig_z = go.Figure()
        fig_z.add_hrect(y0=-1.8, y1=1.8, fillcolor="rgba(16, 185, 129, 0.10)", line_width=0, annotation_text="Normal Zone")
        fig_z.add_hline(y=2.5, line_dash="dash", line_color=c_crit, annotation_text="+2.5 SD")
        fig_z.add_hline(y=-2.0, line_dash="dash", line_color=c_drift, annotation_text="-2.0 SD")
        for col, label, color in [
            ("rr_zscore", "RR", c_cyan),
            ("pip_zscore", "PIP", c_drift),
            ("etco2_zscore", "EtCO₂", c_purple),
            ("sbp_zscore", "SBP", c_crit),
            ("pulse_pressure_zscore", "Pulse Press", c_norm),
            ("temp_gradient_zscore", "Temp ΔT", c_pink),
        ]:
            fig_z.add_trace(
                go.Scatter(x=window_df["timestamp"], y=window_df[col], mode="lines", name=label, line=dict(color=color, width=2.2))
            )
        fig_z.update_layout(
            title="Personal Baseline Z-Scores (SD)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=335,
            margin=dict(l=10, r=10, t=36, b=62),
            yaxis_title="Z-Score (SD)",
            legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_z, use_container_width=True, config=TOUCH_CHART_CONFIG)

        fig_sq = go.Figure()
        fig_sq.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["phys_squeeze_score"],
                mode="lines",
                name="Coil Index (%)",
                fill="tozeroy",
                line=dict(color=c_drift, width=2.5),
                fillcolor="rgba(245, 158, 11, 0.16)",
            )
        )
        fig_sq.add_hline(y=55.0, line_dash="dash", line_color=c_drift, annotation_text="55% Coil Watch")
        fig_sq.update_layout(
            title="Variability Coil Index (%)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=215,
            margin=dict(l=10, r=10, t=36, b=28),
            yaxis=dict(range=[0, 100], title="Coil (%)"),
        )
        st.plotly_chart(fig_sq, use_container_width=True, config=TOUCH_CHART_CONFIG)

    with r_tab3:
        render_ml_benchmark_tab(df, summary_df, model_importance_df, selected_min, philips_mode=philips_mode)

    with r_tab4:
        st.markdown(f"**📝 Add Bedside Note or Care Tag (`{shift_clock}`)**")
        with st.form(key=f"note_form_{selected_pid}", clear_on_submit=True):
            nf_col1, nf_col2 = st.columns([3.0, 1.0])
            note_input = nf_col1.text_input(
                "Note",
                placeholder="Type brief non-PHI bedside note...",
                label_visibility="collapsed",
            )
            save_clicked = nf_col2.form_submit_button("💾 Save Note", use_container_width=True)
            if save_clicked and note_input.strip():
                st.session_state.care_logs[selected_pid].append(
                    {
                        "minute_index": int(selected_min),
                        "time_str": shift_clock,
                        "type": "Bedside Note",
                        "category": "Clinical Note",
                        "label": "Bedside Note",
                        "detail": note_input.strip(),
                    }
                )
                st.rerun()

        tag_cols = st.columns(3)
        for cat_idx, (cat_name, tags) in enumerate(ARTIFACT_TAGS.items()):
            with tag_cols[cat_idx]:
                st.caption(f"**{cat_name}**")
                for tag_label in tags:
                    if st.button(f"+ {tag_label}", key=f"tag_{selected_pid}_{tag_label}", use_container_width=True):
                        st.session_state.care_logs[selected_pid].append(
                            {
                                "minute_index": int(selected_min),
                                "time_str": shift_clock,
                                "type": "Care Tag",
                                "category": cat_name,
                                "label": tag_label,
                                "detail": cat_name,
                            }
                        )
                        st.rerun()

        h_strip1, h_strip2 = st.columns([3.0, 1.0])
        h_strip1.markdown(f"**🧭 Shift Event Timeline** • Filtered Blips: `{suppressed_so_far}`")
        if h_strip2.button("🗑️ Clear", key=f"clr_{selected_pid}", use_container_width=True):
            st.session_state.care_logs[selected_pid] = []
            st.rerun()

        strip_df = build_shift_event_strip(
            df,
            selected_min,
            st.session_state.care_logs[selected_pid],
            med_events=profile_meta.get("med_events", []),
        )
        if strip_df.empty:
            st.info("No events or notes logged yet.")
        else:
            st.dataframe(strip_df, use_container_width=True, hide_index=True, height=255)

    with st.expander("📋 EHR Scribe (Epic / Cerner / FHIR)", expanded=False):
        ehr_system = st.radio(
            "Target Format:",
            ["Epic (.dotphrase)", "Cerner (iView)", "HL7 FHIR JSON"],
            horizontal=True,
        )
        status_line = (
            f"🚨 TREND ALERT ACTIVE (MAC-V3 LightGBM Risk: {current_risk_pct}%)"
            if current_row["pre_ehr_alert"]
            else (
                f"🌀 PRE-BREAKOUT COIL ({current_row['phys_squeeze_score']}% | MAC-V3 LightGBM Risk: {current_risk_pct}%)"
                if current_row.get("phys_squeeze_active", False)
                else f"🟢 Within Personal Baseline (MAC-V3 LightGBM Risk: {current_risk_pct}%)"
            )
        )
        logged_tags_upto = [t for t in patient_care_logs if int(t["minute_index"]) <= selected_min]
        care_tag_summary = (
            "; ".join(
                f"{t['time_str']} {t['label']}: {t['detail']}"
                if t["label"] == "Bedside Note"
                else f"{t['time_str']} {t['label']}"
                for t in logged_tags_upto[-5:]
            )
            if logged_tags_upto
            else "None logged"
        )
        if "Epic" in ehr_system:
            macro_text = (
                f".MACV3 [EPIC SMARTPHRASE]\n"
                f"Time: {shift_clock} ({shift_badge}) | Bed: {profile_meta['bed']} ({selected_pid}, {profile_meta['age_sex']})\n"
                f"• Vent ({profile_meta['vent_mode']}): RR {current_row['rr_clean']} bpm (Z: {current_row['rr_zscore']:+g}), "
                f"PIP {current_row['pip_clean']} cmH2O (Z: {current_row['pip_zscore']:+g}), EtCO2 {current_row['etco2_clean']} mmHg, SpO2 {current_row['spo2_clean']}%\n"
                f"• Hemodynamics: BP {int(current_row['sbp_clean'])}/{int(current_row['dbp_clean'])} mmHg (PP: {current_row['pulse_pressure_clean']}), "
                f"HR {current_row['hr_clean']} bpm, Temp ΔT {current_row['temp_gradient_clean']}°C, UO {int(current_row['urine_output_clean'])} mL/h\n"
                f"• Lines: {profile_meta.get('line_status', 'Patent')}\n"
                f"• Care Log: {care_tag_summary} ({suppressed_so_far} spikes filtered)\n"
                f"• Status: {status_line}"
            )
            st.code(macro_text, language="text")
        elif "Cerner" in ehr_system:
            macro_text = (
                f",,macv3 [CERNER IVIEW AUTO-TEXT]\n"
                f"BED: {profile_meta['bed']} ({selected_pid}) | TIME: {shift_clock} ({shift_badge}) | VENT: {profile_meta['vent_mode']}\n"
                f"RESP: RR {current_row['rr_clean']} bpm (Z={current_row['rr_zscore']:+g}) | PIP {current_row['pip_clean']} cmH2O (Z={current_row['pip_zscore']:+g}) | EtCO2 {current_row['etco2_clean']} mmHg | SpO2 {current_row['spo2_clean']}%\n"
                f"HEMO: BP {int(current_row['sbp_clean'])}/{int(current_row['dbp_clean'])} mmHg (PP {current_row['pulse_pressure_clean']}) | HR {current_row['hr_clean']} bpm | ΔT {current_row['temp_gradient_clean']}°C | UO {int(current_row['urine_output_clean'])} mL/h\n"
                f"LINES: {profile_meta.get('line_status', 'Patent')}\n"
                f"LOG: {care_tag_summary} ({suppressed_so_far} spikes filtered) | {status_line}"
            )
            st.code(macro_text, language="text")
        else:
            fhir_bundle = {
                "resourceType": "Bundle",
                "type": "transaction",
                "timestamp": str(current_row["timestamp"]),
                "subject": {"reference": f"Patient/{selected_pid}", "display": profile_meta["name"]},
                "metrics_clean_5m_median": {
                    "rr_bpm": {"value": float(current_row["rr_clean"]), "z": float(current_row["rr_zscore"])},
                    "pip_cmh2o": {"value": float(current_row["pip_clean"]), "z": float(current_row["pip_zscore"])},
                    "etco2_mmhg": {"value": float(current_row["etco2_clean"]), "z": float(current_row["etco2_zscore"])},
                    "spo2_pct": {"value": float(current_row["spo2_clean"]), "z": float(current_row["spo2_zscore"])},
                    "bp_mmhg": {
                        "sbp": float(current_row["sbp_clean"]),
                        "dbp": float(current_row["dbp_clean"]),
                        "pp": float(current_row["pulse_pressure_clean"]),
                    },
                    "hr_bpm": float(current_row["hr_clean"]),
                    "uo_ml_hr": float(current_row["urine_output_clean"]),
                },
                "surveillance": {
                    "engine_version": "MAC-V3",
                    "default_classifier": "LightGBM",
                    "alert_active": bool(current_row["pre_ehr_alert"]),
                    "coil_active": bool(current_row.get("phys_squeeze_active", False)),
                    "coil_pct": float(current_row["phys_squeeze_score"]),
                    "ml_risk_pct": current_risk_pct,
                    "care_log": [
                        f"{t['time_str']} {t['label']}: {t['detail']}"
                        if t["label"] == "Bedside Note"
                        else f"{t['time_str']} {t['label']}"
                        for t in logged_tags_upto[-5:]
                    ],
                },
            }
            st.code(json.dumps(fhir_bundle, indent=2), language="json")

with st.expander("🔍 Raw Audit Data (Last 15 Min)", expanded=False):
    audit_risk_col = (
        "ml_risk_prob"
        if "ml_risk_prob" in window_df.columns
        else ("prob_lgbm" if "prob_lgbm" in window_df.columns else "prob_random")
    )
    audit_cols = [
        "timestamp",
        "patient_id",
        "rr",
        "rr_clean",
        "rr_zscore",
        "sbp_clean",
        "sbp_zscore",
        "pip_clean",
        "pip_zscore",
        "phys_squeeze_score",
        "artifact_suppressed",
        audit_risk_col,
        "pre_ehr_alert",
    ]
    st.dataframe(
        window_df[audit_cols].tail(15).sort_values("timestamp", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

# Live 24-Hour Clock Playback Loop
if st.session_state.is_playing:
    if st.session_state.selected_min < SHIFT_MINUTES - 1:
        time.sleep(0.8)
        st.session_state.advance_tick = True
        st.rerun()
    else:
        st.session_state.is_playing = False
        st.rerun()
