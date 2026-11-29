import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

DB_NAME = "aeropulse_vitals.db"
SHIFT_MINUTES = 1440
CRASH_START_MIN = 480
CHECKPOINT_LATE_MIN = 545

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
        "artifacts": [120, 260, 790],
        "event_start": 480,
        "event_duration": 135,
        "recover_to": 0.25,
        "crash_type": "mucus_sepsis",
        "med_events": [
            {"minute_index": 495, "label": "RT Suction + Nebulizer", "detail": "Thick secretions cleared; airway resistance monitored"},
            {"minute_index": 530, "label": "Norepinephrine +0.02 mcg/kg/min", "detail": "Hemodynamic support during mid-shift drift"},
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
        "artifacts": [110, 310, 840],
        "event_start": 510,
        "event_duration": 110,
        "recover_to": 0.15,
        "crash_type": "autonomic_dysreflexia",
        "med_events": [
            {"minute_index": 525, "label": "Foley Patency & Bladder Scan", "detail": "Checked dependent tubing & catheter drainage"},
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
        "artifacts": [130, 380, 910],
        "event_start": 540,
        "event_duration": 120,
        "recover_to": 0.20,
        "crash_type": "weaning_fatigue",
        "med_events": [
            {"minute_index": 575, "label": "Rest / Support Adjustment", "detail": "Returned to baseline support after load creep"},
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
        "artifacts": [90, 150, 220, 290, 520, 740],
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
        "artifacts": [140, 340, 820],
        "event_start": 560,
        "event_duration": 130,
        "recover_to": 0.25,
        "crash_type": "volume_drift",
        "med_events": [
            {"minute_index": 595, "label": "500 mL Crystalloid Bolus", "detail": "Targeted pulse pressure & urine output recovery"},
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
        "artifacts": [160, 410, 860],
        "event_start": 600,
        "event_duration": 100,
        "recover_to": 0.15,
        "crash_type": "circuit_leak",
        "med_events": [
            {"minute_index": 625, "label": "Cuff Inflation & Circuit Seal Check", "detail": "Restored exhaled tidal volume & circuit integrity"},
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
        "artifacts": [105, 295, 780],
        "event_start": 630,
        "event_duration": 115,
        "recover_to": 0.20,
        "crash_type": "hypoventilation",
        "med_events": [
            {"minute_index": 660, "label": "Sedation Infusion Titrated Down", "detail": "Re-established spontaneous drive & CO2 clearance"},
        ],
    },
    "VENT-08": {
        "bed": "Bed 08",
        "pod": "Pod B",
        "name": "Patient H — Urosepsis / Mid-Shift Fever & Tachypnea",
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
        "artifacts": [125, 350, 880],
        "event_start": 660,
        "event_duration": 140,
        "recover_to": 0.25,
        "crash_type": "sepsis_drift",
        "med_events": [
            {"minute_index": 700, "label": "Antipyretic + Fluid Resuscitation", "detail": "Temperature gradient & respiratory drive trending down"},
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
        "artifacts": [115, 270, 680, 920],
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
        "artifacts": [135, 320, 710, 950],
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
        "artifacts": [145, 360, 750, 980],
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
        "artifacts": [100, 250, 690, 890],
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
    start_time = datetime(2026, 11, 10, 7, 0, 0)
    timestamps = [start_time + timedelta(minutes=i) for i in range(minutes)]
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

    # 3-minute consecutive latch to filter isolated single-minute Gaussian noise
    latched_alert = raw_alert.rolling(window=3, min_periods=3).sum().fillna(0) >= 3
    df["pre_ehr_alert"] = latched_alert.astype(bool)

    df["legacy_static_alert"] = (
        (df["rr"] > 20.5) | (df["spo2"] < 92.0) | (df["sbp"] < 100.0) | (df["hr"] < 60.0)
    )
    return df


def run_deltapulse_velocity_engine(db_path: str = DB_NAME, patient_id: str | None = None) -> pd.DataFrame:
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
                    "title": "Silent Hypoventilation / CO₂ Retention",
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
                    "signal_read": f"PIP {row['pip_clean']} cmH2O (Z {row['pip_zscore']:+g}), EtCO2 {row['etco2_clean']} mmHg, ΔT {row['temp_gradient_clean']}°C",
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


def is_in_care_mute_window(care_logs: list[dict], selected_min: int, window_mins: int = 5) -> str | None:
    if not care_logs:
        return None
    for entry in reversed(care_logs):
        m_idx = int(entry.get("minute_index", -999))
        if 0 <= (selected_min - m_idx) <= window_mins:
            if entry.get("category") in {"Airway / Vent", "Position / Care"}:
                return str(entry.get("label", "Bedside Care"))
    return None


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


def build_12h_shift_handoff(
    df: pd.DataFrame,
    selected_min: int,
    profile_meta: dict,
    care_logs: list[dict],
    ack_info: dict | None = None,
) -> str:
    safe_idx = min(max(0, int(selected_min)), len(df) - 1)
    row = df.iloc[safe_idx]
    clock_str = pd.to_datetime(row["timestamp"]).strftime("%I:%M %p")
    response_txt = f"{ack_info['status']} ({ack_info['time_str']})" if ack_info else "None recorded"
    recent_logs = [
        f"{c.get('time_str', '')} - {c.get('label', '')}: {c.get('detail', '')}".strip(" -:")
        for c in (care_logs or [])
        if int(c.get("minute_index", 0)) <= safe_idx
    ][-4:]
    log_block = "; ".join(recent_logs) if recent_logs else "No extra bedside logs entered"

    return (
        f"SBAR HANDOFF | {profile_meta['bed']} ({row['patient_id']}) @ {clock_str}\n"
        f"S: {profile_meta['name']} ({profile_meta['age_sex']}) — {profile_meta['diagnosis']}\n"
        f"B: Vent {profile_meta['vent_mode']} | Lines: {profile_meta.get('line_status', 'Patent')}\n"
        f"A: RR {row['rr_clean']} bpm (Z {row['rr_zscore']:+g}), PIP {row['pip_clean']} cmH2O, "
        f"VTe {int(row['vte_clean'])} mL, EtCO2 {row['etco2_clean']} mmHg, SpO2 {row['spo2_clean']}%, "
        f"BP {int(row['sbp_clean'])}/{int(row['dbp_clean'])} mmHg, HR {row['hr_clean']} bpm, "
        f"UO {int(row['urine_output_clean'])} mL/h | Risk {row['prob_random']}% | Bedside Response: {response_txt}\n"
        f"R: Reassess trend trajectory & airway/perfusion cues; recent log: {log_block}"
    )
           
