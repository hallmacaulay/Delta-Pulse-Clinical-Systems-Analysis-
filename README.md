# MAC-V3 — Multi-System Acuity & Clinical Velocity (Version 3.0)

**MAC-V3** is a patient-calibrated clinical telemetry and early deterioration surveillance engine built for mechanically ventilated ICU and surgical patients. Instead of static, one-size-fits-all monitor limits that drive clinical alarm fatigue, MAC-V3 continuously learns each patient's personal 4-hour rolling baseline, filters out routine bedside nursing care artifacts (suctioning, turning, temporary SpO2 probe drops), and tracks multi-vital velocity shifts over 30-minute windows.

---

## Version Evolution

* **MAC-V1 (Synthetic 12-Bed ICU Pod):** Core deterministic surveillance engine—4-hour lagged personal rolling Z-scores (`shift(30)`), 30-minute rate-of-change derivatives (`dV/dt`), and 5-minute median + 3-minute persistence artifact suppression (`1.000` LOPO AUROC across 7 acute crisis modes and 5 stable/artifact controls).
* **MAC-V2 (VitalDB Live Surgical Telemetry):** High-frequency 1-minute streaming telemetry adaptation introducing cold-start warmup blending, `MIN_STD_FLOORS` to prevent flatline variance collapse, and active-channel Squeeze Coil scoring (`0.982` LOPO AUROC, `99.8%` precision, `1.00` NNE).
* **MAC-V3 (MIMIC-IV Multi-Cohort Flowsheets — Current):** Scaled validation across all **33 real ventilated ICU stays (`47,520` minutes)** in MIMIC-IV, promoting **LightGBM** to the default risk classifier (`0.974` LOPO AUROC, `84.8%` precision, `1.18` NNE, `75.4%` sensitivity).

---

## 3-Tier Out-of-Patient Validation Results (`LeaveOneGroupOut`)

| Validation Tier | Dataset & Volume | Default Model | LOPO AUROC | Precision (PPV) | Sensitivity | NNE (1/PPV) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier 1: Synthetic 12-Bed Pod** | 12 simulated stays (`17,280` mins) | Deterministic + LightGBM | **1.000** | ~100.0% | ~100.0% | 1.00 |
| **Tier 2: Real OR Telemetry** | VitalDB continuous 1-min streams | Deterministic + LightGBM | **0.982** | 99.8% | 61.1% | 1.00 |
| **Tier 3A: Real ICU Pilot** | MIMIC-IV Demo (12 stays / `17,280` mins) | LightGBM | **0.952** | 49.6% | 69.4% | 2.01 |
| **Tier 3B: Full Real ICU Cohort** | MIMIC-IV Demo (33 stays / `47,520` mins) | **LightGBM (Default)** | **0.974** | **84.8%** | **75.4%** | **1.18** |

---

## Full 33-Stay MIMIC-IV Ventilated ICU Model Comparison (`47,520` Minutes)

Evaluated using strict **Leave-One-Patient-Out (`LeaveOneGroupOut`)** cross-validation across all 33 real ventilated ICU stays:

| Model Architecture | Cohort Size | LOPO AUROC | Precision (PPV) | Sensitivity | NNE (1/PPV) | Brier Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (MAC-V3 Default)** | 33 stays (`47,520m`) | **0.974** | **84.8%** | **75.4%** | **1.18** | **0.0501** |
| Random Forest (Tree Baseline) | 33 stays (`47,520m`) | 0.957 | 84.8% | 47.6% | 1.18 | 0.0713 |
| Logistic Regression (L2 Linear Baseline) | 33 stays (`47,520m`) | 0.506 | 81.6% | 1.5% | 1.22 | 0.1469 |

### Key Clinical & Engineering Takeaways
1. **Non-Linear Decision Trees Beat Linear Baselines (`0.974` vs. `0.506` AUROC):** Across 33 diverse ICU patients, different emergencies move vitals in opposite directions (e.g., septic shock drops blood pressure while autonomic dysreflexia spikes blood pressure). Linear regression averaged opposing vectors to a coin flip (`0.506` AUROC, `1.5%` sensitivity), whereas **LightGBM** captured conditional multi-vital rules effortlessly (`+27.8%` sensitivity gain over Random Forest at identical `84.8%` precision).
2. **Univariate Rolling Z-Scores Beat Matrix Inversion on Hourly Charts:** Multivariate Mahalanobis distance failed on sparse hourly nurse flowsheets (`0.481` AUROC) due to covariance matrix singularity during flatline charting windows. Patient-specific rolling Z-scores with `MIN_STD_FLOORS` and 30-minute velocity derivatives remained rock-solid and clinically interpretable.

---

## Repository Files

* `ml_benchmark.py` — Out-of-patient (`LeaveOneGroupOut` / `GroupKFold`) cross-validation pipeline with `LightGBM` as the default MAC-V3 classifier.
* `app_lgbm_patch.py` — Streamlit dashboard header and calibrated LightGBM risk metric helpers (`ml_risk_prob`).
* `requirements.txt` — Python dependencies (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `lightgbm`, `plotly`).

---

## Quickstart

```bash
pip install -r requirements.txt
python ml_benchmark.py
```
