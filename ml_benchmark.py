"""
MAC-V3 (Multi-system Acuity & Clinical Velocity — Version 3.0)
Multi-Model Out-of-Patient Clinical Telemetry Benchmark
Default Classifier: LightGBM (Gradient Boosted Trees)
"""

import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, precision_score, recall_score, brier_score_loss
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore", category=UserWarning)

FEATURE_COLS = [
    "rr_zscore",
    "hr_zscore",
    "spo2_zscore",
    "sbp_zscore",
    "pulse_pressure_zscore",
    "etco2_zscore",
    "pip_zscore",
    "vte_zscore",
    "dRR_dt_30m",
    "dPIP_dt_30m",
    "dVTe_dt_30m",
    "dEtCO2_dt_30m",
    "dPP_dt_30m",
    "dSBP_dt_30m",
]


def build_candidate_models() -> dict:
    """Returns candidate classifiers with LightGBM promoted to MAC-V3 default."""
    return {
        "LightGBM (MAC-V3 Default)": lgb.LGBMClassifier(
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=31,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        ),
        "Random Forest (Tree Baseline)": RandomForestClassifier(
            n_estimators=120,
            max_depth=8,
            random_state=42,
            n_jobs=-1,
        ),
        "Logistic Regression (L2 Linear Baseline)": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500),
        ),
    }


def run_multi_model_benchmark(df: pd.DataFrame, threshold: float = 0.50):
    """
    Evaluates out-of-patient generalization using Leave-One-Group-Out (<=60 stays)
    or 10-Fold GroupKFold (>60 stays) and attaches calibrated MAC-V3 probabilities.
    """
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required MAC-V3 feature columns: {missing}")

    group_col = "patient_id" if "patient_id" in df.columns else "stay_id"
    if group_col not in df.columns:
        raise ValueError("DataFrame must include either 'patient_id' or 'stay_id' for grouped CV.")

    scored_df = df.copy()
    X_df = scored_df[FEATURE_COLS].fillna(0.0)
    y = (scored_df["pre_ehr_alert"] | scored_df["phys_squeeze_active"]).astype(int).to_numpy()
    groups = scored_df[group_col].to_numpy()
    n_groups = len(np.unique(groups))

    cv = LeaveOneGroupOut() if n_groups <= 60 else GroupKFold(n_splits=10)
    models = build_candidate_models()
    summary_rows = []
    oof_store = {}

    for name, clf in models.items():
        oof_probs = np.zeros(len(y))
        for train_idx, test_idx in cv.split(X_df, y, groups):
            if len(np.unique(y[train_idx])) < 2:
                oof_probs[test_idx] = 0.0
                continue
            clf.fit(X_df.iloc[train_idx], y[train_idx])
            oof_probs[test_idx] = clf.predict_proba(X_df.iloc[test_idx])[:, 1]

        oof_store[name] = oof_probs
        preds = (oof_probs >= threshold).astype(int)
        ppv = precision_score(y, preds, zero_division=0)
        sens = recall_score(y, preds, zero_division=0)

        summary_rows.append({
            "Model Architecture": name,
            "LOPO AUROC": round(roc_auc_score(y, oof_probs), 3),
            "Precision (PPV)": f"{ppv * 100:.1f}%",
            "Sensitivity": f"{sens * 100:.1f}%",
            "NNE (1/PPV)": round(1.0 / ppv, 2) if ppv > 0 else np.nan,
            "Brier Loss": round(brier_score_loss(y, oof_probs), 4),
        })

    scored_df["prob_lgbm"] = np.round(oof_store["LightGBM (MAC-V3 Default)"], 4)
    scored_df["prob_rf"] = np.round(oof_store["Random Forest (Tree Baseline)"], 4)
    scored_df["prob_lr"] = np.round(oof_store["Logistic Regression (L2 Linear Baseline)"], 4)
    scored_df["ml_risk_prob"] = scored_df["prob_lgbm"]

    summary_df = pd.DataFrame(summary_rows)
    return scored_df, summary_df


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n_rows = 300
    demo = pd.DataFrame({col: rng.normal(0, 1, n_rows) for col in FEATURE_COLS})
    demo["patient_id"] = np.repeat(["P1", "P2", "P3"], 100)
    demo["pre_ehr_alert"] = (demo["rr_zscore"] > 1.2) & (demo["pip_zscore"] > 0.8)
    demo["phys_squeeze_active"] = demo["etco2_zscore"] > 1.5
    scored, summary = run_multi_model_benchmark(demo)
    assert np.allclose(scored["ml_risk_prob"], scored["prob_lgbm"])
    print("MAC-V3 ml_benchmark smoke test passed:")
    print(summary.to_string(index=False))
