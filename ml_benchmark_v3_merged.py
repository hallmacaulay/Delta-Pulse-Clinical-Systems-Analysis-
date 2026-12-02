"""
MAC-V3 (Multi-System Acuity & Clinical Velocity — Version 3.0)
Multi-Model Out-of-Patient Clinical Telemetry Benchmark & Streamlit Forecast UI
Default Classifier: LightGBM (Gradient Boosted Trees)
"""

import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from ml_classifier import (
    CLINICAL_FEATURE_LABELS,
    FEATURE_COLUMNS,
    explain_minute_prediction,
    prepare_training_cohort,
)

warnings.filterwarnings("ignore", category=UserWarning)

TOUCH_CHART_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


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


# Backward-compatible alias
build_candidate_models = build_benchmark_models


def run_multi_model_benchmark(
    cohort_df: pd.DataFrame,
    threshold: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """
    Evaluates out-of-patient generalization using Leave-One-Group-Out (<=60 stays)
    or 10-Fold GroupKFold (>60 stays), attaches calibrated MAC-V3 probabilities
    (ml_risk_prob = prob_lightgbm), and returns (cohort_df, summary_df, feature_weights, rf_importance_df).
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
    rf_importance_df = None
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
            if "MAC-V3 Default" in name or "MAC-V3 Fallback" in name or rf_importance_df is None:
                rf_importance_df = (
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

    # Point primary ML risk probability to LightGBM (MAC-V3 Default)
    if default_prob_col and default_prob_col in cohort_df.columns:
        cohort_df["ml_risk_prob"] = cohort_df[default_prob_col]
        cohort_df["prob_lgbm"] = cohort_df[default_prob_col]

    summary_df = pd.DataFrame(benchmark_rows)
    return cohort_df, summary_df, feature_weights, rf_importance_df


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
    st,
    patient_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    rf_importance_df: pd.DataFrame,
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

    local_drivers = explain_minute_prediction(patient_df, rf_importance_df, selected_min).head(5)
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
