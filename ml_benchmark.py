import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from database_and_engine import CHECKPOINT_LATE_MIN
from ml_classifier import (
    CLINICAL_FEATURE_LABELS,
    FEATURE_COLUMNS,
    build_plain_english_why,
    explain_minute_prediction,
    forecast_regression_trajectory,
    prepare_training_cohort,
)

TOUCH_CHART_CONFIG = {
    "scrollZoom": True,
    "displayModeBar": True,
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "zoom2d"],
}

QUANTILE_HORIZONS = [30, 60, 120]
QUANTILE_LEVELS = [0.10, 0.50, 0.90]


def build_benchmark_models() -> dict:
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
        ),
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", random_state=42),
        ),
    }

    if HAS_LIGHTGBM:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
    else:
        models["Gradient Boosted"] = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=4,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42,
        )

    return models


def _compute_composite_drift_z(df: pd.DataFrame) -> pd.Series:
    """Computes directional multi-vital personal Z-score pressure (airway, CO2, hemodynamics)."""
    rr_z = df.get("rr_zscore", pd.Series(0.0, index=df.index)).fillna(0.0).clip(lower=-3.0, upper=8.0)
    pip_z = df.get("pip_zscore", pd.Series(0.0, index=df.index)).fillna(0.0).clip(lower=-3.0, upper=8.0)
    etco2_z = df.get("etco2_zscore", pd.Series(0.0, index=df.index)).fillna(0.0).clip(lower=-3.0, upper=8.0)
    sbp_abs_z = df.get("sbp_zscore", pd.Series(0.0, index=df.index)).fillna(0.0).abs().clip(upper=8.0)
    pp_drop_z = (-df.get("pulse_pressure_zscore", pd.Series(0.0, index=df.index)).fillna(0.0)).clip(
        lower=-3.0, upper=8.0
    )

    composite = np.maximum.reduce(
        [
            0.55 * pip_z + 0.45 * etco2_z,
            0.55 * rr_z + 0.45 * etco2_z,
            0.50 * sbp_abs_z + 0.50 * pp_drop_z,
        ]
    )
    return pd.Series(np.round(composite, 2), index=df.index)


def train_and_score_quantile_cones(cohort_df: pd.DataFrame) -> pd.DataFrame:
    """Fits out-of-patient multi-horizon quantile GBDT regressors (+30m, +60m, +120m)."""
    cohort_df = cohort_df.copy()
    cohort_df["composite_drift_z"] = _compute_composite_drift_z(cohort_df)

    valid_mask = cohort_df[FEATURE_COLUMNS].notna().all(axis=1)
    patients = cohort_df["patient_id"].unique()

    for h in QUANTILE_HORIZONS:
        future_target = cohort_df.groupby("patient_id")["composite_drift_z"].shift(-h)
        preds_by_q = {
            int(round(q * 100)): cohort_df["composite_drift_z"].to_numpy().copy()
            for q in QUANTILE_LEVELS
        }

        for pid in patients:
            is_target_pid = cohort_df["patient_id"] == pid
            train_mask = valid_mask & (~is_target_pid) & future_target.notna()
            score_mask = valid_mask & is_target_pid

            if train_mask.sum() < 25 or score_mask.sum() == 0:
                continue

            X_train = cohort_df.loc[train_mask, FEATURE_COLUMNS]
            y_train = future_target.loc[train_mask]
            X_score = cohort_df.loc[score_mask, FEATURE_COLUMNS]

            for q in QUANTILE_LEVELS:
                q_label = int(round(q * 100))
                reg = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q,
                    max_iter=80,
                    max_depth=4,
                    learning_rate=0.06,
                    min_samples_leaf=8,
                    random_state=42,
                )
                reg.fit(X_train, y_train)
                preds_by_q[q_label][score_mask.to_numpy()] = reg.predict(X_score)

        q10_arr = np.minimum(preds_by_q[10], preds_by_q[50])
        q90_arr = np.maximum(preds_by_q[90], preds_by_q[50])

        hold_mask = (
            cohort_df.get("artifact_suppressed", pd.Series(False, index=cohort_df.index))
            .fillna(False)
            .to_numpy()
        )
        q10_arr = np.where(hold_mask, q10_arr - 1.0, q10_arr)
        q90_arr = np.where(hold_mask, q90_arr + 1.0, q90_arr)

        cohort_df[f"q10_{h}m"] = np.round(q10_arr, 2)
        cohort_df[f"q50_{h}m"] = np.round(preds_by_q[50], 2)
        cohort_df[f"q90_{h}m"] = np.round(q90_arr, 2)

    return cohort_df


def run_multi_model_benchmark(
    cohort_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    X, y, clean_df = prepare_training_cohort(cohort_df)
    models = build_benchmark_models()
    cohort_df = train_and_score_quantile_cones(cohort_df)

    benchmark_rows = []
    feature_weights = {}
    rf_importance_df = None

    for name, model in models.items():
        model.fit(X, y)
        probs = model.predict_proba(X)[:, 1]
        preds = (probs >= 0.50).astype(int)

        col_name = f"prob_{name.split()[0].lower()}"
        cohort_df[col_name] = 0.0
        cohort_df.loc[clean_df.index, col_name] = np.round(probs * 100.0, 1)

        auroc = roc_auc_score(y, probs)
        ppv = precision_score(y, preds, zero_division=0)
        sensitivity = recall_score(y, preds, zero_division=0)
        brier = brier_score_loss(y, probs)
        nne = round(1.0 / ppv, 2) if ppv > 0 else np.nan

        v1_slice = cohort_df[cohort_df["patient_id"] == "VENT-01"]
        suction_vals = v1_slice.loc[v1_slice["minute_index"].isin([120, 121]), col_name]
        suction_prob = suction_vals.max() if not suction_vals.empty else 0.0

        crash_vals = v1_slice.loc[v1_slice["minute_index"] == CHECKPOINT_LATE_MIN, col_name]
        crash_prob = (
            crash_vals.values[0]
            if not crash_vals.empty
            else (v1_slice[col_name].iloc[-1] if not v1_slice.empty else 0.0)
        )

        benchmark_rows.append(
            {
                "Model": name,
                "AUROC": round(auroc, 3),
                "Precision": f"{round(ppv * 100, 1)}%",
                "Sensitivity": f"{round(sensitivity * 100, 1)}%",
                "Alerts per Catch (NNE)": nne,
                "Brier Loss": round(brier, 4),
                "Suction Spike": f"{suction_prob}%",
                "Late Crash (06:05 AM)": f"{crash_prob}%",
                "prob_col": col_name,
            }
        )

        if hasattr(model, "feature_importances_"):
            raw_imp = model.feature_importances_
            norm_imp = (raw_imp / np.sum(raw_imp)) * 100.0
            if "Random Forest" in name:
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
        elif hasattr(model, "named_steps"):
            coefs = np.abs(model.named_steps["logisticregression"].coef_[0])
            norm_imp = (coefs / np.sum(coefs)) * 100.0
        else:
            corr_imp = np.array([abs(np.corrcoef(X[c], probs)[0, 1]) for c in FEATURE_COLUMNS])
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

    summary_df = pd.DataFrame(benchmark_rows)
    return cohort_df, summary_df, feature_weights, rf_importance_df


def render_ml_benchmark_tab(
    st,
    patient_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    rf_importance_df: pd.DataFrame,
    selected_min: int,
    philips_mode: bool = False,
):
    safe_idx = min(max(0, int(selected_min)), len(patient_df) - 1)
    current_row = patient_df.iloc[safe_idx]
    current_ts = pd.to_datetime(current_row["timestamp"])
    pid = str(current_row.get("patient_id", "VENT-01"))
    is_filtered_hold = bool(current_row.get("artifact_suppressed", False))

    fc = forecast_regression_trajectory(
        patient_df, safe_idx, prob_col="prob_random", horizon_mins=120, critical_threshold=80.0
    )
    local_drivers = explain_minute_prediction(patient_df, rf_importance_df, safe_idx).head(5)
    why_sentence = build_plain_english_why(current_row, local_drivers, fc)

    latched_state = fc.get("latched_state", "MONITORING")
    eta_mins = fc.get("eta_mins")
    eta_clock = fc.get("eta_clock", "--:--")
    trajectory_status = str(fc.get("trajectory_status", "STEADY"))
    current_prob = fc.get("current_prob", float(current_row.get("prob_random", 0.0)))
    proj_mean = list(fc.get("proj_mean", [current_prob]))
    proj_upper = list(fc.get("proj_upper", proj_mean))
    proj_lower = list(fc.get("proj_lower", proj_mean))
    future_ts = list(fc.get("future_ts", []))

    eta_store = st.session_state.setdefault("latched_eta_memory", {})
    if latched_state == "STABLE":
        eta_store.pop(pid, None)
    elif eta_mins is not None and eta_mins > 0:
        if pid not in eta_store:
            eta_store[pid] = {
                "initial_eta_clock": eta_clock,
                "initial_eta_mins": eta_mins,
                "detected_at_clock": current_ts.strftime("%I:%M %p"),
            }
    saved_eta = eta_store.get(pid)

    why_html = str(why_sentence).replace("**Why:**", "<b>Why:</b>")
    if eta_mins == 0:
        prior_note = (
            f" <span style='color:#FCA5A5; font-weight:500;'>(First predicted at {saved_eta['detected_at_clock']} for ~{saved_eta['initial_eta_clock']})</span>"
            if saved_eta
            else ""
        )
        border_c, bg_c, title_html = (
            "#EF4444",
            "rgba(239, 68, 68, 0.18)",
            f"🚨 HIGH RISK NOW ({current_prob}%) — Critical Threshold Crossed{prior_note}",
        )
    elif eta_mins is not None:
        border_c, bg_c, title_html = (
            "#F59E0B",
            "rgba(245, 158, 11, 0.16)",
            f"⏳ ESTIMATED BREACH IN ~{eta_mins} MIN (BY {eta_clock}) • Risk: {current_prob}%",
        )
    elif "DRIFT" in trajectory_status:
        end_proj = proj_mean[-1] if proj_mean else current_prob
        border_c, bg_c, title_html = (
            "#38BDF8",
            "rgba(56, 189, 248, 0.15)",
            f"📈 EARLY DRIFT ({trajectory_status}) • 2h Projected Risk: {end_proj}%",
        )
    else:
        border_c, bg_c, title_html = (
            "#10B981",
            "rgba(16, 185, 129, 0.14)",
            f"🟢 LOW RISK / STABLE ({current_prob}%) — No Breach Expected in Next 2 Hours",
        )

    st.markdown(
        f"""
        <div style="background-color:{bg_c}; border:1px solid #374151; border-left:5px solid {border_c};
                    border-radius:9px; padding:12px 14px; margin-bottom:12px; color:#FFFFFF;">
            <div style="font-weight:800; font-size:0.95rem; color:#FFFFFF;">{title_html}</div>
            <div style="margin-top:6px; font-size:0.88rem; color:#F3F4F6;">{why_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "q50_30m" in current_row.index:
        h_cols = st.columns(3)
        for idx, h in enumerate(QUANTILE_HORIZONS):
            q10_val = float(current_row.get(f"q10_{h}m", current_row.get("composite_drift_z", 0.0)))
            q50_val = float(current_row.get(f"q50_{h}m", current_row.get("composite_drift_z", 0.0)))
            q90_val = float(current_row.get(f"q90_{h}m", current_row.get("composite_drift_z", 0.0)))
            spread = q90_val - q10_val
            conf_txt = (
                "Filtered Hold"
                if is_filtered_hold
                else ("High Confidence" if spread < 1.0 else ("Moderate Conf." if spread < 1.8 else "Wide Uncertainty"))
            )
            state_tag = "Watch" if q50_val >= 2.2 else ("Drifting" if q50_val >= 1.5 else "Stable")
            h_cols[idx].metric(
                label=f"+{h}m Cone ({conf_txt})",
                value=f"{q50_val:+.1f} SD ({state_tag})",
                delta=f"Range {q10_val:+.1f} to {q90_val:+.1f} SD",
                delta_color="inverse" if q50_val >= 2.2 else "off",
            )

    m1, m2, m3 = st.columns(3)
    for idx, (_, m_row) in enumerate(summary_df.iterrows()):
        if idx >= 3:
            break
        col_ui = [m1, m2, m3][idx]
        prob_val = current_row[m_row["prob_col"]]
        badge = "HIGH RISK" if prob_val >= 65.0 else ("MODERATE" if prob_val >= 35.0 else "STABLE")
        col_ui.metric(
            label=m_row["Model"],
            value=f"{prob_val}%",
            delta=badge,
            delta_color="inverse" if prob_val >= 50.0 else "normal",
        )

    window_df = patient_df.iloc[max(30, safe_idx - 90) : safe_idx + 1]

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
                name=m_row["Model"],
                line=dict(color=colors[idx % len(colors)], width=2.5),
            )
        )

    if future_ts and len(future_ts) == len(proj_mean):
        fig_prob.add_trace(
            go.Scatter(
                x=future_ts + future_ts[::-1],
                y=proj_upper + proj_lower[::-1],
                fill="toself",
                fillcolor="rgba(239, 68, 68, 0.14)" if eta_mins is not None else "rgba(56, 189, 248, 0.12)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="Confidence Range (+2h)",
            )
        )
        fig_prob.add_trace(
            go.Scatter(
                x=future_ts,
                y=proj_mean,
                mode="lines",
                name="2-Hour Forecast",
                line=dict(color="#FF2A2A" if philips_mode else "#F87171", width=2.5, dash="dot"),
            )
        )

    fig_prob.add_vline(x=current_ts, line_dash="solid", line_color="#9CA3AF", line_width=1.5)
    if eta_mins is not None and eta_mins > 0:
        eta_ts = current_ts + pd.Timedelta(minutes=eta_mins)
        fig_prob.add_trace(
            go.Scatter(
                x=[eta_ts],
                y=[80.0],
                mode="markers+text",
                name=f"ETA {eta_clock}",
                text=[f"ETA {eta_clock}"],
                textposition="top center",
                marker=dict(color="#FF2A2A", size=11, symbol="diamond"),
            )
        )

    fig_prob.add_hline(y=80.0, line_dash="dash", line_color=alert_line, annotation_text="80% Alert Line")
    fig_prob.update_layout(
        title="2-Hour Risk Forecast (%)",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=plot_bg,
        dragmode="pan",
        height=300,
        margin=dict(l=10, r=10, t=38, b=58),
        yaxis=dict(range=[0, 108], title="Risk (%)"),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig_prob, use_container_width=True, config=TOUCH_CHART_CONFIG)

    if not local_drivers.empty:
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
            title="Top 5 Vitals Driving This Score",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=plot_bg,
            dragmode="pan",
            height=225,
            margin=dict(l=10, r=10, t=35, b=10),
            xaxis_title="Driver Impact",
        )
        st.plotly_chart(fig_imp, use_container_width=True, config=TOUCH_CHART_CONFIG)

    with st.expander("📊 Model Accuracy Comparison (Cohort Stats)", expanded=False):
        display_cols = [c for c in summary_df.columns if c != "prob_col"]
        st.dataframe(summary_df[display_cols], use_container_width=True, hide_index=True)
