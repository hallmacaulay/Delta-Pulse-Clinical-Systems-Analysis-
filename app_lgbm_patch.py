"""
MAC-V3 Streamlit UI Integration Helper (LightGBM Default Risk Scoring)
Drop these helpers into app.py to render the MAC-V3 header and calibrated LightGBM risk metric.
"""

import streamlit as st


def render_mac_v3_header():
    """Renders the MAC-V3 clinical telemetry banner in Streamlit."""
    st.title("MAC-V3 | Multi-System Acuity & Clinical Velocity")
    st.caption(
        "Version 3.0 — Personal 4h Rolling Z-Score & 30m Velocity Surveillance "
        "with Calibrated LightGBM Risk Scoring"
    )


def extract_ml_risk_prob(latest_row: dict) -> float:
    """Safely extracts ml_risk_prob (LightGBM MAC-V3 default) with backward-compatible fallbacks."""
    for key in ("ml_risk_prob", "prob_lgbm", "prob_rf"):
        val = latest_row.get(key)
        if val is not None and val == val:  # guards against None and NaN
            return float(val)
    return 0.0


def render_ml_risk_metric(latest_row: dict, threshold: float = 0.50) -> float:
    """Renders the MAC-V3 LightGBM deterioration risk metric card."""
    risk_prob = extract_ml_risk_prob(latest_row)
    st.metric(
        label="MAC-V3 Deterioration Risk (LightGBM)",
        value=f"{risk_prob * 100:.1f}%",
        delta="Elevated" if risk_prob >= threshold else "Baseline",
        delta_color="inverse",
    )
    return risk_prob
