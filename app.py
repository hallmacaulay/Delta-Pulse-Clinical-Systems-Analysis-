import json
import os
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database_and_engine import (
    ARTIFACT_TAGS,
    CHECKPOINT_LATE_MIN,
    CRASH_START_MIN,
    DB_NAME,
    PATIENT_PROFILES,
    SHIFT_MINUTES,
    build_12h_shift_handoff,
    build_shift_event_strip,
    evaluate_bedside_context,
    generate_synthetic_telemetry,
    is_in_care_mute_window,
    run_deltapulse_velocity_engine,
)
from ml_benchmark import TOUCH_CHART_CONFIG, render_ml_benchmark_tab, run_multi_model_benchmark

st.set_page_config(
    page_title="DeltaPulse | 12-Bed ICU & RT Central Station",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_and_score_cohort():
    if not os.path.exists(DB_NAME):
        generate_synthetic_telemetry(DB_NAME)
    raw_cohort = run_deltapulse_velocity_engine(DB_NAME, patient_id=None)
    scored_cohort, summary_df, feature_weights, rf_imp = run_multi_model_benchmark(raw_cohort)
    return scored_cohort, summary_df, feature_weights, rf_imp


cohort_df, summary_df, feature_weights, rf_importance_df = load_and_score_cohort()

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
if "tour_running" not in st.session_state:
    st.session_state.tour_running = False
if "tour_idx" not in st.session_state:
    st.session_state.tour_idx = 0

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
if "ack_logs" not in st.session_state:
    st.session_state.ack_logs = {}
for pid in PATIENT_PROFILES.keys():
    st.session_state.care_logs.setdefault(pid, [])
if "latched_eta_memory" not in st.session_state:
    st.session_state.latched_eta_memory = {}


def set_patient(pid: str):
    st.session_state.selected_pid = pid
    st.session_state.tour_running = False


def toggle_play():
    st.session_state.is_playing = not st.session_state.is_playing
    st.session_state.advance_tick = False
    if st.session_state.is_playing:
        st.session_state.tour_running = False


top_h1, top_h2, top_h3 = st.columns([2.6, 1.0, 0.9])
top_h1.markdown("### ⚡ DeltaPulse ICU & RT Central Station")
with top_h2:
    philips_mode = st.toggle("🖥️ IntelliVue Neon", value=False)
with top_h3:
    if st.button("🔄 Reset Data", use_container_width=True):
        st.session_state.is_playing = False
        st.session_state.advance_tick = False
        st.session_state.tour_running = False
        st.session_state.tour_idx = 0
        st.session_state.latched_eta_memory = {}
        st.session_state.ack_logs = {}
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
    f"<style>"
    f".stApp {{ background-color: {app_bg}; color: #F9FAFB; }}"
    f".stApp p, .stApp label, .stApp span {{ color: #F9FAFB; }}"
    f'div.stButton > button, div[data-testid="stFormSubmitButton"] > button {{'
    f"  background-color: #1F2937 !important; color: #F9FAFB !important;"
    f"  border: 1px solid #374151 !important; border-radius: 8px !important; font-weight: 600 !important;"
    f"}}"
    f'div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{'
    f"  background-color: #374151 !important; border-color: {active_border} !important; color: #FFFFFF !important;"
    f"}}"
    f'div[data-testid="stMetricDelta"] > div {{ background-color: #1F2937 !important; padding: 2px 8px !important; border-radius: 999px !important; }}'
    f".bed-tile {{ background-color: {card_bg}; border: 1px solid {card_border}; border-radius: 10px; padding: 10px 12px; margin-bottom: 5px; }}"
    f".bed-active {{ border: 2px solid {active_border} !important; box-shadow: 0 0 12px {active_glow}; }}"
    f".vital-card {{ background-color: {card_bg}; border: 1px solid {card_border}; border-radius: 9px; padding: 12px 14px; margin-bottom: 10px; }}"
    f".status-normal {{ border-left: 5px solid {c_norm}; }}"
    f".status-drift {{ border-left: 5px solid {c_drift}; background-color: rgba(245, 158, 11, 0.07); }}"
    f".status-critical {{ border-left: 5px solid {c_crit}; background-color: rgba(239, 68, 68, 0.14); }}"
    f".vital-header {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.80rem; color: #9CA3AF; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }}"
    f".vital-value {{ font-family: monospace; font-size: 1.78rem; font-weight: 800; color: #FFFFFF; margin: 4px 0; }}"
    f".vital-sub {{ font-size: 0.78rem; color: #D1D5DB; }}"
    f".pill-normal {{ background-color: rgba(16, 185, 129, 0.20); color: {c_norm}; padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}"
    f".pill-drift {{ background-color: rgba(245, 158, 11, 0.22); color: {c_drift}; padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}"
    f".pill-critical {{ background-color: rgba(239, 68, 68, 0.28); color: {c_crit}; padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}"
    f".pill-ack {{ background-color: rgba(56, 189, 248, 0.22); color: #38BDF8; padding: 2px 8px; border-radius: 999px; font-size: 0.68rem; font-weight: 800; }}"
    f"</style>",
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
        f'<div style="text-align:right; font-size:0.90rem; padding-top:4px;">'
        f'<span style="color:{c_crit}; font-weight:800;">🚨 {alert_count} Alert</span> &nbsp;•&nbsp; '
        f'<span style="color:{c_drift}; font-weight:800;">🌀 {watch_count} Watch</span> &nbsp;•&nbsp; '
        f'<span style="color:{c_norm}; font-weight:800;">🟢 {stable_count} Stable</span></div>',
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


def render_status_banner(kind: str, title: str, body_lines: list[str] | None = None) -> str:
    palette = {
        "success": ("#10B981", "rgba(16, 185, 129, 0.14)"),
        "info": ("#38BDF8", "rgba(56, 189, 248, 0.14)"),
        "warning": ("#F59E0B", "rgba(245, 158, 11, 0.16)"),
        "error": ("#EF4444", "rgba(239, 68, 68, 0.18)"),
    }
    border_col, bg_col = palette.get(kind, ("#38BDF8", "#111827"))
    body_html = ""
    if body_lines:
        items = "".join(f"<div style='margin-top:4px; font-size:0.88rem; color:#F3F4F6;'>{line}</div>" for line in body_lines)
        body_html = f"<div style='margin-top:6px;'>{items}</div>"
    return (
        f'<div style="background-color:{bg_col}; border:1px solid #374151; border-left:5px solid {border_col}; '
        f'border-radius:9px; padding:12px 14px; margin-bottom:12px; color:#FFFFFF;">'
        f'<div style="font-weight:800; font-size:0.95rem; color:#FFFFFF;">{title}</div>'
        f"{body_html}"
        f"</div>"
    )


if not visible_pids:
    st.markdown(
        render_status_banner(
            "info",
            "ℹ️ No active alerts at this time",
            ["Switch to <b>All 12 Beds</b> or run the <b>Scenario Tour</b> to Mid-Shift Drift."],
        ),
        unsafe_allow_html=True,
    )
else:
    for row_start in range(0, len(visible_pids), 4):
        row_pids = visible_pids[row_start : row_start + 4]
        bed_cols = st.columns(4)
        for col_idx, pid in enumerate(row_pids):
            meta = PATIENT_PROFILES[pid]
            p_row = snapshot_rows[pid]
            is_active = pid == st.session_state.selected_pid
            active_cls = "bed-active" if is_active else ""
            ack_state = st.session_state.ack_logs.get(pid)

            if p_row["pre_ehr_alert"]:
                if ack_state:
                    role_tag = ack_state.get("role", "STAFF")
                    badge_html = f'<span class="pill-ack">👁️ {role_tag}</span>'
                else:
                    badge_html = '<span class="pill-critical">🚨 ALERT</span>'
            elif bool(p_row.get("phys_squeeze_active", False)):
                badge_html = '<span class="pill-drift">🌀 COIL</span>'
            elif bool(p_row.get("artifact_suppressed", False)):
                badge_html = '<span class="pill-drift">🛡️ FILTERED</span>'
            elif bool(p_row.get("baseline_warmup", False)):
                pct_learned = int(round(float(p_row.get("warmup_alpha", 0.0)) * 100))
                badge_html = f'<span class="pill-ack">⏳ WARMUP {pct_learned}%</span>'
            else:
                badge_html = '<span class="pill-normal">🟢 STABLE</span>'

            short_label = meta["name"].split("—")[1].strip() if "—" in meta["name"] else meta["name"]
            with bed_cols[col_idx]:
                st.markdown(
                    f'<div class="bed-tile {active_cls}">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                    f'<strong style="font-size:0.90rem; color:#FFFFFF;">{meta["bed"]} • {pid}</strong>'
                    f"{badge_html}"
                    f"</div>"
                    f'<div style="font-size:0.78rem; color:#9CA3AF; margin:3px 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{short_label}</div>'
                    f'<div style="font-family:monospace; font-size:0.82rem; color:#F3F4F6;">'
                    f'RR:<b>{p_row["rr_clean"]}</b> | VTe:<b>{int(p_row["vte_clean"])}</b> | PIP:<b>{p_row["pip_clean"]}</b> | Risk:<b>{p_row["prob_random"]}%</b>'
                    f"</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    f"{'✅ Viewing ' if is_active else 'Open '}{meta['bed']}",
                    key=f"btn_{pid}",
                    on_click=set_patient,
                    args=(pid,),
                    use_container_width=True,
                )

selected_pid = st.session_state.selected_pid
profile_meta = PATIENT_PROFILES[selected_pid]
df = cohort_df[cohort_df["patient_id"] == selected_pid].reset_index(drop=True)

with st.container(border=True):
    ctrl1, ctrl2, ctrl3 = st.columns([2.3, 1.5, 1.2])

    with ctrl1:
        selected_min = st.slider(
            "⏱️ 24-Hour Shift Timeline (07:00 AM – 06:59 AM)",
            min_value=15,
            max_value=SHIFT_MINUTES - 1,
            key="selected_min",
        )
        current_row = df.iloc[selected_min]
        shift_clock = current_row["timestamp"].strftime("%I:%M %p")
        is_day_shift = selected_min < 720
        shift_badge = "☀️ DAY SHIFT" if is_day_shift else "🌙 NIGHT SHIFT"
        shift_elapsed = selected_min if is_day_shift else (selected_min - 720)
        st.caption(
            f"**{shift_badge}** • **{shift_clock}** ({shift_elapsed // 60}h {shift_elapsed % 60:02d}m into shift)"
        )

        p_col1, p_col2 = st.columns([1.1, 1.1])
        play_label = "⏸️ Pause" if st.session_state.is_playing else "▶️ Play Shift"
        p_col1.button(play_label, on_click=toggle_play, use_container_width=True)
        p_col2.selectbox(
            "Speed",
            options=[1, 5, 15],
            format_func=lambda x: f"⏩ {x}m / tick",
            key="play_step",
            label_visibility="collapsed",
        )

    with ctrl2:
        st.markdown("**🎬 Scenario Tour Playback**")
        bed_crash_start = int(profile_meta.get("event_start", CRASH_START_MIN))
        artifact_list = profile_meta.get("artifacts", [120])
        artifact_target = int(min(max(15, artifact_list[0] + 1), SHIFT_MINUTES - 1))
        coil_target = int(min(max(15, bed_crash_start + 18), SHIFT_MINUTES - 1))
        crash_target = int(min(max(15, bed_crash_start + 65), SHIFT_MINUTES - 1))

        scenario_stops = [
            ("⏳ Warmup (m45)", 45),
            (f"🛡️ Spike (m{artifact_target})", artifact_target),
            (f"🌀 Coil (m{coil_target})", coil_target),
            (f"🚨 Mid-Shift Drift (m{crash_target})", crash_target),
        ]
        if st.session_state.tour_idx >= len(scenario_stops):
            st.session_state.tour_idx = 0

        t_col1, t_col2 = st.columns([1.45, 1.05])
        with t_col1:
            chosen_stop = st.selectbox(
                "Scenario Stop",
                options=[lbl for lbl, _ in scenario_stops],
                index=st.session_state.tour_idx,
                label_visibility="collapsed",
            )
            chosen_idx = [i for i, (lbl, _) in enumerate(scenario_stops) if lbl == chosen_stop][0]
            if chosen_idx != st.session_state.tour_idx and not st.session_state.tour_running:
                st.session_state.tour_idx = chosen_idx
                st.session_state.selected_min = scenario_stops[chosen_idx][1]
                st.session_state.is_playing = False
                st.rerun()

        with t_col2:
            tour_btn_label = "⏹ Stop" if st.session_state.tour_running else "▶️ Tour"
            if st.button(tour_btn_label, use_container_width=True):
                st.session_state.tour_running = not st.session_state.tour_running
                st.session_state.is_playing = False
                if st.session_state.tour_running:
                    st.session_state.selected_min = scenario_stops[st.session_state.tour_idx][1]
                st.rerun()

        active_stop_lbl, _ = scenario_stops[st.session_state.tour_idx]
        st.caption(f"Stop {st.session_state.tour_idx + 1}/4: **{active_stop_lbl}**")

    with ctrl3:
        beginner_mode = st.toggle("🩺 Plain-English Mode", value=True)
        legacy_fp = int(df.iloc[:CRASH_START_MIN]["legacy_static_alert"].sum())
        deltapulse_fp = int(df.iloc[:CRASH_START_MIN]["pre_ehr_alert"].sum())
        sqi_now = str(current_row.get("sqi_status", "GOOD"))
        st.caption(
            f"🛡️ **False Alarms (Pre-Event):** `{deltapulse_fp}` vs `{legacy_fp}` Legacy\n\n"
            f"📡 **Signal Quality:** `{sqi_now}`"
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
    is_warmup: bool = False,
    warmup_alpha: float = 1.0,
) -> str:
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

    pct_learned = int(round(float(warmup_alpha) * 100))
    if is_warmup:
        sub_text = (
            f"Prior-Guided Base: <b>{base_mean} {unit}</b> ({pct_learned}% learned) • {vel_str}"
            if beginner
            else f"Blended Base: <b>{base_mean} {unit}</b> (α={warmup_alpha:.2f}) • {vel_str} • Z: <b>{z_val:+g} SD</b>"
        )
    else:
        sub_text = (
            f"Baseline: <b>{base_mean} {unit}</b> • {vel_str}"
            if beginner
            else f"4h Mean: <b>{base_mean} {unit}</b> • {vel_str} • Z: <b>{z_val:+g} SD</b>"
        )
    return (
        f'<div class="vital-card {card_cls}">'
        f'<div class="vital-header"><span>{title}</span><span class="{pill_cls}">{pill_txt}</span></div>'
        f'<div class="vital-value">{value_str}</div>'
        f'<div class="vital-sub">{sub_text}</div>'
        f"</div>"
    )


left_col, right_col = st.columns([1.08, 1.42], gap="large")
active_alerts = evaluate_bedside_context(current_row)
suppressed_so_far = int(df.iloc[: selected_min + 1]["artifact_suppressed"].sum())
patient_care_logs = st.session_state.care_logs.get(selected_pid, [])
active_care_mute = is_in_care_mute_window(patient_care_logs, selected_min, window_mins=5)
is_warmup_now = bool(current_row.get("baseline_warmup", False))
warmup_alpha_now = float(current_row.get("warmup_alpha", 1.0))

with left_col:
    if str(current_row.get("sqi_status", "GOOD")) == "CHECK PROBE":
        st.markdown(
            render_status_banner(
                "warning",
                f"📡 CHECK SPO₂ PROBE AT {shift_clock}",
                ["Sudden sensor drop detected; holding last valid SpO₂ to prevent false alarm."],
            ),
            unsafe_allow_html=True,
        )
    elif active_care_mute and current_row["pre_ehr_alert"]:
        st.markdown(
            render_status_banner(
                "info",
                f"🫁 EXPECTED CARE VARIANCE AT {shift_clock}",
                [f"Active RT/airway care window: <b>{active_care_mute}</b> — alert held for 5 min."],
            ),
            unsafe_allow_html=True,
        )
    elif current_row["pre_ehr_alert"] and active_alerts:
        lines = [f"• <b>{a['title']}:</b> {a['signal_read'].replace('`', '')}" for a in active_alerts]
        deduped_cues = list(dict.fromkeys(cue for a in active_alerts for cue in a["bedside_cues"]))
                if beginner_mode and deduped_cues:
            lines.append("<div style='margin-top:6px; font-weight:700; color:#FCA5A5;'>🩺 Bedside Action Check:</div>")
            lines.extend([f"→ {c}" for c in deduped_cues[:3]])
                    
            
