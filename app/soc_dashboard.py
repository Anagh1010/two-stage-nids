"""Phase 6: Interactive 3-Tab Streamlit SOC Alert Dashboard for Two-Stage Hybrid NIDS."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure project root is importable when run via `streamlit run app/soc_dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.cascade import apply_cascade_thresholds
from src.config import (
    ALL_CLASSES,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    RESULTS_METRICS_DIR,
    get_severity,
)

st.set_page_config(
    page_title="Hybrid NIDS — SOC Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, low-noise UI styling (adapts cleanly to both light & dark themes)
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    h1 {
        font-size: 1.65rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
        margin-bottom: 0.15rem !important;
    }
    h2, h3 {
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }
    div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        background-color: rgba(128, 128, 128, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.75;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 600;
    }
    .event-strip {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 8px;
        padding: 0.7rem 1rem;
        background-color: rgba(128, 128, 128, 0.03);
        font-size: 0.88rem;
        line-height: 1.6;
        margin-top: 0.5rem;
    }
    .badge {
        padding: 2px 9px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.76rem;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        display: inline-block;
        border: 1px solid transparent;
    }
    .badge-benign {
        background-color: rgba(16, 185, 129, 0.12);
        color: #10b981;
        border-color: rgba(16, 185, 129, 0.35);
    }
    .badge-known {
        background-color: rgba(239, 68, 68, 0.12);
        color: #ef4444;
        border-color: rgba(239, 68, 68, 0.35);
    }
    .badge-suspected {
        background-color: rgba(225, 29, 72, 0.12);
        color: #f43f5e;
        border-color: rgba(225, 29, 72, 0.35);
    }
    .badge-unknown {
        background-color: rgba(245, 158, 11, 0.12);
        color: #f59e0b;
        border-color: rgba(245, 158, 11, 0.35);
    }
    .meta-sep {
        opacity: 0.35;
        margin: 0 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _style_fig(fig: go.Figure, title: str | None = None) -> go.Figure:
    """Apply clean, minimal Plotly styling."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        title=dict(text=title, font=dict(size=13)) if title else None,
        margin=dict(l=10, r=10, t=36, b=10),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.14)", zeroline=False)
    return fig


@st.cache_data
def load_replay_data(mode: str) -> pd.DataFrame:
    fname = (
        "dashboard_replay_zeroday.parquet"
        if mode == "zeroday"
        else "dashboard_replay_standard.parquet"
    )
    path = DATA_PROCESSED_DIR / fname
    if not path.exists():
        st.error(f"Missing replay cache: {path}. Run `python -m src.explain` first.")
        st.stop()
    return pd.read_parquet(path)


@st.cache_data
def load_json_artifact(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_csv_artifact(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_model_thresholds() -> dict[str, Any]:
    s2_bench = load_json_artifact(str(RESULTS_METRICS_DIR / "stage2_benchmarks.json"))
    cas_eval = load_json_artifact(str(RESULTS_METRICS_DIR / "cascade_evaluation.json"))
    zd_bundle_path = MODELS_DIR / "xgboost_stage1_zeroday_backdoor.joblib"
    zd_joint = {}
    zd_classes = [c for c in ALL_CLASSES if c != "Backdoor"]
    if zd_bundle_path.exists():
        b = joblib.load(zd_bundle_path)
        zd_joint = b.get("joint_ae_thresholds", {})
        zd_classes = b.get("classes", zd_classes)

    std_cas = cas_eval.get("standard_cascade", {})
    std_s1 = {k: v["joint_ae_calibration"]["tau_s1"] for k, v in std_cas.items() if "joint_ae_calibration" in v}
    std_s2 = {k: v["joint_ae_calibration"]["tau_s2"] for k, v in std_cas.items() if "joint_ae_calibration" in v}

    zd_s1 = {k: v["tau_s1"] for k, v in zd_joint.items()}
    zd_s2 = {k: v["tau_s2"] for k, v in zd_joint.items()}
    ae_stats = s2_bench.get("PyTorchAutoencoder", {}).get("benign_val_mse_stats", {})

    return {
        "standard_tau_s1": std_s1,
        "standard_tau_s2": std_s2,
        "zeroday_tau_s1": zd_s1,
        "zeroday_tau_s2": zd_s2,
        "ae_benign_stats": ae_stats,
        "zeroday_classes": zd_classes,
    }


def _status_badge_html(status: str, label: str) -> str:
    if status == "KNOWN_ATTACK":
        return f'<span class="badge badge-known">Known Attack: {label}</span>'
    if status == "SUSPECTED_ATTACK":
        return f'<span class="badge badge-suspected">Suspected Attack: {label}</span>'
    if status == "UNKNOWN_ANOMALY":
        return '<span class="badge badge-unknown">Unknown Anomaly — Potential Zero-Day</span>'
    return '<span class="badge badge-benign">Benign</span>'


def _build_stream_order(df: pd.DataFrame, mode_key: str, seed: int = 42) -> list[int]:
    """Create a realistic shuffled background stream order.

    In Zero-Day Simulation Mode, Backdoor flows are held out of the background stream
    so they only enter when the analyst clicks 'Inject Unseen Backdoor Burst'.
    In Standard Mode, Backdoor is subsampled to its true ~0.7% test prevalence.
    """
    rng = np.random.default_rng(seed)
    is_bd = df["attack_cat"].to_numpy() == "Backdoor"
    non_bd_idx = np.where(~is_bd)[0]
    if mode_key == "zeroday":
        pool = non_bd_idx
    else:
        bd_idx = np.where(is_bd)[0]
        keep_bd = rng.choice(bd_idx, size=min(30, len(bd_idx)), replace=False)
        pool = np.concatenate([non_bd_idx, keep_bd])
    return rng.permutation(pool).tolist()


def _init_session_state(df: pd.DataFrame, mode_key: str, default_s1: float, default_s2: float) -> None:
    if st.session_state.get("active_mode") != mode_key:
        st.session_state["active_mode"] = mode_key
        st.session_state["stream_queue"] = _build_stream_order(df, mode_key, seed=42)
        st.session_state["ingested_indices"] = st.session_state["stream_queue"][:40]
        st.session_state["cursor"] = 40
        st.session_state["is_streaming"] = False
        st.session_state["tau_s1"] = round(float(default_s1), 3)
        st.session_state["tau_conf"] = 0.65
        st.session_state["tau_s2"] = round(float(default_s2), 4)
        st.session_state["injected_count"] = 0


def _evaluate_stream_slice(
    df: pd.DataFrame,
    indices: list[int],
    classes: list[str],
    tau_s1: float,
    tau_conf: float,
    tau_s2: float,
) -> pd.DataFrame:
    sub = df.iloc[indices].copy().reset_index(drop=True)
    res = apply_cascade_thresholds(
        p_attack=sub["p_attack"].to_numpy(),
        best_attack_idx=sub["best_attack_idx"].to_numpy(),
        best_attack_prob=sub["best_attack_prob"].to_numpy(),
        stage2_scores=sub["stage2_mse"].to_numpy(),
        classes=classes,
        tau_s1=tau_s1,
        tau_conf=tau_conf,
        tau_s2=tau_s2,
    )
    sub["event_seq"] = np.arange(1, len(sub) + 1)
    sub["status"] = res["final_status"]
    sub["predicted_label"] = res["final_label"]
    sub["routed_to_stage2"] = res["routed_to_stage2"]
    sub["final_is_attack"] = res["final_is_attack"]

    sevs = []
    top_driver_summary = []
    for i in range(len(sub)):
        st_val = sub.at[i, "status"]
        lbl = sub.at[i, "predicted_label"]
        if st_val in ("KNOWN_ATTACK", "SUSPECTED_ATTACK"):
            sevs.append(
                get_severity(lbl)
                if st_val == "KNOWN_ATTACK"
                else ("High" if float(sub.at[i, "p_attack"]) >= 0.90 else "Medium")
            )
            drivers = json.loads(sub.at[i, "stage1_top3_json"])
            top_driver_summary.append(
                ", ".join(f"{d['feature']} ({d['shap_value']:+.2f})" for d in drivers)
            )
        elif st_val == "UNKNOWN_ANOMALY":
            ratio = float(sub.at[i, "stage2_mse"]) / max(tau_s2, 1e-8)
            sevs.append(get_severity("Unknown Anomaly", anomaly_ratio=ratio))
            drivers = json.loads(sub.at[i, "stage2_top3_json"])
            top_driver_summary.append(
                ", ".join(f"{d['feature']} ({d['share_pct']:.0f}% MSE)" for d in drivers)
            )
        else:
            sevs.append("Low")
            top_driver_summary.append("Within normal behavioral baseline")
    sub["severity"] = sevs
    sub["top_drivers"] = top_driver_summary
    return sub


# ==============================================================================
# Load Artifacts & Sidebar Controls
# ==============================================================================
thr_info = load_model_thresholds()

st.sidebar.markdown("### Control Panel")
sim_mode_label = st.sidebar.radio(
    "Engine Mode",
    options=[
        "Standard 10-Class Mode",
        "Zero-Day Simulation (Backdoor Holdout)",
    ],
    index=0,
    help=(
        "Zero-Day Simulation loads the Stage 1 model trained without Backdoor "
        "flows to demonstrate Stage 2 catching unseen Backdoor bursts live."
    ),
)
mode_key = "zeroday" if "Zero-Day" in sim_mode_label else "standard"
replay_df = load_replay_data(mode_key)
active_classes = (
    thr_info["zeroday_classes"] if mode_key == "zeroday" else ALL_CLASSES
)

s1_thr_map = (
    thr_info["zeroday_tau_s1"] if mode_key == "zeroday" else thr_info["standard_tau_s1"]
)
ae_thr_map = (
    thr_info["zeroday_tau_s2"] if mode_key == "zeroday" else thr_info["standard_tau_s2"]
)

default_s1_2pct = float(s1_thr_map.get("fpr_2pct", 0.50))
default_s1_5pct = float(s1_thr_map.get("fpr_5pct", 0.35))
default_s2_2pct = float(ae_thr_map.get("fpr_2pct", 0.50))
default_s2_5pct = float(ae_thr_map.get("fpr_5pct", 0.25))

_init_session_state(replay_df, mode_key, default_s1_2pct, default_s2_2pct)

st.sidebar.divider()
st.sidebar.markdown("#### Thresholds")
pcol1, pcol2 = st.sidebar.columns(2)
if pcol1.button("Preset: 2% FPR", width="stretch"):
    st.session_state["tau_s1"] = round(default_s1_2pct, 3)
    st.session_state["tau_conf"] = 0.65
    st.session_state["tau_s2"] = round(default_s2_2pct, 4)
if pcol2.button("Preset: 5% FPR", width="stretch"):
    st.session_state["tau_s1"] = round(default_s1_5pct, 3)
    st.session_state["tau_conf"] = 0.65
    st.session_state["tau_s2"] = round(default_s2_5pct, 4)

st.session_state["tau_s1"] = float(np.clip(st.session_state["tau_s1"], 0.05, 0.99))
tau_s1 = st.sidebar.slider(
    "Stage 1 P(Attack) Cutoff (τ_S1)",
    min_value=0.05,
    max_value=0.99,
    step=0.01,
    key="tau_s1",
)
st.session_state["tau_conf"] = float(np.clip(st.session_state["tau_conf"], 0.20, 0.99))
tau_conf = st.sidebar.slider(
    "Stage 1 Confidence Ceiling (τ_conf)",
    min_value=0.20,
    max_value=0.99,
    step=0.01,
    key="tau_conf",
    help="Flows below this max-attack-class confidence route to Stage 2.",
)
ae_max_slider = round(max(float(default_s2_2pct * 10.0), 0.10), 4)
ae_min_slider = round(max(float(default_s2_2pct * 0.1), 0.0005), 5)
ae_step = round(max((ae_max_slider - ae_min_slider) / 200.0, 0.0002), 5)
st.session_state["tau_s2"] = float(
    np.clip(st.session_state["tau_s2"], ae_min_slider, ae_max_slider)
)
tau_s2 = st.sidebar.slider(
    "Stage 2 Autoencoder MSE Cutoff (τ_S2)",
    min_value=ae_min_slider,
    max_value=ae_max_slider,
    step=ae_step,
    format="%.5f",
    key="tau_s2",
)

# Show live pool trade-off summary in sidebar
pool_eval = apply_cascade_thresholds(
    p_attack=replay_df["p_attack"].to_numpy(),
    best_attack_idx=replay_df["best_attack_idx"].to_numpy(),
    best_attack_prob=replay_df["best_attack_prob"].to_numpy(),
    stage2_scores=replay_df["stage2_mse"].to_numpy(),
    classes=active_classes,
    tau_s1=tau_s1,
    tau_conf=tau_conf,
    tau_s2=tau_s2,
)
y_pool_bin = replay_df["label"].to_numpy()
pool_dr = float(pool_eval["final_is_attack"][y_pool_bin == 1].mean())
pool_fpr = float(pool_eval["final_is_attack"][y_pool_bin == 0].mean())
st.sidebar.caption(
    f"Replay pool: DR `{pool_dr*100:.1f}%` · Benign FPR `{pool_fpr*100:.2f}%`"
)

st.sidebar.divider()
st.sidebar.markdown("#### Stream Playback")
playback_ms = st.sidebar.slider(
    "Delay (ms / tick)", min_value=10, max_value=500, value=150, step=10
)
batch_step = st.sidebar.slider("Flows per Tick", min_value=1, max_value=25, value=5, step=1)

c_play, c_step, c_reset = st.sidebar.columns(3)
if c_play.button(
    "Pause" if st.session_state["is_streaming"] else "Stream",
    width="stretch",
):
    st.session_state["is_streaming"] = not st.session_state["is_streaming"]
    st.rerun()

if c_step.button("Step", width="stretch"):
    cur = st.session_state["cursor"]
    q = st.session_state["stream_queue"]
    nxt = q[cur : cur + batch_step]
    if nxt:
        st.session_state["ingested_indices"].extend(nxt)
        st.session_state["cursor"] = cur + len(nxt)

if c_reset.button("Reset", width="stretch"):
    st.session_state["is_streaming"] = False
    st.session_state["stream_queue"] = _build_stream_order(replay_df, mode_key, seed=42)
    st.session_state["ingested_indices"] = st.session_state["stream_queue"][:40]
    st.session_state["cursor"] = 40
    st.session_state["injected_count"] = 0

burst_btn_label = (
    "Inject Unseen Backdoor Burst (+25)"
    if mode_key == "zeroday"
    else "Inject Backdoor Burst (+25)"
)
if st.sidebar.button(
    burst_btn_label,
    width="stretch",
    type="primary",
):
    bd_indices = np.where(replay_df["attack_cat"].to_numpy() == "Backdoor")[0]
    if len(bd_indices) > 0:
        rng = np.random.default_rng(int(time.time()) % 100000)
        burst = rng.choice(bd_indices, size=min(25, len(bd_indices)), replace=False).tolist()
        st.session_state["ingested_indices"].extend(burst)
        st.session_state["injected_count"] = st.session_state.get("injected_count", 0) + len(burst)

# Header
st.title("Hybrid NIDS — SOC Dashboard")
st.caption(
    f"Mode: {sim_mode_label} · Stage 1: XGBoost + TreeSHAP · "
    "Stage 2: Benign-Only Autoencoder + Per-Feature MSE"
)

# Evaluate currently ingested stream rows with live thresholds
stream_df = _evaluate_stream_slice(
    replay_df,
    st.session_state["ingested_indices"],
    active_classes,
    tau_s1,
    tau_conf,
    tau_s2,
)

tab1, tab2, tab3 = st.tabs(
    [
        "Live Stream",
        "Alert Inspector (XAI)",
        "Benchmarks & Limitations",
    ]
)

# ==============================================================================
# TAB 1 — Live Flow Stream & Alert Feed
# ==============================================================================
with tab1:
    total_flows = len(stream_df)
    n_known = int(stream_df["status"].isin(["KNOWN_ATTACK", "SUSPECTED_ATTACK"]).sum())
    n_unknown = int((stream_df["status"] == "UNKNOWN_ANOMALY").sum())
    n_benign_true = int((stream_df["label"] == 0).sum())
    n_fp = int(((stream_df["label"] == 0) & (stream_df["final_is_attack"])).sum())
    obs_fpr = (n_fp / n_benign_true * 100.0) if n_benign_true > 0 else 0.0
    alerts_per_sec = (
        ((n_known + n_unknown) / max(total_flows, 1)) * (batch_step / (playback_ms / 1000.0))
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ingested Flows", f"{total_flows:,}")
    k2.metric("Stage 1 Alerts", f"{n_known:,}")
    k3.metric(
        "Stage 2 Anomalies",
        f"{n_unknown:,}",
        delta=f"+{st.session_state.get('injected_count', 0)} injected"
        if st.session_state.get("injected_count", 0) > 0
        else None,
    )
    k4.metric("Observed Benign FPR", f"{obs_fpr:.2f}%", delta=f"{alerts_per_sec:.1f} alerts/s")

    # Latest event highlight strip
    latest = stream_df.iloc[-1]
    st.markdown(
        '<div class="event-strip">'
        f"<strong>Latest Flow #{int(latest['event_seq'])}</strong> "
        f"(<code>{latest['proto']}</code> / <code>{latest['service']}</code> / "
        f"<code>{latest['state']}</code> / <code>{int(latest['sbytes']):,} B</code>)"
        '<span class="meta-sep">|</span>'
        + _status_badge_html(latest["status"], latest["predicted_label"])
        + '<span class="meta-sep">|</span>'
        f"Severity: <code>{latest['severity']}</code>"
        '<span class="meta-sep">|</span>'
        f"Drivers: {latest['top_drivers']}"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("")

    # Rolling Timeline Chart
    c_chart, c_pie = st.columns([2.2, 1])
    with c_chart:
        win = max(1, len(stream_df) // 25)
        tl_df = stream_df.copy()
        tl_df["window"] = (tl_df["event_seq"] - 1) // win + 1
        tl_counts = (
            tl_df.groupby(["window", "predicted_label"]).size().reset_index(name="flows")
        )
        color_map = {
            "Normal": "#10b981",
            "Unknown Anomaly": "#f59e0b",
            "Generic": "#ef4444",
            "Exploits": "#dc2626",
            "DoS": "#b91c1c",
            "Fuzzers": "#f87171",
            "Reconnaissance": "#fb923c",
            "Analysis": "#a855f7",
            "Backdoor": "#e11d48",
            "Shellcode": "#be123c",
            "Worms": "#9f1239",
        }
        fig_tl = px.bar(
            tl_counts,
            x="window",
            y="flows",
            color="predicted_label",
            color_discrete_map=color_map,
            labels={"window": f"Window ({win} flows/bin)", "flows": "Flows"},
            height=300,
        )
        _style_fig(fig_tl, "Detected Categories Over Stream")
        fig_tl.update_layout(legend_title=None)
        st.plotly_chart(fig_tl, width="stretch")

    with c_pie:
        status_counts = stream_df["status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        fig_pie = px.pie(
            status_counts,
            names="Status",
            values="Count",
            color="Status",
            color_discrete_map={
                "BENIGN": "#10b981",
                "KNOWN_ATTACK": "#ef4444",
                "SUSPECTED_ATTACK": "#f43f5e",
                "UNKNOWN_ANOMALY": "#f59e0b",
            },
            hole=0.52,
            height=300,
        )
        _style_fig(fig_pie, "Cascade Decision Split")
        st.plotly_chart(fig_pie, width="stretch")

    # Filterable Alert Table
    st.subheader("Live Alert Feed")
    f1, f2 = st.columns([2, 1])
    status_filter = f1.multiselect(
        "Filter by Status",
        options=["KNOWN_ATTACK", "SUSPECTED_ATTACK", "UNKNOWN_ANOMALY", "BENIGN"],
        default=["KNOWN_ATTACK", "SUSPECTED_ATTACK", "UNKNOWN_ANOMALY", "BENIGN"],
    )
    sev_filter = f2.multiselect(
        "Filter by Severity",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    filtered_feed = stream_df[
        stream_df["status"].isin(status_filter) & stream_df["severity"].isin(sev_filter)
    ].iloc[::-1]

    display_cols = [
        "event_seq",
        "status",
        "predicted_label",
        "severity",
        "attack_cat",
        "proto",
        "service",
        "state",
        "p_attack",
        "stage2_mse",
        "top_drivers",
    ]
    st.dataframe(
        filtered_feed[display_cols].rename(
            columns={
                "event_seq": "Flow #",
                "status": "Alert Status",
                "predicted_label": "Predicted Label",
                "severity": "Severity",
                "attack_cat": "Ground Truth",
                "p_attack": "P(Attack)",
                "stage2_mse": "Stage 2 MSE",
                "top_drivers": "Top-3 XAI Drivers",
            }
        ),
        width="stretch",
        height=340,
        hide_index=True,
    )

# ==============================================================================
# TAB 2 — Alert Explainability Inspector (XAI)
# ==============================================================================
with tab2:
    st.subheader("Incident Deep Dive & Per-Alert XAI Attribution")

    alerts_only = stream_df[stream_df["status"] != "BENIGN"]
    inspect_pool = alerts_only if len(alerts_only) > 0 else stream_df

    quick_filter = st.radio(
        "Quick Selection Pool",
        ["All Active Alerts", "Unknown Anomalies (Stage 2)", "Known Attacks (Stage 1)", "All Flows"],
        horizontal=True,
    )
    if quick_filter == "Unknown Anomalies (Stage 2)":
        cand = stream_df[stream_df["status"] == "UNKNOWN_ANOMALY"]
    elif quick_filter == "Known Attacks (Stage 1)":
        cand = stream_df[stream_df["status"].isin(["KNOWN_ATTACK", "SUSPECTED_ATTACK"])]
    elif quick_filter == "All Active Alerts":
        cand = inspect_pool
    else:
        cand = stream_df

    if len(cand) == 0:
        st.info("No flows match this filter yet. Step the stream, adjust thresholds, or inject a Backdoor burst.")
    else:
        options = cand["event_seq"].tolist()[::-1]
        selected_seq = st.selectbox(
            "Select Flow Event to Inspect",
            options=options,
            format_func=lambda s: (
                f"Flow #{s} — {stream_df.loc[stream_df['event_seq']==s, 'status'].values[0]} "
                f"({stream_df.loc[stream_df['event_seq']==s, 'predicted_label'].values[0]}) "
                f"[Truth: {stream_df.loc[stream_df['event_seq']==s, 'attack_cat'].values[0]}]"
            ),
        )
        row = stream_df[stream_df["event_seq"] == selected_seq].iloc[0]

        st.markdown(
            '<div class="event-strip">'
            + _status_badge_html(row["status"], row["predicted_label"])
            + '<span class="meta-sep">|</span>'
            f"Severity: <code>{row['severity']}</code>"
            '<span class="meta-sep">|</span>'
            f"Ground Truth: <code>{row['attack_cat']}</code>"
            '<span class="meta-sep">|</span>'
            f"Routed to Stage 2: <code>{bool(row['routed_to_stage2'])}</code>"
            "</div>",
            unsafe_allow_html=True,
        )

        # Decision Boundary Telemetry
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            probs_dict = json.loads(row["stage1_probs_json"])
            prob_df = pd.DataFrame(
                {"Class": list(probs_dict.keys()), "Probability": list(probs_dict.values())}
            ).sort_values("Probability", ascending=True)
            fig_prob = px.bar(
                prob_df,
                x="Probability",
                y="Class",
                orientation="h",
                color="Probability",
                color_continuous_scale="Reds",
                range_x=[0, 1],
                height=310,
            )
            fig_prob.add_vline(
                x=tau_conf,
                line_dash="dash",
                line_color="#64748b",
                annotation_text=f"τ_conf={tau_conf:.2f}",
            )
            _style_fig(fig_prob, f"Stage 1 Class Probabilities (P(Attack)={row['p_attack']:.3f})")
            fig_prob.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_prob, width="stretch")

        with col_s2:
            mse_val = float(row["stage2_mse"])
            ae_stats = thr_info.get("ae_benign_stats", {})
            ref_max = max(mse_val * 1.35, tau_s2 * 2.2, 0.5)
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=mse_val,
                    number={"valueformat": ".4f"},
                    delta={
                        "reference": tau_s2,
                        "valueformat": ".4f",
                        "increasing": {"color": "#ef4444"},
                        "decreasing": {"color": "#10b981"},
                    },
                    title={"text": f"Stage 2 MSE vs. τ_S2 ({tau_s2:.4f})", "font": {"size": 13}},
                    gauge={
                        "axis": {"range": [0, ref_max]},
                        "bar": {"color": "#f59e0b" if mse_val > tau_s2 else "#10b981"},
                        "steps": [
                            {"range": [0, tau_s2], "color": "rgba(16, 185, 129, 0.14)"},
                            {"range": [tau_s2, ref_max], "color": "rgba(239, 68, 68, 0.14)"},
                        ],
                        "threshold": {
                            "line": {"color": "#ef4444", "width": 3},
                            "thickness": 0.85,
                            "value": tau_s2,
                        },
                    },
                )
            )
            fig_gauge.update_layout(
                height=310,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=20, r=20, t=45, b=10),
            )
            st.plotly_chart(fig_gauge, width="stretch")
            if ae_stats:
                st.caption(
                    f"Benign Val Baseline — Median: `{ae_stats.get('median', 0):.4f}` · "
                    f"P95: `{ae_stats.get('p95', 0):.4f}` · P98: `{ae_stats.get('p98', 0):.4f}` · "
                    f"P99: `{ae_stats.get('p99', 0):.4f}`"
                )

        # Primary Feature Drivers (Stage 1 TreeSHAP vs Stage 2 MSE)
        st.markdown("#### Primary Feature Drivers")
        if row["status"] in ("KNOWN_ATTACK", "SUSPECTED_ATTACK"):
            drivers = json.loads(row["stage1_top3_json"])
            drv_df = pd.DataFrame(drivers)
            drv_df["raw_value"] = drv_df["raw_value"].astype(str)
            dcol1, dcol2 = st.columns([1.2, 1.5])
            with dcol1:
                fig_drv = px.bar(
                    drv_df.iloc[::-1],
                    x="shap_value",
                    y="feature",
                    orientation="h",
                    color_discrete_sequence=["#ef4444"],
                    height=230,
                )
                _style_fig(fig_drv, f"Top-3 TreeSHAP Drivers ({row['predicted_label']})")
                st.plotly_chart(fig_drv, width="stretch")
            with dcol2:
                st.dataframe(
                    drv_df.rename(
                        columns={
                            "feature": "Telemetry Feature",
                            "raw_value": "Observed Value",
                            "shap_value": "SHAP Impact",
                            "description": "Analyst Explanation",
                        }
                    )[["Telemetry Feature", "Observed Value", "SHAP Impact", "Analyst Explanation"]],
                    width="stretch",
                    hide_index=True,
                )
        else:
            drivers = json.loads(row["stage2_top3_json"])
            drv_df = pd.DataFrame(drivers)
            drv_df["raw_value"] = drv_df["raw_value"].astype(str)
            drv_df["benign_median"] = drv_df["benign_median"].apply(
                lambda v: "N/A (categorical)" if pd.isna(v) else f"{float(v):.4f}"
            )
            dcol1, dcol2 = st.columns([1.2, 1.5])
            with dcol1:
                fig_drv = px.bar(
                    drv_df.iloc[::-1],
                    x="mse_contribution",
                    y="feature",
                    orientation="h",
                    color_discrete_sequence=["#f59e0b"],
                    height=230,
                )
                _style_fig(fig_drv, "Top-3 Autoencoder MSE Deviation Features")
                st.plotly_chart(fig_drv, width="stretch")
            with dcol2:
                st.dataframe(
                    drv_df.rename(
                        columns={
                            "feature": "Telemetry Feature",
                            "raw_value": "Observed Value",
                            "benign_median": "Benign Median",
                            "mse_contribution": "Squared Error",
                            "share_pct": "Error Share (%)",
                            "description": "Analyst Explanation",
                        }
                    )[
                        [
                            "Telemetry Feature",
                            "Observed Value",
                            "Benign Median",
                            "Squared Error",
                            "Error Share (%)",
                            "Analyst Explanation",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

        # Full 49-feature telemetry inspector
        with st.expander("Complete Flow Telemetry Footprint (49 Features)"):
            excluded_meta = {
                "attack_cat",
                "label",
                "test_row_idx",
                "p_attack",
                "best_attack_idx",
                "best_attack_family",
                "best_attack_prob",
                "stage2_mse",
                "stage1_probs_json",
                "stage1_top3_json",
                "stage2_top3_json",
                "event_seq",
                "status",
                "predicted_label",
                "routed_to_stage2",
                "final_is_attack",
                "severity",
                "top_drivers",
            }
            feat_items = [
                {"Feature": k, "Value": str(row[k])}
                for k in stream_df.columns
                if k not in excluded_meta
            ]
            st.dataframe(pd.DataFrame(feat_items), width="stretch", hide_index=True)

# ==============================================================================
# TAB 3 — Model Benchmarks & System Limitations
# ==============================================================================
with tab3:
    st.subheader("Stage 1 Supervised Benchmarking Suite")
    s1_mc_df = load_csv_artifact(str(RESULTS_METRICS_DIR / "stage1_multiclass_summary.csv"))
    s1_bin_df = load_csv_artifact(str(RESULTS_METRICS_DIR / "stage1_binary_summary.csv"))
    s1_full = load_json_artifact(str(RESULTS_METRICS_DIR / "stage1_benchmarks.json"))
    s2_df = load_csv_artifact(str(RESULTS_METRICS_DIR / "stage2_summary.csv"))
    cas_df = load_csv_artifact(str(RESULTS_METRICS_DIR / "cascade_comparison.csv"))
    recal_df = load_csv_artifact(str(RESULTS_METRICS_DIR / "target_recalibration.csv"))
    zd_df = load_csv_artifact(str(RESULTS_METRICS_DIR / "zero_day_summary.csv"))
    smote_json = load_json_artifact(str(RESULTS_METRICS_DIR / "smote_ablation.json"))
    audit_json = load_json_artifact(str(RESULTS_METRICS_DIR / "data_audit.json"))

    if not s1_mc_df.empty:
        st.markdown("#### 10-Class Multiclass Benchmarks (Validation & Official Test)")
        st.dataframe(s1_mc_df, width="stretch", hide_index=True)

        fig_s1 = px.bar(
            s1_mc_df.melt(
                id_vars="Model",
                value_vars=["Val_Macro_F1", "Test_Macro_F1", "Test_Weighted_F1"],
                var_name="Metric",
                value_name="Score",
            ),
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            height=320,
        )
        _style_fig(fig_s1, "Stage 1 Multiclass F1 (Validation vs. Official Test)")
        st.plotly_chart(fig_s1, width="stretch")

    if not s1_bin_df.empty:
        st.markdown("#### Binary Detection Benchmarks (Default 0.50 & FPR-Budget Tuned)")
        st.dataframe(s1_bin_df, width="stretch", hide_index=True)

    # Interactive 10x10 Confusion Matrix
    if "multiclass" in s1_full and "XGBoost" in s1_full["multiclass"]:
        st.markdown("#### Interactive 10×10 Confusion Matrix (Stage 1 XGBoost)")
        cm_col1, cm_col2 = st.columns(2)
        cm_split = cm_col1.radio("Partition", ["test", "val"], horizontal=True)
        cm_norm = cm_col2.checkbox("Row-Normalize (%)", value=True)
        cm_raw = np.array(s1_full["multiclass"]["XGBoost"][cm_split]["confusion_matrix"])
        if cm_norm:
            cm_vals = cm_raw / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1) * 100.0
            txt_fmt = ".1f"
            z_title = "Recall (%)"
        else:
            cm_vals = cm_raw
            txt_fmt = "d"
            z_title = "Count"

        fig_cm = px.imshow(
            cm_vals,
            x=ALL_CLASSES,
            y=ALL_CLASSES,
            text_auto=txt_fmt,
            color_continuous_scale="Blues",
            labels={"x": "Predicted Class", "y": "True Class", "color": z_title},
            height=500,
        )
        _style_fig(fig_cm, f"XGBoost 10×10 Confusion Matrix ({cm_split.upper()} split)")
        st.plotly_chart(fig_cm, width="stretch")

    st.divider()
    c_s2, c_cas = st.columns(2)
    with c_s2:
        st.markdown("#### Stage 2 Benign-Only Anomaly Detectors")
        if not s2_df.empty:
            st.dataframe(s2_df, width="stretch", hide_index=True)
    with c_cas:
        st.markdown("#### End-to-End Additive Cascade vs. Stage 1 Alone (Joint Val FPR Budget)")
        if not cas_df.empty:
            st.dataframe(cas_df, width="stretch", hide_index=True)

    if not recal_df.empty:
        st.markdown("#### Target-Domain Threshold Recalibration (50/50 Stratified Test Split)")
        st.caption(
            "Thresholds (τ_S1, τ_S2) recalibrated on 50% of official test (no model retraining) "
            "and evaluated on the strictly untouched remaining 50% — consistent with threshold "
            "shift under UNSW-NB15's train/test distribution shift."
        )
        st.dataframe(recal_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Controlled 4-Family Zero-Day Holdout Results")
    if not zd_df.empty:
        st.dataframe(zd_df, width="stretch", hide_index=True)
        fig_zd = px.bar(
            zd_df.melt(
                id_vars="Holdout_Family",
                value_vars=[
                    "AE_AUROC_vs_Normal",
                    "IF_AUROC_vs_Normal",
                ],
                var_name="Detector",
                value_name="AUROC",
            ),
            x="Holdout_Family",
            y="AUROC",
            color="Detector",
            barmode="group",
            height=320,
        )
        _style_fig(fig_zd, "Zero-Day Discrimination vs. Normal Traffic (Autoencoder vs. Isolation Forest)")
        st.plotly_chart(fig_zd, width="stretch")

    if smote_json:
        st.markdown("#### Controlled SMOTE Ablation (Training Fold Only)")
        cw = smote_json["class_weighted_xgboost"]
        sm = smote_json["smote_xgboost"]
        ab_df = pd.DataFrame(
            [
                {
                    "Strategy": "Class-Weighted XGBoost (Primary)",
                    "Val Macro-F1": round(cw["val_macro_f1"], 4),
                    "Test Macro-F1": round(cw["test_macro_f1"], 4),
                    "Test MCC": round(cw["test_mcc"], 4),
                    "Test Binary FPR": round(cw["test_fpr"], 4),
                    "Backdoor Recall": round(cw["rare_class_test_recall"]["Backdoor"], 4),
                    "Shellcode Recall": round(cw["rare_class_test_recall"]["Shellcode"], 4),
                    "Worms Recall": round(cw["rare_class_test_recall"]["Worms"], 4),
                },
                {
                    "Strategy": "SMOTE-Oversampled XGBoost (Ablation)",
                    "Val Macro-F1": round(sm["val_macro_f1"], 4),
                    "Test Macro-F1": round(sm["test_macro_f1"], 4),
                    "Test MCC": round(sm["test_mcc"], 4),
                    "Test Binary FPR": round(sm["test_fpr"], 4),
                    "Backdoor Recall": round(sm["rare_class_test_recall"]["Backdoor"], 4),
                    "Shellcode Recall": round(sm["rare_class_test_recall"]["Shellcode"], 4),
                    "Worms Recall": round(sm["rare_class_test_recall"]["Worms"], 4),
                },
            ]
        )
        st.dataframe(ab_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### System Boundaries, Limitations & Future Extensions")
    overlap_note = (
        f"Exact feature-vector overlap between official train and test is "
        f"`{audit_json.get('train_test_exact_overlap_rows', 0):,}` rows "
        f"(`{audit_json.get('train_test_exact_overlap_rows', 0)/82332*100:.2f}%` of test), "
        "and test contains unseen connection states (`ACC`, `CLO`)."
        if audit_json
        else ""
    )
    st.markdown(
        f"""
        - **Overlapping Attack Families:** `Analysis`, `Backdoor`, `DoS`, and `Exploits` share similar flow statistics, making fine-grained 10-class separation harder than binary detection.
        - **Train/Test Partition Shift & Overlap:** Official UNSW-NB15 splits shift in class prior (`Normal`: 31.9% train vs. 44.9% test). {overlap_note}
        - **Subtle Anomaly Detection Limits:** Low-rate `Fuzzers` closely mimic normal connection telemetry, yielding modest Stage 2 recall under strict low-FPR budgets.
        - **Severe Class Imbalance:** `Worms` has only 130 training / 44 test flows and is intentionally excluded from zero-day holdout benchmarking due to high metric variance.
        - **Lab Telemetry & Batch Replay:** Traffic originates from a 2015 IXIA PerfectStorm cyber-range without TLS 1.3 payload inspection, and this prototype replays pre-extracted flow records rather than sniffing a live NIC.
        - **Future Work:** Live Zeek/CICFlowMeter + Kafka + FastAPI ingestion, concept-drift monitoring (`river` / Evidently AI), multi-host Graph Neural Networks (GNNs), and adversarial evasion testing.
        """
    )

# ==============================================================================
# Auto-advance stream if streaming is active
# ==============================================================================
if st.session_state["is_streaming"]:
    cur = st.session_state["cursor"]
    q = st.session_state["stream_queue"]
    if cur < len(q):
        nxt = q[cur : cur + batch_step]
        st.session_state["ingested_indices"].extend(nxt)
        st.session_state["cursor"] = cur + len(nxt)
        time.sleep(playback_ms / 1000.0)
        st.rerun()
    else:
        st.session_state["is_streaming"] = False
