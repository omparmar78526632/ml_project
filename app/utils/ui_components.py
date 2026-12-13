"""
Centralized Stripe / Vercel Light Design System & Reusable UI Components
for the RT-IoT2022 Network Intrusion Detection & ML Benchmarking Dashboard.
Strictly Light Mode (#F8FAFC canvas, #FFFFFF surfaces, #0F172A slate text).
"""

from html import escape
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# CENTRALIZED LIGHT THEME TOKENS (STRIPE / VERCEL LIGHT)
# -----------------------------------------------------------------------------
LIGHT_THEME: Dict[str, str] = {
    "bg_app": "#F8FAFC",
    "bg_card": "#FFFFFF",
    "bg_subtle": "#F1F5F9",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "shadow": "0 1px 3px rgba(15, 23, 42, 0.06)",
    "text_primary": "#0F172A",
    "text_secondary": "#334155",
    "text_muted": "#475569",
    "text_dim": "#64748B",
    "accent_blue": "#2563EB",
    "accent_blue_hover": "#1D4ED8",
    "accent_blue_soft": "#EFF6FF",
    "emerald": "#059669",
    "emerald_bg": "#ECFDF5",
    "emerald_border": "#A7F3D0",
    "crimson": "#DC2626",
    "crimson_bg": "#FEF2F2",
    "crimson_border": "#FECACA",
    "amber": "#D97706",
    "amber_bg": "#FFFBEB",
    "amber_border": "#FDE68A",
}

# Export alias for compatibility
SOC_THEME = LIGHT_THEME

BENIGN_TRAFFIC_CLASSES = {"MQTT_Publish", "Thing_Speak", "Wipro_bulb"}

ATTACK_PLAIN_ENGLISH: Dict[str, str] = {
    "DOS_SYN_Hping": "High-rate TCP SYN flood exhausting target connection tables",
    "DDOS_Slowloris": "Slow HTTP connection flood holding web sockets open",
    "Metasploit_Brute_Force_SSH": "Automated SSH password brute-force intrusion attempt",
    "ARP_poisioning": "LAN ARP spoofing intercepting gateway traffic",
    "NMAP_TCP_scan": "Active TCP port scan mapping listening services",
    "NMAP_UDP_SCAN": "Stateless UDP port discovery sweep",
    "NMAP_XMAS_TREE_SCAN": "Stealth TCP scan setting FIN, PSH, and URG flags",
    "NMAP_FIN_SCAN": "Stealth FIN probe identifying open ports",
    "NMAP_OS_DETECTION": "TCP stack fingerprinting to infer target OS",
    "MQTT_Publish": "Normal IoT broker telemetry publishing",
    "Thing_Speak": "Normal ThingSpeak cloud sensor sync",
    "Wipro_bulb": "Normal smart-bulb control traffic",
}


def inject_custom_css() -> None:
    """Inject clean Stripe/Vercel Light stylesheet overriding all Streamlit controls."""
    t = LIGHT_THEME
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {{
        color-scheme: light !important;
        --bg-app: {t['bg_app']};
        --bg-card: {t['bg_card']};
        --border-subtle: {t['border']};
        --text-primary: {t['text_primary']};
        --text-muted: {t['text_muted']};
        --accent-blue: {t['accent_blue']};
    }}

    /* Global Light Canvas */
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
        background-color: {t['bg_app']} !important;
        color: {t['text_primary']} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }}

    header[data-testid="stHeader"] {{
        background: transparent !important;
        border-bottom: none !important;
    }}

    [data-testid="stToolbar"], [data-testid="stDecoration"] {{
        color: {t['text_muted']} !important;
    }}

    .block-container {{
        padding-top: 3.5rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1460px;
    }}

    h1, h2, h3, h4, h5, p, span, label, div {{
        color: inherit;
    }}

    h1, h2, h3, h4, h5 {{
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        color: {t['text_primary']} !important;
        letter-spacing: -0.02em;
    }}

    code, pre, .mono {{
        font-family: 'JetBrains Mono', monospace !important;
    }}

    code {{
        background-color: {t['bg_subtle']} !important;
        color: {t['text_primary']} !important;
        border: 1px solid {t['border']};
        border-radius: 5px;
        padding: 1px 5px;
        font-size: 0.82em;
    }}

    /* Top Header Row */
    .light-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        background: {t['bg_card']};
        border: 1px solid {t['border']};
        border-radius: 12px;
        padding: 12px 18px;
        box-shadow: {t['shadow']};
        margin-bottom: 14px;
    }}

    .light-topbar-left {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }}

    .light-logo-box {{
        width: 34px;
        height: 34px;
        border-radius: 8px;
        background: {t['accent_blue_soft']};
        border: 1px solid #BFDBFE;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.05rem;
        flex-shrink: 0;
    }}

    .light-topbar-title {{
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: 1.18rem;
        font-weight: 700;
        color: {t['text_primary']};
        margin: 0;
        line-height: 1.2;
    }}

    .light-chip {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 500;
        color: {t['text_muted']};
        background: {t['bg_subtle']};
        border: 1px solid {t['border']};
        border-radius: 9999px;
        padding: 4px 10px;
        white-space: nowrap;
    }}

    .light-ready-badge {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        color: {t['emerald']};
        background: {t['emerald_bg']};
        border: 1px solid {t['emerald_border']};
        border-radius: 9999px;
        padding: 5px 12px;
        white-space: nowrap;
    }}

    .light-dot-green {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: {t['emerald']};
    }}

    /* Cards & Surfaces */
    .light-card {{
        background: {t['bg_card']};
        border: 1px solid {t['border']};
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: {t['shadow']};
        margin-bottom: 14px;
    }}

    .light-kpi-card {{
        background: {t['bg_card']};
        border: 1px solid {t['border']};
        border-radius: 12px;
        padding: 16px 18px;
        min-height: 108px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: {t['shadow']};
    }}

    .light-kpi-label {{
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {t['text_muted']};
    }}

    .light-kpi-val {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: {t['text_primary']};
        margin: 6px 0 4px 0;
        line-height: 1.2;
    }}

    .light-kpi-sub {{
        font-size: 0.76rem;
        color: {t['text_dim']};
    }}

    /* Soft Semantic Pills */
    .pill-benign {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 2px 9px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        color: {t['emerald']};
        background: {t['emerald_bg']};
        border: 1px solid {t['emerald_border']};
        white-space: nowrap;
    }}

    .pill-attack {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 2px 9px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        color: {t['crimson']};
        background: {t['crimson_bg']};
        border: 1px solid {t['crimson_border']};
        white-space: nowrap;
    }}

    .pill-amber {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 2px 9px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        color: {t['amber']};
        background: {t['amber_bg']};
        border: 1px solid {t['amber_border']};
        white-space: nowrap;
    }}

    .pill-blue {{
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 2px 9px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
        color: {t['accent_blue']};
        background: {t['accent_blue_soft']};
        border: 1px solid #BFDBFE;
        white-space: nowrap;
    }}

    /* Insight & Diagnostic Banners */
    .light-insight-card {{
        background: {t['bg_card']};
        border: 1px solid {t['border']};
        border-left: 4px solid {t['accent_blue']};
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: {t['shadow']};
        margin: 14px 0 18px 0;
    }}

    .light-insight-card ul {{
        margin: 8px 0 0 0;
        padding-left: 18px;
    }}

    .light-insight-card li {{
        color: {t['text_secondary']};
        font-size: 0.87rem;
        line-height: 1.55;
        margin-bottom: 5px;
    }}

    .light-amber-banner {{
        background: {t['amber_bg']};
        border: 1px solid {t['amber_border']};
        border-radius: 10px;
        padding: 12px 16px;
        margin: 10px 0 14px 0;
        color: #92400E;
        font-size: 0.84rem;
        line-height: 1.5;
    }}

    .light-verdict-card {{
        background: linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 100%);
        border: 1px solid #BFDBFE;
        border-radius: 12px;
        padding: 18px 22px;
        box-shadow: {t['shadow']};
        margin-bottom: 16px;
    }}

    .light-section-head {{
        margin: 18px 0 10px 0;
    }}

    .light-section-title {{
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: {t['text_primary']};
    }}

    .light-section-sub {{
        font-size: 0.83rem;
        color: {t['text_muted']};
        margin-top: 2px;
    }}

    /* Force Light Styling on Streamlit Native Widgets */
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p {{
        color: {t['text_secondary']} !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
    }}

    div[data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    .stNumberInput input,
    .stTextInput input {{
        background-color: {t['bg_card']} !important;
        color: {t['text_primary']} !important;
        border-color: {t['border_strong']} !important;
        border-radius: 8px !important;
    }}

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] svg {{
        color: {t['text_primary']} !important;
        fill: {t['text_muted']} !important;
    }}

    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[data-baseweb="menu"],
    ul[role="listbox"],
    ul[data-testid="stSelectboxVirtualDropdown"],
    div[data-baseweb="popover"] ul {{
        background-color: {t['bg_card']} !important;
        border: 1px solid {t['border']} !important;
        color: {t['text_primary']} !important;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.08) !important;
    }}

    li[role="option"],
    [role="option"],
    [role="option"] > div,
    [role="option"] span,
    [role="option"] p {{
        background-color: transparent !important;
        color: {t['text_primary']} !important;
    }}

    li[role="option"],
    [role="option"] {{
        background-color: {t['bg_card']} !important;
        color: {t['text_primary']} !important;
    }}

    ul[data-baseweb="menu"] li:hover,
    li[role="option"]:hover,
    [role="option"]:hover,
    li[role="option"][aria-selected="true"],
    [role="option"][aria-selected="true"],
    [data-highlighted="true"] {{
        background-color: {t['accent_blue_soft']} !important;
        color: {t['accent_blue_hover']} !important;
    }}

    ul[data-baseweb="menu"] li:hover *,
    li[role="option"]:hover *,
    [role="option"]:hover *,
    li[role="option"][aria-selected="true"] *,
    [role="option"][aria-selected="true"] *,
    [data-highlighted="true"] * {{
        color: {t['accent_blue_hover']} !important;
        background-color: transparent !important;
    }}

    span[data-baseweb="tag"] {{
        background-color: {t['accent_blue_soft']} !important;
        border: 1px solid #BFDBFE !important;
        color: {t['accent_blue_hover']} !important;
    }}

    span[data-baseweb="tag"] span,
    span[data-baseweb="tag"] svg {{
        color: {t['accent_blue_hover']} !important;
        fill: {t['accent_blue_hover']} !important;
    }}

    /* Radio Navigation Pills */
    div[role="radiogroup"] {{
        background: {t['bg_card']};
        border: 1px solid {t['border']};
        border-radius: 10px;
        padding: 5px 8px;
        box-shadow: {t['shadow']};
    }}

    div[role="radiogroup"] label {{
        padding: 4px 10px !important;
        border-radius: 7px !important;
    }}

    div[role="radiogroup"] label p {{
        color: {t['text_primary']} !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }}

    /* File Uploader */
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {t['bg_card']} !important;
        border: 1.5px dashed {t['border_strong']} !important;
        border-radius: 10px !important;
        color: {t['text_primary']} !important;
    }}

    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span {{
        color: {t['text_muted']} !important;
    }}

    /* Buttons (Primary = Royal Blue, Secondary = Crisp White, Zero Truncation) */
    div.stButton > button,
    div.stDownloadButton > button,
    div.stFormSubmitButton > button {{
        height: auto !important;
        min-height: 38px !important;
        padding: 7px 14px !important;
        border-radius: 8px !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        box-shadow: {t['shadow']} !important;
    }}

    div.stButton > button p,
    div.stDownloadButton > button p,
    div.stFormSubmitButton > button p {{
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
        margin: 0 !important;
    }}

    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {{
        background-color: {t['accent_blue']} !important;
        border: 1px solid {t['accent_blue']} !important;
        color: #FFFFFF !important;
    }}

    div.stButton > button[kind="primary"] p,
    div.stFormSubmitButton > button[kind="primary"] p {{
        color: #FFFFFF !important;
    }}

    div.stButton > button[kind="primary"]:hover {{
        background-color: {t['accent_blue_hover']} !important;
        border-color: {t['accent_blue_hover']} !important;
    }}

    div.stButton > button[kind="secondary"],
    div.stDownloadButton > button {{
        background-color: {t['bg_card']} !important;
        border: 1px solid {t['border_strong']} !important;
        color: {t['text_primary']} !important;
    }}

    div.stButton > button[kind="secondary"] p,
    div.stDownloadButton > button p {{
        color: {t['text_primary']} !important;
    }}

    div.stButton > button[kind="secondary"]:hover,
    div.stDownloadButton > button:hover {{
        background-color: {t['bg_subtle']} !important;
        border-color: {t['accent_blue']} !important;
    }}

    /* Tabs */
    div[data-baseweb="tab-list"] {{
        background: {t['bg_subtle']};
        border: 1px solid {t['border']};
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
    }}

    button[data-baseweb="tab"] {{
        border-radius: 7px !important;
        padding: 6px 14px !important;
    }}

    button[data-baseweb="tab"] p {{
        color: {t['text_muted']} !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
    }}

    button[data-baseweb="tab"][aria-selected="true"] {{
        background: {t['bg_card']} !important;
        border: 1px solid {t['border']} !important;
        box-shadow: {t['shadow']} !important;
    }}

    button[data-baseweb="tab"][aria-selected="true"] p {{
        color: {t['accent_blue']} !important;
    }}

    /* Caption & Alert Overrides */
    [data-testid="stCaptionContainer"] p {{
        color: {t['text_dim']} !important;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def render_top_header_left(is_ready: bool = True) -> None:
    """Render left side + readiness badge of the single-row light header."""
    ready_html = (
        '<span class="light-ready-badge"><span class="light-dot-green"></span>5 Models Ready</span>'
        if is_ready
        else '<span class="pill-attack">Artifacts Unavailable</span>'
    )
    st.markdown(
        f"""
        <div class="light-topbar">
            <div class="light-topbar-left">
                <span class="light-logo-box">🛡️</span>
                <span class="light-topbar-title">RT-IoT2022 IoT Intrusion Detection &amp; ML Studio</span>
                <span class="light-chip">12 Traffic Classes • 82→92 Features</span>
            </div>
            <div>{ready_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "") -> None:
    """Render a clean light-mode section heading."""
    sub_html = f'<div class="light-section-sub">{escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="light-section-head">
            <div class="light-section-title">{title}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    title: str,
    value: str,
    subtext_html: str,
) -> None:
    """Render a crisp white KPI card with subtle border and optional badge subtext."""
    st.markdown(
        f"""
        <div class="light-kpi-card">
            <div class="light-kpi-label">{escape(title)}</div>
            <div class="light-kpi-val">{escape(value)}</div>
            <div class="light-kpi-sub">{subtext_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def compute_traffic_summary(
    results_df: pd.DataFrame,
    model_meta: Dict[str, Any],
    inference_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute benign vs. attack proportions, primary threat, and confidence stats."""
    total = len(results_df)
    is_benign = results_df["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES)
    benign_count = int(is_benign.sum())
    attack_count = total - benign_count
    benign_pct = (benign_count / max(1, total)) * 100.0
    attack_pct = (attack_count / max(1, total)) * 100.0

    if attack_count > 0:
        attack_counts = results_df.loc[~is_benign, "Predicted Attack"].value_counts()
        primary_threat_raw = str(attack_counts.index[0])
        primary_threat_disp = str(
            results_df.loc[results_df["Predicted Attack"] == primary_threat_raw, "Display Attack"].iloc[0]
        )
        primary_threat_count = int(attack_counts.iloc[0])
    else:
        primary_threat_raw = "None"
        primary_threat_disp = "No Attacks Detected"
        primary_threat_count = 0

    is_proba = model_meta.get("supports_proba", False)
    mean_raw = float(results_df["Raw Score"].mean()) if total > 0 else 0.0
    score_str = f"{mean_raw * 100:.1f}%" if is_proba else f"{mean_raw:+.2f} margin"
    latency_str = f"{inference_ms:.1f} ms" if inference_ms is not None else "Cached"

    return {
        "total": total,
        "benign_count": benign_count,
        "attack_count": attack_count,
        "benign_pct": benign_pct,
        "attack_pct": attack_pct,
        "primary_threat_raw": primary_threat_raw,
        "primary_threat_disp": primary_threat_disp,
        "primary_threat_count": primary_threat_count,
        "score_str": score_str,
        "latency_str": latency_str,
        "is_proba": is_proba,
    }


def render_view1_kpis(
    results_df: pd.DataFrame,
    model_meta: Dict[str, Any],
    inference_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Render the 4 crisp light KPI cards for View 1."""
    summary = compute_traffic_summary(results_df, model_meta, inference_ms)
    c1, c2, c3, c4 = st.columns(4, gap="medium")

    with c1:
        n_classes = int(results_df["Predicted Attack"].nunique())
        render_kpi_card(
            "Total Flows Analyzed",
            f"{summary['total']:,}",
            f'<span class="pill-blue">{n_classes} classes observed</span>',
        )
    with c2:
        render_kpi_card(
            "Benign vs. Attack Traffic",
            f"{summary['benign_pct']:.0f}% / {summary['attack_pct']:.0f}%",
            (
                f'<span class="pill-benign">{summary["benign_count"]:,} Normal</span> '
                f'<span class="pill-attack">{summary["attack_count"]:,} Attack</span>'
            ),
        )
    with c3:
        if summary["attack_count"] > 0:
            sub = f'<span class="pill-attack">{summary["primary_threat_count"]:,} flows</span>'
            val = summary["primary_threat_raw"]
        else:
            sub = '<span class="pill-benign">All IoT Baseline</span>'
            val = "None"
        render_kpi_card("Primary Threat Detected", val, sub)
    with c4:
        render_kpi_card(
            "Mean Confidence & Speed",
            summary["score_str"],
            f'<span class="pill-blue">Latency: {summary["latency_str"]}</span>',
        )
    return summary


def render_understand_traffic_card(
    raw_df: pd.DataFrame,
    results_df: pd.DataFrame,
    active_model: str,
    summary: Dict[str, Any],
) -> None:
    """Render plain-English 3-bullet insight card explaining the loaded dataset."""
    is_benign = results_df["Predicted Attack"].isin(BENIGN_TRAFFIC_CLASSES)
    top_attacks = (
        results_df.loc[~is_benign, "Predicted Attack"]
        .value_counts()
        .head(3)
        .to_dict()
    )

    bullet1 = (
        f"<b>Traffic Composition:</b> Out of <b>{summary['total']:,}</b> network flows classified by "
        f"<b>{escape(active_model)}</b>, <b>{summary['benign_count']:,} ({summary['benign_pct']:.1f}%)</b> "
        f"match normal IoT device behavior (MQTT, ThingSpeak, Wipro smart bulb) and "
        f"<b>{summary['attack_count']:,} ({summary['attack_pct']:.1f}%)</b> are flagged as malicious intrusions."
    )

    if top_attacks:
        parts = [
            f"<code>{escape(k)}</code> ({v} flows — {ATTACK_PLAIN_ENGLISH.get(k, 'network anomaly')})"
            for k, v in top_attacks.items()
        ]
        bullet2 = f"<b>Dominant Intrusion Vectors:</b> Primary threats include {', '.join(parts)}."
    else:
        bullet2 = "<b>Dominant Intrusion Vectors:</b> No DoS, brute-force, ARP spoofing, or Nmap scanning vectors were detected in this batch."

    # Compute dynamic behavioral contrast from raw_df when columns exist
    behavior_bits = []
    if len(raw_df) == len(results_df):
        for col, label, unit in [
            ("flow_duration", "median flow duration", "s"),
            ("fwd_pkts_tot", "median forward packets", " pkts"),
            ("bwd_pkts_tot", "median backward packets", " pkts"),
        ]:
            if col in raw_df.columns and is_benign.any() and (~is_benign).any():
                vals = pd.to_numeric(raw_df[col], errors="coerce")
                b_med = float(np.nanmedian(vals[is_benign.values]))
                a_med = float(np.nanmedian(vals[~is_benign.values]))
                behavior_bits.append(f"{label} ({b_med:.2f}{unit} benign vs. {a_med:.2f}{unit} attack)")
    if behavior_bits:
        bullet3 = f"<b>Separating Network Behaviors:</b> Attack flows diverge sharply on {'; '.join(behavior_bits[:2])}."
    else:
        bullet3 = "<b>Separating Network Behaviors:</b> Models separate normal IoT devices from attacks using destination ports, packet burst velocity, TCP flags, and inter-arrival timing."

    st.markdown(
        f"""
        <div class="light-insight-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                <span style="font-size:0.96rem; font-weight:700; color:#0F172A;">
                    💡 Understand This Traffic
                </span>
                <span class="pill-blue">Automated Telemetry Summary</span>
            </div>
            <ul>
                <li>{bullet1}</li>
                <li>{bullet2}</li>
                <li>{bullet3}</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_missing_feature_banner(
    missing_cols: List[str],
    filename: str,
    note_extra: str = "",
) -> None:
    """Render clean amber info banner explaining how preprocessing.py handled missing columns."""
    cols_fmt = ", ".join(f"<code>{escape(c)}</code>" for c in missing_cols)
    st.markdown(
        f"""
        <div class="light-amber-banner">
            <div style="font-weight:700; margin-bottom:4px;">
                ⚠️ Missing-Feature Robustness Handling — <code>{escape(filename)}</code>
            </div>
            <div>
                <code>preprocessing.py</code> (<code>validate_input_data</code>) detected <b>{len(missing_cols)}</b> missing
                required column(s): {cols_fmt}. {escape(note_extra)}
                Before running <code>ColumnTransformer.transform()</code>, missing numeric columns are safely imputed with
                <code>0.0</code> (and missing categoricals with <code>"-"</code>), while any <code>±Inf/NaN</code> cells in present
                columns are automatically coerced to <code>0.0</code>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_verdict_card(size_map: Dict[str, str]) -> None:
    """Render statistical verdict summary card explaining why Decision Tree is optimal."""
    dt_size = size_map.get("Decision Tree", "~78.3 KB")
    knn_size = size_map.get("KNN", "~58.6 MB")
    st.markdown(
        f"""
        <div class="light-verdict-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
                <span style="font-size:1.05rem; font-weight:700; color:#0F172A;">
                    🏆 Statistical Verdict: Why Decision Tree Is Selected for Production
                </span>
                <span class="pill-benign">Recommended Production Classifier</span>
            </div>
            <div style="font-size:0.88rem; color:#334155; line-height:1.6;">
                <b>Decision Tree (CART)</b> achieves the highest validation accuracy (<b>99.75%</b>) and highest Macro F1-score
                (<b>96.94%</b>) across all 12 imbalanced RT-IoT2022 classes while occupying only <b>{escape(dt_size)}</b> on disk
                and executing threshold splits in sub-millisecond time. By contrast, <b>K-Nearest Neighbors (KNN)</b> requires
                storing the entire training set (<b>{escape(knn_size)}</b>) and scanning pairwise distances per batch, linear models
                (<b>Logistic Regression</b> 81.19% Macro F1, <b>LinearSVC</b> 83.45% Macro F1) struggle on rare non-linear attack classes,
                and <b>Gaussian Naive Bayes</b> drops to <b>90.11%</b> accuracy (<b>58.86%</b> Macro F1) because packet-rate and byte-total
                features are strongly correlated.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_supervised_vs_unsupervised_card() -> None:
    """Render concise comparison of Supervised Classification vs. PCA vs. Unsupervised K-Means."""
    st.markdown(
        """
        <div class="light-card" style="margin-top: 10px; margin-bottom: 18px;">
            <div style="font-size:0.98rem; font-weight:700; color:#0F172A; margin-bottom:10px;">
                🧭 Supervised vs. Dimensionality Reduction (PCA) vs. Unsupervised Clustering (K-Means)
            </div>
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:14px;">
                <div style="background:#ECFDF5; border:1px solid #A7F3D0; border-radius:10px; padding:12px 14px;">
                    <div style="font-size:0.8rem; font-weight:700; color:#059669; margin-bottom:4px;">
                        1. Supervised Classification (Decision Tree • 99.75%)
                    </div>
                    <div style="font-size:0.81rem; color:#334155; line-height:1.5;">
                        Learns explicit split rules from labeled RT-IoT2022 attack patterns (<code>Attack_type</code>) to assign exact threat classes with high precision.
                    </div>
                </div>
                <div style="background:#EFF6FF; border:1px solid #BFDBFE; border-radius:10px; padding:12px 14px;">
                    <div style="font-size:0.8rem; font-weight:700; color:#1D4ED8; margin-bottom:4px;">
                        2. Principal Component Analysis (PCA)
                    </div>
                    <div style="font-size:0.81rem; color:#334155; line-height:1.5;">
                        Compresses 80+ correlated network flow features into orthogonal principal components (<code>PC1–PC3</code>) to inspect variance retention and visualize class separation.
                    </div>
                </div>
                <div style="background:#FFFBEB; border:1px solid #FDE68A; border-radius:10px; padding:12px 14px;">
                    <div style="font-size:0.8rem; font-weight:700; color:#D97706; margin-bottom:4px;">
                        3. Unsupervised K-Means Clustering
                    </div>
                    <div style="font-size:0.81rem; color:#334155; line-height:1.5;">
                        Discovers natural traffic groupings purely from geometric feature similarity without labels—valuable for spotting novel or zero-day anomaly clusters.
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
