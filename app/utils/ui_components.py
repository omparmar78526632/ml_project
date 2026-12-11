"""
Custom UI Components and Styling for CyberGuard AI IoT Threat Analytics Platform.
Cybersecurity SOC design system with dark navy theme, clean metric cards,
threat severity badges, system status indicators, and presentation mode banners.
"""

import streamlit as st
from typing import Dict, Any, List


def inject_custom_css():
    """Inject SOC dark theme styles."""
    custom_css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@300;400;500;600;700;800&display=swap');

    :root {
        --bg-main: #060B14;
        --bg-card: #0D1627;
        --border-subtle: #1E2D4A;
        --accent-cyan: #38BDF8;
        --accent-blue: #2563EB;
        --threat-critical: #EF4444;
        --threat-high: #F97316;
        --threat-medium: #06B6D4;
        --threat-safe: #10B981;
        --text-primary: #F8FAFC;
        --text-secondary: #94A3B8;
        --text-muted: #64748B;
    }

    .stApp {
        background: radial-gradient(circle at 15% 15%, #0B162C 0%, #060B14 100%) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: var(--text-primary);
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    section[data-testid="stSidebar"] {
        background-color: #080E1C !important;
        border-right: 1px solid var(--border-subtle) !important;
    }

    .soc-card {
        background: linear-gradient(145deg, rgba(13, 22, 39, 0.9) 0%, rgba(9, 15, 28, 0.95) 100%);
        border: 1px solid var(--border-subtle);
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    .soc-card:hover {
        border-color: rgba(56, 189, 248, 0.4);
    }

    .soc-kpi-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(13, 22, 39, 0.8) 100%);
        border: 1px solid #1E2D4A;
        border-left: 4px solid var(--accent-cyan);
        border-radius: 10px;
        padding: 18px 20px;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.35);
    }

    .soc-kpi-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-secondary);
        margin-bottom: 6px;
    }

    .soc-kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.8rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }

    .soc-kpi-sub {
        font-size: 0.76rem;
        color: var(--text-muted);
        margin-top: 4px;
    }

    .threat-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        font-family: 'JetBrains Mono', monospace;
    }

    .threat-critical {
        background-color: rgba(239, 68, 68, 0.15);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.5);
    }

    .threat-high {
        background-color: rgba(249, 115, 22, 0.15);
        color: #FB923C;
        border: 1px solid rgba(249, 115, 22, 0.5);
    }

    .threat-medium {
        background-color: rgba(6, 182, 212, 0.15);
        color: #38BDF8;
        border: 1px solid rgba(6, 182, 212, 0.5);
    }

    .threat-safe {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.5);
    }

    .soc-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 4px 12px;
        background: rgba(14, 165, 233, 0.1);
        border: 1px solid rgba(14, 165, 233, 0.3);
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #38BDF8;
        font-family: 'JetBrains Mono', monospace;
    }

    .soc-pulse-dot {
        width: 8px;
        height: 8px;
        background-color: #10B981;
        border-radius: 50%;
        box-shadow: 0 0 8px #10B981;
    }

    .threat-alert-box {
        border-radius: 12px;
        padding: 24px;
        margin-top: 16px;
        margin-bottom: 20px;
        box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5);
    }

    .threat-alert-critical {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 2px solid #EF4444;
    }

    .threat-alert-high {
        background: linear-gradient(135deg, rgba(249, 115, 22, 0.15) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 2px solid #F97316;
    }

    .threat-alert-medium {
        background: linear-gradient(135deg, rgba(6, 182, 212, 0.15) 0%, rgba(15, 23, 42, 0.9) 100%);
        border: 2px solid #06B6D4;
    }

    .presentation-flow-banner {
        background: linear-gradient(90deg, rgba(14, 165, 233, 0.12) 0%, rgba(99, 102, 241, 0.12) 50%, rgba(16, 185, 129, 0.12) 100%);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 10px;
        padding: 12px 20px;
        margin-bottom: 20px;
        display: flex;
        align-items: center;
        justify-content: space-around;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #F8FAFC;
    }

    div.stButton > button {
        background: linear-gradient(135deg, #0284C7 0%, #0369A1 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #38BDF8 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 8px 20px !important;
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.3) !important;
        transition: all 0.2s ease !important;
    }

    div.stButton > button:hover {
        background: linear-gradient(135deg, #0EA5E9 0%, #0284C7 100%) !important;
        box-shadow: 0 6px 18px rgba(14, 165, 233, 0.5) !important;
    }

    div.stDownloadButton > button {
        background: linear-gradient(135deg, #059669 0%, #047857 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #34D399 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def render_header(selected_model: str, model_meta: Dict[str, Any]):
    """Render top banner with presentation branding and selected model pill."""
    score_info = model_meta.get("score_type", "Probability")
    st.markdown(
        f"""
        <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 20px; padding-bottom: 16px; border-bottom: 1px solid #1E2D4A;">
            <div>
                <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 6px;">
                    <span style="font-size: 2.2rem;">🛡️</span>
                    <div>
                        <h1 style="font-size: 1.85rem; font-weight: 800; margin: 0; color: #F8FAFC; letter-spacing: -0.02em;">
                            AI-Based IoT Intrusion Detection & Threat Analytics
                        </h1>
                        <div style="font-size: 0.95rem; font-weight: 500; color: #38BDF8; letter-spacing: 0.02em;">
                            RT-IoT2022 Network Security Operations Center (SOC) Dashboard
                        </div>
                    </div>
                </div>
                <p style="margin: 0; color: #94A3B8; font-size: 0.86rem;">
                    Demonstrating Machine-Learning Threat Classification Across 12 Attack Types on IoT Subnet Telemetry
                </p>
            </div>
            <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 6px;">
                <div class="soc-status-pill">
                    <span class="soc-pulse-dot"></span>
                    <span>SOC DEFENSE GRID: ACTIVE</span>
                </div>
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: #38BDF8; background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); padding: 3px 10px; border-radius: 6px;">
                    ENGINE: {selected_model.upper()} ({score_info})
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_presentation_flow():
    """Render the presentation-mode operational pipeline banner."""
    st.markdown(
        """
        <div class="presentation-flow-banner">
            <div><span style="color: #94A3B8;">1.</span> <b style="color: #38BDF8;">INPUT</b> (IoT Flow CSV)</div>
            <div style="color: #64748B;">➔</div>
            <div><span style="color: #94A3B8;">2.</span> <b style="color: #818CF8;">AI MODEL</b> (Pre-trained ML)</div>
            <div style="color: #64748B;">➔</div>
            <div><span style="color: #94A3B8;">3.</span> <b style="color: #F87171;">ATTACK DETECTION</b> (12 Classes)</div>
            <div style="color: #64748B;">➔</div>
            <div><span style="color: #94A3B8;">4.</span> <b style="color: #FB923C;">THREAT LEVEL</b> (Critical / High / Med)</div>
            <div style="color: #64748B;">➔</div>
            <div><span style="color: #94A3B8;">5.</span> <b style="color: #34D399;">ANALYTICS</b> (Forensic Telemetry)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_system_status(
    models_loaded: bool,
    preprocessor_loaded: bool,
    n_classes: int,
    schema_status: str,
    active_model: str
):
    """Render a dedicated System Status card with green/red status indicators."""
    m_icon = "🟢" if models_loaded else "🔴"
    p_icon = "🟢" if preprocessor_loaded else "🔴"
    s_icon = "🟢" if "OK" in schema_status or "Validated" in schema_status else "🟡"
    c_icon = "🟢" if n_classes == 12 else "🔴"

    html = f"""
    <div class="soc-card" style="padding: 14px 18px; margin-bottom: 14px;">
        <div style="font-size: 0.72rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; margin-bottom: 10px; display: flex; justify-content: space-between;">
            <span>SYSTEM TELEMETRY STATUS</span>
            <span style="color: #10B981; font-family: monospace;">ONLINE</span>
        </div>
        <div style="display: flex; flex-direction: column; gap: 7px; font-size: 0.76rem; font-family: 'JetBrains Mono', monospace;">
            <div style="display: flex; justify-content: space-between;">
                <span style="color: #94A3B8;">MODELS LOADED:</span>
                <span style="color: #F8FAFC;">{m_icon} 5 Benchmarks + Production</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span style="color: #94A3B8;">PREPROCESSOR:</span>
                <span style="color: #F8FAFC;">{p_icon} Pre-fitted Pipeline (92-Dim)</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span style="color: #94A3B8;">ATTACK CLASSES:</span>
                <span style="color: #F8FAFC;">{c_icon} {n_classes} Target Vectors</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span style="color: #94A3B8;">INPUT SCHEMA:</span>
                <span style="color: #10B981; font-weight: 600;">{s_icon} {schema_status}</span>
            </div>
            <div style="display: flex; justify-content: space-between; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 6px; margin-top: 2px;">
                <span style="color: #94A3B8;">ACTIVE ENGINE:</span>
                <span style="color: #38BDF8; font-weight: 700;">{active_model}</span>
            </div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(title: str, value: str, subtext: str, border_color: str = "#38BDF8"):
    """Render a styled KPI metric card."""
    html = f"""
    <div class="soc-kpi-card" style="border-left-color: {border_color};">
        <div class="soc-kpi-title">{title}</div>
        <div class="soc-kpi-value">{value}</div>
        <div class="soc-kpi-sub">{subtext}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_threat_badge(threat_level: str) -> str:
    """Return HTML snippet for threat severity badge."""
    level_lower = threat_level.lower()
    return f'<span class="threat-badge threat-{level_lower}">{threat_level}</span>'


def render_attack_breakdown_cards(breakdown: List[Dict[str, Any]]):
    """
    Render concise, grounded attack intelligence cards:
    - Attack type
    - Threat level
    - Number of detected records
    - Percentage of total records
    - Short explanation
    - Recommended security response
    """
    st.markdown("#### 🛡️ Detailed Threat Guidance & Detected Vectors")
    st.caption("Factual attack definitions and recommended SOC response actions grounded in RT-IoT2022.")

    for item in breakdown:
        t_badge = render_threat_badge(item["threat_level"])
        st.markdown(
            f"""
            <div class="soc-card" style="padding: 16px 20px; margin-bottom: 12px;">
                <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(255,255,255,0.08); padding-bottom: 8px; margin-bottom: 10px;">
                    <div style="display: flex; align-items: center; gap: 12px;">
                        <span style="font-size: 1.1rem; font-weight: 700; color: #F8FAFC;">{item['display_name']}</span>
                        <code style="font-size: 0.78rem;">{item['attack_type']}</code>
                    </div>
                    <div>{t_badge}</div>
                </div>
                <div style="display: grid; grid-template-columns: 140px 140px 1fr; gap: 16px; align-items: center; margin-bottom: 8px;">
                    <div>
                        <div style="font-size: 0.72rem; color: #64748B; font-weight: 700;">DETECTED FLOWS</div>
                        <div style="font-family: monospace; font-size: 1.25rem; font-weight: 800; color: #38BDF8;">{item['count']:,}</div>
                    </div>
                    <div>
                        <div style="font-size: 0.72rem; color: #64748B; font-weight: 700;">TRAFFIC SHARE</div>
                        <div style="font-family: monospace; font-size: 1.25rem; font-weight: 800; color: #F97316;">{item['percentage']:.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size: 0.72rem; color: #64748B; font-weight: 700;">EXPLANATION</div>
                        <div style="font-size: 0.83rem; color: #CBD5E1;">{item['explanation']}</div>
                    </div>
                </div>
                <div style="background: rgba(16, 185, 129, 0.08); border-left: 3px solid #10B981; padding: 6px 12px; border-radius: 4px; font-size: 0.8rem; color: #34D399;">
                    <b>Recommended Response:</b> {item['recommended_response']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
