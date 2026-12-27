import os

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
INITIAL_DATASET_ROWS = int(os.getenv("INITIAL_DATASET_ROWS", "800"))

st.set_page_config(
    page_title="LeadPulse AI · Smart Lead & Outreach Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)


def html_block(markup: str) -> str:
    """Collapse indentation so Streamlit Markdown never treats HTML as a code block."""
    return "".join(line.strip() for line in markup.splitlines())


def inject_custom_css() -> None:
    st.markdown(
        html_block(
            """
            <style>
            /* Global canvas & typography */
            .stApp {
                background-color: #f4f7fb;
                color: #0f172a;
                font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            }
            /* Force crisp dark text & light surfaces inside main area even if Streamlit is in Dark Mode */
            section[data-testid="stMain"] label,
            section[data-testid="stMain"] label p,
            section[data-testid="stMain"] div[data-testid="stWidgetLabel"] p,
            section[data-testid="stMain"] div[data-testid="stWidgetLabel"] span,
            section[data-testid="stMain"] .stSlider label,
            section[data-testid="stMain"] .stSelectbox label,
            section[data-testid="stMain"] .stNumberInput label,
            section[data-testid="stMain"] h1,
            section[data-testid="stMain"] h2,
            section[data-testid="stMain"] h3,
            section[data-testid="stMain"] h4 {
                color: #0f172a !important;
            }
            section[data-testid="stMain"] div[data-testid="stCaptionContainer"],
            section[data-testid="stMain"] div[data-testid="stCaptionContainer"] p,
            section[data-testid="stMain"] small {
                color: #475569 !important;
            }
            /* Tooltip (?) icon on widget labels */
            section[data-testid="stMain"] div[data-testid="stTooltipIcon"] svg,
            section[data-testid="stMain"] div[data-testid="stTooltipHoverTarget"] svg {
                color: #475569 !important;
                stroke: #475569 !important;
            }
            /* Bordered containers get crisp white card surface */
            section[data-testid="stMain"] div[data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #ffffff;
                border-color: #e2e8f0 !important;
                border-radius: 16px !important;
                box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            }
            /* Light-themed selectboxes & inputs */
            section[data-testid="stMain"] div[data-baseweb="select"] > div {
                background-color: #f8fafc !important;
                border-color: #cbd5e1 !important;
                color: #0f172a !important;
            }
            section[data-testid="stMain"] div[data-baseweb="select"] span,
            section[data-testid="stMain"] div[data-baseweb="select"] svg {
                color: #0f172a !important;
                fill: #0f172a !important;
            }
            section[data-testid="stMain"] input {
                background-color: #f8fafc !important;
                color: #0f172a !important;
                border-color: #cbd5e1 !important;
            }
            section[data-testid="stMain"] div[data-testid="stNumberInput"] button {
                background-color: #f1f5f9 !important;
                color: #0f172a !important;
                border-color: #cbd5e1 !important;
            }
            /* Slider values & teal brand accent */
            section[data-testid="stMain"] div[data-testid="stSliderThumbValue"],
            section[data-testid="stMain"] div[data-testid="stSliderTickBarMin"],
            section[data-testid="stMain"] div[data-testid="stSliderTickBarMax"] {
                color: #0f766e !important;
                font-weight: 700 !important;
            }
            section[data-testid="stMain"] div[data-baseweb="slider"] div[role="slider"] {
                background-color: #0f766e !important;
                border-color: #0f766e !important;
            }
            /* Divider line */
            section[data-testid="stMain"] hr {
                border-color: #e2e8f0 !important;
            }
            /* Preserve hero banner white text */
            section[data-testid="stMain"] .hero-banner,
            section[data-testid="stMain"] .hero-banner h1,
            section[data-testid="stMain"] .hero-banner .hero-title {
                color: #ffffff !important;
            }
            section[data-testid="stMain"] .hero-banner .hero-subtitle {
                color: #cbd5e1 !important;
            }
            section[data-testid="stMain"] .hero-banner .hero-eyebrow {
                color: #5eead4 !important;
            }
            .block-container {
                padding-top: 1.4rem;
                padding-bottom: 2.5rem;
                max-width: 1320px;
            }
            /* Hide default Streamlit chrome clutter */
            #MainMenu, footer { visibility: hidden; }
            header[data-testid="stHeader"] {
                background: transparent;
            }
            /* Sidebar polish */
            section[data-testid="stSidebar"] {
                background: #0f172a;
                color: #e2e8f0;
                border-right: 1px solid #1e293b;
            }
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3,
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] span {
                color: #e2e8f0;
            }
            section[data-testid="stSidebar"] .stButton > button {
                background: #1e293b;
                color: #f8fafc;
                border: 1px solid #334155;
                border-radius: 10px;
                font-weight: 500;
                transition: all 0.15s ease;
            }
            section[data-testid="stSidebar"] .stButton > button:hover {
                background: #0f766e;
                border-color: #14b8a6;
                color: #ffffff;
            }
            section[data-testid="stSidebar"] hr {
                border-color: #1e293b;
            }
            section[data-testid="stSidebar"] code {
                background: #0f172a !important;
                color: #5eead4 !important;
                padding: 0.12rem 0.35rem;
                border-radius: 5px;
                font-size: 0.74rem;
            }
            /* Hero banner */
            .hero-banner {
                background: linear-gradient(135deg, #0f172a 0%, #134e4a 65%, #0f766e 100%);
                border-radius: 18px;
                padding: 1.65rem 2rem;
                color: #ffffff;
                margin-bottom: 1.25rem;
                box-shadow: 0 12px 30px rgba(15, 23, 42, 0.12);
                display: flex;
                justify-content: space-between;
                align-items: center;
                flex-wrap: wrap;
                gap: 1rem;
            }
            .hero-eyebrow {
                font-size: 0.72rem;
                letter-spacing: 0.12em;
                text-transform: uppercase;
                font-weight: 700;
                color: #5eead4;
                margin-bottom: 0.35rem;
            }
            .hero-title {
                font-size: 1.75rem;
                font-weight: 800;
                line-height: 1.15;
                margin: 0;
                color: #ffffff;
            }
            .hero-subtitle {
                font-size: 0.92rem;
                color: #cbd5e1;
                margin: 0.4rem 0 0 0;
            }
            .status-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.45rem 0.95rem;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 600;
                white-space: nowrap;
            }
            .status-online {
                background: rgba(16, 185, 129, 0.18);
                border: 1px solid rgba(52, 211, 153, 0.45);
                color: #a7f3d0;
            }
            .status-offline {
                background: rgba(239, 68, 68, 0.2);
                border: 1px solid rgba(248, 113, 113, 0.5);
                color: #fecaca;
            }
            .status-dot {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                display: inline-block;
            }
            .dot-online { background: #34d399; box-shadow: 0 0 8px #34d399; }
            .dot-offline { background: #f87171; }
            /* Tabs styling */
            div[data-baseweb="tab-list"] {
                gap: 0.45rem;
                background: #e2e8f0;
                padding: 0.35rem;
                border-radius: 12px;
                margin-bottom: 1.25rem;
            }
            button[data-baseweb="tab"] {
                border-radius: 9px;
                padding: 0.5rem 1.1rem;
                font-weight: 600;
                font-size: 0.88rem;
                color: #334155 !important;
                border: none !important;
                background: transparent;
            }
            button[data-baseweb="tab"][aria-selected="true"] {
                background: #ffffff !important;
                color: #0f766e !important;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
            }
            div[data-baseweb="tab-highlight"] { display: none; }
            /* Cards */
            .ui-card {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 16px;
                padding: 1.25rem 1.4rem;
                box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
                margin-bottom: 1rem;
            }
            .card-title {
                font-size: 0.96rem;
                font-weight: 700;
                color: #0f172a;
                margin: 0 0 0.85rem 0;
                display: flex;
                align-items: center;
                justify-content: space-between;
            }
            .card-tag {
                font-size: 0.7rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #0f766e;
                background: #ccfbf1;
                padding: 0.2rem 0.55rem;
                border-radius: 6px;
            }
            /* Verdict Card */
            .verdict-card {
                border-radius: 16px;
                padding: 1.35rem 1.5rem;
                margin-bottom: 1rem;
                display: flex;
                align-items: center;
                gap: 1.4rem;
                flex-wrap: wrap;
                border: 1px solid transparent;
                box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
            }
            .verdict-t1 {
                background: linear-gradient(135deg, #ecfdf5 0%, #f0fdfa 100%);
                border-color: #6ee7b7;
            }
            .verdict-t2 {
                background: linear-gradient(135deg, #eff6ff 0%, #fefce8 100%);
                border-color: #93c5fd;
            }
            .verdict-t3 {
                background: linear-gradient(135deg, #fff7ed 0%, #f8fafc 100%);
                border-color: #fdba74;
            }
            .verdict-badge {
                display: inline-block;
                font-size: 0.72rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                padding: 0.25rem 0.65rem;
                border-radius: 999px;
                color: #ffffff;
                margin-bottom: 0.45rem;
            }
            .badge-t1 { background: #0f766e; }
            .badge-t2 { background: #2563eb; }
            .badge-t3 { background: #d97706; }
            .verdict-heading {
                font-size: 1.3rem;
                font-weight: 800;
                color: #0f172a;
                margin: 0;
            }
            .verdict-playbook {
                font-size: 0.92rem;
                color: #334155;
                margin: 0.35rem 0 0 0;
            }
            .verdict-deal {
                margin-left: auto;
                text-align: right;
                min-width: 140px;
            }
            .verdict-deal-label {
                font-size: 0.72rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #64748b;
                font-weight: 700;
            }
            .verdict-deal-val {
                font-size: 1.9rem;
                font-weight: 800;
                color: #0f172a;
                font-variant-numeric: tabular-nums;
                line-height: 1.1;
            }
            /* KPI Grid */
            .kpi-grid {
                display: grid;
                grid-template-columns: repeat(4, minmax(0, 1fr));
                gap: 0.85rem;
                margin-bottom: 1rem;
            }
            .kpi-box {
                background: #ffffff;
                border: 1px solid #e2e8f0;
                border-radius: 14px;
                padding: 1rem 1.1rem;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
            }
            .kpi-label {
                font-size: 0.72rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.07em;
                color: #64748b;
                margin-bottom: 0.3rem;
            }
            .kpi-value {
                font-size: 1.5rem;
                font-weight: 800;
                color: #0f172a;
                font-variant-numeric: tabular-nums;
                line-height: 1.15;
            }
            .kpi-sub {
                font-size: 0.76rem;
                color: #0f766e;
                font-weight: 600;
                margin-top: 0.25rem;
            }
            /* Horizontal comparison bars */
            .bar-row {
                margin-bottom: 0.7rem;
            }
            .bar-meta {
                display: flex;
                justify-content: space-between;
                font-size: 0.83rem;
                font-weight: 600;
                color: #1e293b;
                margin-bottom: 0.25rem;
            }
            .bar-track {
                width: 100%;
                height: 9px;
                background: #e2e8f0;
                border-radius: 999px;
                overflow: hidden;
            }
            .bar-fill {
                height: 100%;
                border-radius: 999px;
            }
            /* Diverging weight bars */
            .w-row {
                display: grid;
                grid-template-columns: 150px 1fr 64px;
                align-items: center;
                gap: 0.75rem;
                margin-bottom: 0.65rem;
                font-size: 0.84rem;
            }
            .w-name {
                font-weight: 600;
                color: #1e293b;
                text-align: right;
            }
            .w-track {
                position: relative;
                height: 12px;
                background: #f1f5f9;
                border-radius: 999px;
                overflow: hidden;
            }
            .w-center {
                position: absolute;
                left: 50%;
                top: 0;
                bottom: 0;
                width: 2px;
                background: #94a3b8;
            }
            .w-bar {
                position: absolute;
                top: 0;
                bottom: 0;
                border-radius: 999px;
            }
            .w-val {
                font-weight: 700;
                font-variant-numeric: tabular-nums;
                font-size: 0.8rem;
            }
            /* Primary button polish */
            div[data-testid="stButton"] > button[kind="primary"] {
                background: linear-gradient(135deg, #0f766e 0%, #0d9488 100%);
                border: none;
                border-radius: 10px;
                font-weight: 700;
                padding: 0.6rem 1.2rem;
                box-shadow: 0 4px 12px rgba(15, 118, 110, 0.25);
            }
            div[data-testid="stButton"] > button[kind="primary"]:hover {
                background: linear-gradient(135deg, #115e59 0%, #0f766e 100%);
            }
            /* Sidebar mini-info box */
            .side-brand {
                padding: 0.5rem 0 0.85rem 0;
                border-bottom: 1px solid #1e293b;
                margin-bottom: 1rem;
            }
            .side-brand-title {
                font-size: 1.1rem;
                font-weight: 800;
                color: #ffffff;
                letter-spacing: -0.01em;
            }
            .side-brand-sub {
                font-size: 0.74rem;
                color: #94a3b8;
                margin-top: 0.15rem;
            }
            .side-meta {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 10px;
                padding: 0.7rem 0.85rem;
                font-size: 0.78rem;
                color: #cbd5e1;
                line-height: 1.5;
                margin-bottom: 0.85rem;
            }
            @media (max-width: 900px) {
                .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
                .verdict-deal { margin-left: 0; text-align: left; }
            }
            </style>
            """
        ),
        unsafe_allow_html=True,
    )


def build_gauge_svg(score: float, accent: str) -> str:
    """Clean inline SVG circular progress gauge for the blended score."""
    clamped = max(0.0, min(100.0, score))
    radius = 38
    circumference = 2 * 3.14159265 * radius
    offset = circumference * (1.0 - clamped / 100.0)
    return html_block(
        f"""
        <svg width="96" height="96" viewBox="0 0 96 96" aria-label="Score gauge">
          <circle cx="48" cy="48" r="{radius}" fill="none" stroke="#e2e8f0" stroke-width="9"/>
          <circle cx="48" cy="48" r="{radius}" fill="none" stroke="{accent}" stroke-width="9"
                  stroke-linecap="round"
                  stroke-dasharray="{circumference:.2f}"
                  stroke-dashoffset="{offset:.2f}"
                  transform="rotate(-90 48 48)"/>
          <text x="48" y="51" text-anchor="middle" font-size="19" font-weight="800" fill="#0f172a">
            {clamped:.0f}%
          </text>
          <text x="48" y="65" text-anchor="middle" font-size="8.5" font-weight="700" fill="#64748b">
            SCORE
          </text>
        </svg>
        """
    )


def render_kpi_grid(items: list[tuple[str, str, str]]) -> None:
    boxes = "".join(
        f"""
        <div class="kpi-box">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """
        for label, value, sub in items
    )
    st.markdown(html_block(f'<div class="kpi-grid">{boxes}</div>'), unsafe_allow_html=True)


def render_bar_list(title: str, tag: str, rows: list[tuple[str, float, float, str, str]]) -> None:
    """rows: (label, value, max_value, formatted_value, hex_color)"""
    body = ""
    for label, val, max_val, text_val, color in rows:
        pct = 0.0 if max_val <= 0 else max(2.0, min(100.0, (val / max_val) * 100.0))
        body += f"""
        <div class="bar-row">
          <div class="bar-meta">
            <span>{label}</span>
            <span style="font-variant-numeric:tabular-nums;">{text_val}</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div>
          </div>
        </div>
        """
    st.markdown(
        html_block(
            f"""
            <div class="ui-card">
              <div class="card-title">
                <span>{title}</span>
                <span class="card-tag">{tag}</span>
              </div>
              {body}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_weight_chart(weights: list[dict]) -> None:
    max_abs = max((abs(w["weight"]) for w in weights), default=1.0) or 1.0
    rows_html = ""
    for item in weights:
        w = float(item["weight"])
        name = item["feature"].replace("_", " ").title()
        half_pct = min(50.0, (abs(w) / max_abs) * 48.0)
        if w >= 0:
            left = 50.0
            color = "#0f766e"
            text_color = "#0f766e"
            sign = "+"
        else:
            left = 50.0 - half_pct
            color = "#d97706"
            text_color = "#b45309"
            sign = ""
        rows_html += f"""
        <div class="w-row">
          <div class="w-name">{name}</div>
          <div class="w-track">
            <div class="w-center"></div>
            <div class="w-bar" style="left:{left:.1f}%;width:{half_pct:.1f}%;background:{color};"></div>
          </div>
          <div class="w-val" style="color:{text_color};">{sign}{w:.3f}</div>
        </div>
        """
    st.markdown(
        html_block(
            f"""
            <div class="ui-card">
              <div class="card-title">
                <span>Logistic Regression Feature Weights (Standardized Log-Odds)</span>
                <span class="card-tag">Teal = Boosts Conversion · Amber = Reduces</span>
              </div>
              {rows_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def check_backend() -> dict | None:
    try:
        res = requests.get(f"{API_BASE_URL}/", timeout=3)
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        return None
    return None


def init_state() -> None:
    defaults = {
        "company_size": 120,
        "website_visits": 11,
        "email_opens": 6,
        "response_hours": 12.0,
        "industry_fit": 4,
        "scope_complexity": 3,
        "strategy": "Balanced Agent (50% Logistic / 50% KNN)",
        "custom_weight": 0.5,
        "auto_predict": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(values: dict) -> None:
    for k, v in values.items():
        st.session_state[k] = v
    st.session_state["auto_predict"] = True


inject_custom_css()
init_state()

health = check_backend()
initial_rows = health.get("initial_rows", INITIAL_DATASET_ROWS) if health else INITIAL_DATASET_ROWS
dataset_rows = health.get("dataset_rows", initial_rows) if health else 0
env_name = health.get("environment", "development") if health else "offline"

# --- Sidebar Control Panel ---
with st.sidebar:
    st.markdown(
        html_block(
            """
            <div class="side-brand">
              <div class="side-brand-title">🎯 LeadPulse AI</div>
              <div class="side-brand-sub">B2B Revenue Intelligence Console</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if health:
        st.markdown(
            html_block(
                f"""
                <div class="side-meta">
                  <strong style="color:#34d399;">● API Connected</strong><br/>
                  Endpoint: <code>{API_BASE_URL}</code><br/>
                  Environment: <strong>{env_name}</strong><br/>
                  Training Rows: <strong>{dataset_rows:,}</strong>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            html_block(
                f"""
                <div class="side-meta" style="border-color:#7f1d1d;">
                  <strong style="color:#f87171;">● API Offline</strong><br/>
                  Expected: <code>{API_BASE_URL}</code><br/>
                  Run <code>uvicorn backend:app --reload</code>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

    st.markdown("**Quick Demo Presets**")
    if st.button("🔥 Hot Enterprise Lead", use_container_width=True):
        apply_preset(
            {
                "company_size": 240,
                "website_visits": 17,
                "email_opens": 9,
                "response_hours": 2.5,
                "industry_fit": 5,
                "scope_complexity": 4,
            }
        )
        st.rerun()

    if st.button("🌤️ Warm Mid-Market Lead", use_container_width=True):
        apply_preset(
            {
                "company_size": 115,
                "website_visits": 8,
                "email_opens": 4,
                "response_hours": 24.0,
                "industry_fit": 3,
                "scope_complexity": 2,
            }
        )
        st.rerun()

    if st.button("❄️ Cold Low-Touch Lead", use_container_width=True):
        apply_preset(
            {
                "company_size": 20,
                "website_visits": 1,
                "email_opens": 0,
                "response_hours": 78.0,
                "industry_fit": 1,
                "scope_complexity": 1,
            }
        )
        st.rerun()

    st.divider()
    st.markdown("**System Controls**")
    if st.button(f"↺ Reset to {initial_rows} Rows", use_container_width=True, disabled=not health):
        try:
            r = requests.post(f"{API_BASE_URL}/reset", timeout=10)
            r.raise_for_status()
            st.session_state["auto_predict"] = True
            st.toast(f"Dataset reset to {initial_rows} rows.", icon="✅")
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Reset failed: {exc}")

    if st.button("🔄 Refresh Connection", use_container_width=True):
        st.rerun()

# --- Hero Header ---
status_cls = "status-online" if health else "status-offline"
dot_cls = "dot-online" if health else "dot-offline"
status_text = (
    f"Backend Online · {dataset_rows:,} Rows · {env_name.upper()}"
    if health
    else "Backend Offline"
)

st.markdown(
    html_block(
        f"""
        <div class="hero-banner">
          <div>
            <div class="hero-eyebrow">Smart Lead & Outreach Prioritization · 7-Model ML Pipeline</div>
            <h1 class="hero-title">Smart Lead & Outreach Priority Agent</h1>
            <p class="hero-subtitle">
              Real-time conversion scoring, deal value forecasting, KNN historical memory & online retraining.
            </p>
          </div>
          <div class="status-pill {status_cls}">
            <span class="status-dot {dot_cls}"></span>
            {status_text}
          </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

if not health:
    st.error(
        f"Cannot reach the FastAPI backend at `{API_BASE_URL}`. "
        "Start it with `uvicorn backend:app --reload` in another terminal, then click **Refresh Connection**."
    )
    st.stop()

# --- Main Navigation Tabs ---
tab_score, tab_learn, tab_metrics, tab_data = st.tabs(
    [
        "🎯 Lead Scorer & Routing",
        "🧠 Teach Agent (Retrain)",
        "📊 Model Benchmarks",
        "🗂️ Dataset Explorer",
    ]
)

# =========================================================
# TAB 1: Lead Scoring & Routing Agent
# =========================================================
with tab_score:
    col_in, col_out = st.columns([1.0, 1.55], gap="large")

    with col_in:
        with st.container(border=True):
            st.markdown("#### Lead Profile Inputs")
            st.caption("Adjust attributes or pick a preset in the sidebar.")

            c_a, c_b = st.columns(2)
            with c_a:
                company_size = st.slider("Company Size", 5, 300, key="company_size", help="Employees")
                email_opens = st.slider("Email Opens", 0, 10, key="email_opens")
                industry_fit = st.slider("Industry Fit (1–5)", 1, 5, key="industry_fit")
            with c_b:
                website_visits = st.slider("Website Visits", 0, 20, key="website_visits")
                response_hours = st.slider(
                    "Response Time (h)", 0.5, 96.0, step=0.5, key="response_hours"
                )
                scope_complexity = st.slider("Scope Complexity (1–4)", 1, 4, key="scope_complexity")

            st.divider()
            st.markdown("#### Scoring Strategy")
            strategy = st.selectbox(
                "Blend Mechanism",
                [
                    "Balanced Agent (50% Logistic / 50% KNN)",
                    "Linear-First Agent (80% Logistic / 20% KNN)",
                    "Similarity-First Agent (20% Logistic / 80% KNN)",
                    "Custom Blend",
                ],
                key="strategy",
            )
            if strategy == "Balanced Agent (50% Logistic / 50% KNN)":
                logistic_weight = 0.5
            elif strategy == "Linear-First Agent (80% Logistic / 20% KNN)":
                logistic_weight = 0.8
            elif strategy == "Similarity-First Agent (20% Logistic / 80% KNN)":
                logistic_weight = 0.2
            else:
                logistic_weight = st.slider(
                    "Logistic Regression Weight", 0.0, 1.0, step=0.05, key="custom_weight"
                )

            knn_weight = 1.0 - logistic_weight
            st.caption(f"Active blend: **{logistic_weight*100:.0f}% Logistic** · **{knn_weight*100:.0f}% KNN (k=7)**")

            run_clicked = st.button("🚀 Score & Route Lead", type="primary", use_container_width=True)

    with col_out:
        payload = {
            "company_size": int(company_size),
            "website_visits": int(website_visits),
            "email_opens": int(email_opens),
            "response_hours": float(response_hours),
            "industry_fit": int(industry_fit),
            "scope_complexity": int(scope_complexity),
            "logistic_weight": float(logistic_weight),
        }

        if run_clicked or st.session_state.get("auto_predict") or "last_prediction" not in st.session_state:
            try:
                resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=10)
                resp.raise_for_status()
                st.session_state["last_prediction"] = resp.json()
                st.session_state["auto_predict"] = False
            except requests.RequestException as exc:
                st.error(f"Prediction request failed: {exc}")
                st.stop()

        result = st.session_state["last_prediction"]
        tier = result["tier"]

        if tier.startswith("Tier 1"):
            v_cls, b_cls, accent = "verdict-t1", "badge-t1", "#0f766e"
        elif tier.startswith("Tier 2"):
            v_cls, b_cls, accent = "verdict-t2", "badge-t2", "#2563eb"
        else:
            v_cls, b_cls, accent = "verdict-t3", "badge-t3", "#d97706"

        gauge_svg = build_gauge_svg(float(result["blended_score"]), accent)
        expected_value = float(result["deal_value"]) * (float(result["blended_score"]) / 100.0)

        st.markdown(
            html_block(
                f"""
                <div class="verdict-card {v_cls}">
                  <div>{gauge_svg}</div>
                  <div>
                    <span class="verdict-badge {b_cls}">{tier}</span>
                    <h3 class="verdict-heading">Recommended Outreach Playbook</h3>
                    <p class="verdict-playbook">{result['playbook']}</p>
                  </div>
                  <div class="verdict-deal">
                    <div class="verdict-deal-label">Expected Value (EV)</div>
                    <div class="verdict-deal-val">${expected_value:,.0f}</div>
                    <div style="font-size:0.74rem;color:#64748b;margin-top:0.2rem;font-weight:600;">
                      Potential deal: ${result['deal_value']:,.0f}
                    </div>
                  </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        extra = result["extra_predictions"]
        render_kpi_grid(
            [
                ("Blended Score", f"{result['blended_score']}%", f"{logistic_weight*100:.0f}/{knn_weight*100:.0f} blend"),
                ("Logistic Prob", f"{result['logistic_prob']}%", "Linear model"),
                ("KNN (k=7) Prob", f"{result['knn_prob']}%", "Historical match"),
                ("Ensemble Avg", f"{(extra['random_forest_prob'] + extra['gradient_boosting_prob']) / 2:.1f}%", "RF + GB check"),
            ]
        )

        m_left, m_right = st.columns(2)
        with m_left:
            render_bar_list(
                "Conversion Odds Across Models",
                "4 Classifiers",
                [
                    ("Logistic Regression", result["logistic_prob"], 100.0, f"{result['logistic_prob']:.1f}%", "#0f766e"),
                    ("KNN (k=7)", result["knn_prob"], 100.0, f"{result['knn_prob']:.1f}%", "#0284c7"),
                    ("Random Forest", extra["random_forest_prob"], 100.0, f"{extra['random_forest_prob']:.1f}%", "#0d9488"),
                    ("Gradient Boosting", extra["gradient_boosting_prob"], 100.0, f"{extra['gradient_boosting_prob']:.1f}%", "#d97706"),
                ],
            )
        with m_right:
            max_deal = max(
                float(result["deal_value"]),
                float(extra["random_forest_deal"]),
                float(extra["gradient_boosting_deal"]),
                1.0,
            )
            render_bar_list(
                "Deal Value Forecast Consensus",
                "3 Regressors",
                [
                    ("Linear Regression", result["deal_value"], max_deal, f"${result['deal_value']:,.0f}", "#0f766e"),
                    ("Random Forest", extra["random_forest_deal"], max_deal, f"${extra['random_forest_deal']:,.0f}", "#0d9488"),
                    ("Gradient Boosting", extra["gradient_boosting_deal"], max_deal, f"${extra['gradient_boosting_deal']:,.0f}", "#d97706"),
                ],
            )

    with st.container(border=True):
        st.markdown("#### 👥 7 Nearest Historical Leads (KNN Similarity Memory)")
        neighbors_df = pd.DataFrame(result["nearest_leads"])
        if not neighbors_df.empty:
            neighbors_df["outcome"] = neighbors_df["converted"].map({1: "✅ Converted", 0: "— Lost"})
            display_cols = [
                "company_size",
                "website_visits",
                "email_opens",
                "response_hours",
                "industry_fit",
                "scope_complexity",
                "outcome",
                "deal_value",
                "distance",
            ]
            max_dist = max(float(neighbors_df["distance"].max()), 0.1)
            st.dataframe(
                neighbors_df[display_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "company_size": st.column_config.NumberColumn("Size"),
                    "website_visits": st.column_config.NumberColumn("Visits"),
                    "email_opens": st.column_config.NumberColumn("Opens"),
                    "response_hours": st.column_config.NumberColumn("Resp. (h)", format="%.1f h"),
                    "industry_fit": st.column_config.NumberColumn("Fit (1–5)"),
                    "scope_complexity": st.column_config.NumberColumn("Scope (1–4)"),
                    "outcome": st.column_config.TextColumn("Outcome"),
                    "deal_value": st.column_config.NumberColumn("Deal Value", format="$%,.0f"),
                    "distance": st.column_config.ProgressColumn(
                        "Distance", min_value=0.0, max_value=max_dist, format="%.3f"
                    ),
                },
            )


# =========================================================
# TAB 2: Teach Agent (Online Learning)
# =========================================================
with tab_learn:
    l_left, l_right = st.columns([1.2, 1.0], gap="large")

    with l_left:
        with st.container(border=True):
            st.markdown("#### Add a Real Lead Outcome")
            st.caption(
                "Appends your labeled lead to the in-memory dataset and immediately retrains "
                "all 7 models (4 classifiers + 3 regressors)."
            )
            with st.form("learn_form"):
                fc1, fc2 = st.columns(2)
                with fc1:
                    l_company = st.number_input("Company Size (employees)", 5, 300, 180)
                    l_visits = st.number_input("Website Visits", 0, 20, 14)
                    l_opens = st.number_input("Email Opens", 0, 10, 8)
                    l_hours = st.number_input("Response Hours", 0.5, 96.0, 6.0, step=0.5)
                with fc2:
                    l_fit = st.number_input("Industry Fit (1–5)", 1, 5, 5)
                    l_scope = st.number_input("Scope Complexity (1–4)", 1, 4, 3)
                    l_converted = st.selectbox(
                        "Actual Outcome",
                        options=[1, 0],
                        format_func=lambda x: "✅ Converted (1)" if x == 1 else "— Did Not Convert (0)",
                    )
                    l_deal = st.number_input(
                        "Actual Deal Value ($)", 2500.0, 500000.0, 48000.0, step=500.0
                    )

                submitted = st.form_submit_button(
                    "🧠 Train Agent with This Lead", type="primary", use_container_width=True
                )

    with l_right:
        if submitted:
            learn_payload = {
                "company_size": int(l_company),
                "website_visits": int(l_visits),
                "email_opens": int(l_opens),
                "response_hours": float(l_hours),
                "industry_fit": int(l_fit),
                "scope_complexity": int(l_scope),
                "converted": int(l_converted),
                "deal_value": float(l_deal),
            }
            try:
                r = requests.post(f"{API_BASE_URL}/learn", json=learn_payload, timeout=15)
                r.raise_for_status()
                res = r.json()
                st.session_state["last_learn"] = res
                st.session_state["auto_predict"] = True
                st.success(f"Retrained successfully! Dataset expanded to **{res['total_rows']:,}** rows.")
            except requests.RequestException as exc:
                st.error(f"Training failed: {exc}")

        with st.container(border=True):
            st.markdown("#### Latest Retraining Results")
            last_learn = st.session_state.get("last_learn")
            if last_learn:
                clf_df = pd.DataFrame(last_learn["classification_benchmarks"])
                reg_df = pd.DataFrame(last_learn["regression_benchmarks"])
                st.caption(f"Updated dataset size: **{last_learn['total_rows']:,} rows**")
                st.dataframe(
                    clf_df[["model", "accuracy", "roc_auc"]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "model": "Classifier",
                        "accuracy": st.column_config.ProgressColumn(
                            "Accuracy", min_value=0, max_value=100, format="%.1f%%"
                        ),
                        "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
                    },
                )
                st.dataframe(
                    reg_df[["model", "r2", "mae"]],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "model": "Regressor",
                        "r2": st.column_config.ProgressColumn(
                            "R² Score", min_value=0.0, max_value=1.0, format="%.3f"
                        ),
                        "mae": st.column_config.NumberColumn("MAE", format="$%,.0f"),
                    },
                )
            else:
                st.info(
                    "Submit a completed lead on the left to watch all 7 models retrain in real time "
                    "and display updated test-split metrics here."
                )


# =========================================================
# TAB 3: Model Benchmarks & Feature Weights
# =========================================================
with tab_metrics:
    try:
        metrics = requests.get(f"{API_BASE_URL}/metrics", timeout=10).json()
    except requests.RequestException as exc:
        st.error(f"Could not fetch metrics: {exc}")
        st.stop()

    summary = metrics["dataset_summary"]
    clf_df = pd.DataFrame(metrics["classification_benchmarks"])
    reg_df = pd.DataFrame(metrics["regression_benchmarks"])

    best_clf = clf_df.sort_values("roc_auc", ascending=False).iloc[0]
    best_reg = reg_df.sort_values("r2", ascending=False).iloc[0]

    render_kpi_grid(
        [
            ("Total Dataset", f"{summary['rows']:,}", f"{summary['train_rows']:,} train / {summary['test_rows']:,} test"),
            ("Input Features", f"{summary['features']}", "Standardized inputs"),
            ("Best Classifier", f"{best_clf['roc_auc']:.3f}", f"{best_clf['model']} AUC"),
            ("Best Regressor", f"{best_reg['r2']:.3f}", f"{best_reg['model']} R²"),
        ]
    )

    bm_left, bm_right = st.columns(2, gap="large")
    with bm_left:
        with st.container(border=True):
            st.markdown("#### Classification Benchmarks")
            st.dataframe(
                clf_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "model": st.column_config.TextColumn("Model"),
                    "description": st.column_config.TextColumn("Approach"),
                    "accuracy": st.column_config.ProgressColumn(
                        "Accuracy", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "roc_auc": st.column_config.ProgressColumn(
                        "ROC-AUC", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                },
            )

    with bm_right:
        with st.container(border=True):
            st.markdown("#### Regression Benchmarks")
            st.dataframe(
                reg_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "model": st.column_config.TextColumn("Model"),
                    "description": st.column_config.TextColumn("Approach"),
                    "r2": st.column_config.ProgressColumn(
                        "R² Score", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                    "mae": st.column_config.NumberColumn("MAE", format="$%,.0f"),
                },
            )

    render_weight_chart(metrics["weights"])


# =========================================================
# TAB 4: Built-in Dataset Explorer
# =========================================================
with tab_data:
    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.2, 1.0])
    with ctrl1:
        limit = st.selectbox("Rows per page", [25, 50, 100, 200], index=1)
    with ctrl2:
        total_pages = max(1, (dataset_rows + limit - 1) // limit)
        page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    with ctrl3:
        st.write("")
        st.write("")
        try:
            csv_resp = requests.get(f"{API_BASE_URL}/dataset/csv", timeout=10)
            if csv_resp.status_code == 200:
                st.download_button(
                    label="⬇️ Download Full CSV",
                    data=csv_resp.content,
                    file_name="leads.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except requests.RequestException:
            pass

    offset = int((page - 1) * limit)
    try:
        data = requests.get(
            f"{API_BASE_URL}/dataset",
            params={"limit": int(limit), "offset": offset},
            timeout=10,
        ).json()
    except requests.RequestException as exc:
        st.error(f"Could not fetch dataset: {exc}")
        st.stop()

    rows_df = pd.DataFrame(data["rows"])
    if not rows_df.empty:
        conv_rate = float(rows_df["converted"].mean() * 100.0)
        avg_deal = float(rows_df["deal_value"].mean())
        avg_resp = float(rows_df["response_hours"].mean())
        render_kpi_grid(
            [
                ("Total Records", f"{data['total']:,}", f"Page {page} of {total_pages}"),
                ("Page Conv. Rate", f"{conv_rate:.1f}%", f"{len(rows_df)} rows shown"),
                ("Avg Deal (Page)", f"${avg_deal:,.0f}", "Forecast target"),
                ("Avg Response", f"{avg_resp:.1f} h", "Sales speed"),
            ]
        )

        rows_df["outcome"] = rows_df["converted"].map({1: "✅ Converted", 0: "— Lost"})
        with st.container(border=True):
            st.caption(
                f"Showing rows **{data['offset'] + 1:,}–{data['offset'] + len(rows_df):,}** "
                f"of **{data['total']:,}** total training records."
            )
            st.dataframe(
                rows_df[
                    [
                        "company_size",
                        "website_visits",
                        "email_opens",
                        "response_hours",
                        "industry_fit",
                        "scope_complexity",
                        "outcome",
                        "deal_value",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "company_size": st.column_config.NumberColumn("Company Size"),
                    "website_visits": st.column_config.NumberColumn("Web Visits"),
                    "email_opens": st.column_config.NumberColumn("Email Opens"),
                    "response_hours": st.column_config.NumberColumn("Response (h)", format="%.1f h"),
                    "industry_fit": st.column_config.NumberColumn("Fit (1–5)"),
                    "scope_complexity": st.column_config.NumberColumn("Scope (1–4)"),
                    "outcome": st.column_config.TextColumn("Outcome"),
                    "deal_value": st.column_config.NumberColumn("Deal Value", format="$%,.0f"),
                },
            )
