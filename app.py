"""MBG Pulse — Dashboard Interaktif Topic Modeling Program Makan Bergizi Gratis (BERTopic).

Terinspirasi dari estetika dark glassmorphism dengan aksen violet/lavender glow.
Berfokus pada tujuan penelitian: Cluster Analysis / Topic Modeling, Evaluasi & Reduksi Topik,
Perbandingan Baseline (K-Means & NMF), serta Analisis Media vs Warga, Engagement & Implikasi.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Pastikan root proyek ada di sys.path saat dijalankan dari direktori mana pun
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_data import (
    DashboardBundle,
    build_topic_summary_table,
    compute_cosine_similarity_matrix,
    compute_mds_coords,
    get_topic_info_meta,
    load_dashboard_bundle,
)

# ---------------------------------------------------------------------------
# Konfigurasi Halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MBG Pulse — Topic Modeling BERTopic",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper Render HTML Aman (Tanpa Indentasi agar Tidak Jadi Code Block Markdown)
# ---------------------------------------------------------------------------
def clean_html(markup: str) -> str:
    """Hilangkan indentasi tiap baris agar parser Markdown tidak menganggap HTML sebagai code block."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render_html(markup: str) -> None:
    """Render HTML bersih ke Streamlit secara aman."""
    st.markdown(clean_html(markup), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cache Data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat artefak model BERTopic...")
def get_bundle() -> DashboardBundle:
    return load_dashboard_bundle()


@st.cache_data(show_spinner=False)
def get_summary_df(_bundle: DashboardBundle) -> pd.DataFrame:
    return build_topic_summary_table(_bundle)


@st.cache_data(show_spinner=False)
def get_mds_coords(_bundle: DashboardBundle) -> np.ndarray:
    return compute_mds_coords(_bundle.topic_embs, _bundle.topic_keys_all, _bundle.reduced_ids)


# ---------------------------------------------------------------------------
# Styling CSS — Dark Glassmorphism + Violet Glow (Referensi Aivora)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
--bg-obsidian: #07070D;
--bg-sidebar: #0A0A12;
--card-border: rgba(255, 255, 255, 0.085);
--card-border-hover: rgba(167, 139, 250, 0.34);
--violet-main: #A78BFA;
--violet-bright: #C4B5FD;
--violet-deep: #6D5CE7;
--text-primary: #F5F5FA;
--text-muted: #8E8EA4;
--text-dim: #66667A;
--emerald: #34D399;
--coral: #F87171;
--amber: #FBBF24;
}

html, body, [class*="css"] {
font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
color: var(--text-primary);
}

.stApp {
background-color: var(--bg-obsidian) !important;
background-image:
radial-gradient(ellipse 56% 42% at 74% -6%, rgba(139, 114, 255, 0.34) 0%, rgba(88, 67, 190, 0.14) 40%, rgba(7, 7, 13, 0) 76%),
radial-gradient(ellipse 36% 28% at 15% 100%, rgba(109, 92, 231, 0.12) 0%, rgba(7, 7, 13, 0) 70%);
background-attachment: fixed;
}

[data-testid="stHeader"] {
background: transparent !important;
}

.block-container {
padding-top: 1.4rem !important;
padding-bottom: 2.5rem !important;
padding-left: 2rem !important;
padding-right: 2rem !important;
max-width: 1480px !important;
}

[data-testid="stSidebar"] {
background: linear-gradient(180deg, #0A0A13 0%, #08080F 100%) !important;
border-right: 1px solid rgba(255, 255, 255, 0.065) !important;
}
[data-testid="stSidebar"] > div:first-child {
padding-top: 1.15rem;
padding-left: 0.9rem;
padding-right: 0.9rem;
}

.brand-row {
display: flex;
align-items: center;
justify-content: space-between;
padding: 0.35rem 0.45rem 1.05rem 0.35rem;
margin-bottom: 0.55rem;
border-bottom: 1px solid rgba(255, 255, 255, 0.055);
}
.brand-left {
display: flex;
align-items: center;
gap: 10px;
}
.brand-name {
font-size: 1.22rem;
font-weight: 800;
letter-spacing: -0.02em;
color: #FFFFFF;
}
.brand-pill {
font-size: 0.66rem;
font-weight: 700;
letter-spacing: 0.05em;
text-transform: uppercase;
color: #C4B5FD;
background: rgba(139, 114, 255, 0.16);
border: 1px solid rgba(167, 139, 250, 0.28);
padding: 2px 7px;
border-radius: 999px;
}
.menu-label {
font-size: 0.68rem;
font-weight: 700;
letter-spacing: 0.12em;
text-transform: uppercase;
color: var(--text-dim);
margin: 0.65rem 0 0.4rem 0.55rem;
}

[data-testid="stSidebar"] .stButton > button {
width: 100%;
text-align: left !important;
justify-content: flex-start !important;
background: transparent !important;
border: 1px solid transparent !important;
color: #8E8EA4 !important;
font-weight: 500 !important;
font-size: 0.88rem !important;
padding: 0.56rem 0.8rem !important;
border-radius: 11px !important;
transition: all 0.18s ease !important;
margin-bottom: 2px !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
background: rgba(255, 255, 255, 0.045) !important;
color: #FFFFFF !important;
border-color: rgba(255, 255, 255, 0.07) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
background: linear-gradient(90deg, rgba(167, 139, 250, 0.17) 0%, rgba(255, 255, 255, 0.04) 100%) !important;
border: 1px solid rgba(167, 139, 250, 0.28) !important;
color: #FFFFFF !important;
font-weight: 600 !important;
box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08), 0 4px 14px rgba(109, 92, 231, 0.12) !important;
}

.st-key-sidebar_eval_box {
margin-top: 1.35rem !important;
padding: 1.1rem 0.95rem 0.95rem 0.95rem !important;
border-radius: 18px !important;
background:
radial-gradient(circle at 50% 0%, rgba(167, 139, 250, 0.42), rgba(24, 20, 52, 0.92) 72%),
linear-gradient(180deg, rgba(114, 98, 232, 0.26) 0%, rgba(14, 14, 24, 0.96) 100%) !important;
border: 1px solid rgba(196, 181, 253, 0.26) !important;
box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
}
.sidebar-card-inner {
text-align: center;
}
.sidebar-card-icon {
width: 44px;
height: 44px;
margin: 0 auto 0.65rem auto;
border-radius: 50%;
display: flex;
align-items: center;
justify-content: center;
background: radial-gradient(circle, rgba(221, 214, 254, 0.34) 0%, rgba(109, 92, 231, 0.22) 100%);
border: 1px solid rgba(221, 214, 254, 0.36);
color: #FFFFFF;
font-size: 1.15rem;
box-shadow: 0 0 22px rgba(167, 139, 250, 0.48);
}
.sidebar-card-title {
font-size: 0.95rem;
font-weight: 700;
color: #FFFFFF;
margin-bottom: 0.25rem;
}
.sidebar-card-desc {
font-size: 0.74rem;
line-height: 1.45;
color: rgba(236, 233, 254, 0.78);
margin-bottom: 0.65rem;
}

.st-key-top_cta_eval button,
.st-key-sidebar_cta_eval button {
background: linear-gradient(135deg, #C4B5FD 0%, #A78BFA 100%) !important;
color: #090910 !important;
border: none !important;
border-radius: 12px !important;
font-weight: 700 !important;
font-size: 0.85rem !important;
padding: 0.56rem 1rem !important;
justify-content: center !important;
text-align: center !important;
box-shadow: 0 6px 22px rgba(167, 139, 250, 0.34) !important;
transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
.st-key-top_cta_eval button:hover,
.st-key-sidebar_cta_eval button:hover {
transform: translateY(-1px);
box-shadow: 0 8px 26px rgba(167, 139, 250, 0.52) !important;
color: #090910 !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
background: linear-gradient(160deg, rgba(19, 19, 31, 0.90) 0%, rgba(11, 11, 18, 0.94) 100%) !important;
border: 1px solid var(--card-border) !important;
border-radius: 18px !important;
padding: 0.35rem 0.45rem !important;
box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 12px 30px rgba(0, 0, 0, 0.36) !important;
}

.page-kicker {
font-size: 0.7rem;
font-weight: 700;
letter-spacing: 0.14em;
text-transform: uppercase;
color: var(--text-muted);
margin-bottom: 0.2rem;
}
.page-title {
font-size: 1.85rem;
font-weight: 700;
letter-spacing: -0.025em;
color: #FFFFFF;
margin: 0 0 0.22rem 0;
line-height: 1.2;
}
.page-sub {
font-size: 0.85rem;
color: var(--text-muted);
margin-bottom: 0.2rem;
}

.stTextInput > div > div > input {
background-color: rgba(18, 18, 30, 0.88) !important;
border: 1px solid rgba(255, 255, 255, 0.09) !important;
border-radius: 12px !important;
color: #F5F5FA !important;
font-size: 0.88rem !important;
}
.stTextInput > div > div > input:focus {
border-color: rgba(167, 139, 250, 0.55) !important;
box-shadow: 0 0 0 2px rgba(167, 139, 250, 0.16) !important;
}
.stSelectbox > div > div {
background-color: rgba(18, 18, 30, 0.88) !important;
border: 1px solid rgba(255, 255, 255, 0.09) !important;
border-radius: 11px !important;
}

.kpi-card {
position: relative;
overflow: hidden;
background: linear-gradient(155deg, rgba(22, 22, 36, 0.92) 0%, rgba(12, 12, 20, 0.94) 100%);
border: 1px solid var(--card-border);
border-radius: 18px;
padding: 1.05rem 1.15rem 0.95rem 1.15rem;
min-height: 138px;
box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.07), 0 10px 28px rgba(0, 0, 0, 0.38);
transition: border-color 0.2s ease, transform 0.2s ease;
}
.kpi-card:hover {
border-color: var(--card-border-hover);
transform: translateY(-1px);
}
.kpi-header {
display: flex;
align-items: center;
gap: 10px;
position: relative;
z-index: 2;
}
.kpi-icon-badge {
width: 34px;
height: 34px;
border-radius: 10px;
display: flex;
align-items: center;
justify-content: center;
background: linear-gradient(135deg, rgba(167, 139, 250, 0.28) 0%, rgba(109, 92, 231, 0.14) 100%);
border: 1px solid rgba(196, 181, 253, 0.22);
color: #DDD6FE;
font-size: 0.95rem;
}
.kpi-title {
font-size: 0.84rem;
font-weight: 600;
color: #B4B4C7;
}
.kpi-body {
display: flex;
align-items: flex-end;
justify-content: space-between;
margin-top: 0.72rem;
position: relative;
z-index: 2;
}
.kpi-value {
font-size: 1.92rem;
font-weight: 700;
letter-spacing: -0.03em;
color: #FFFFFF;
line-height: 1.05;
}
.kpi-delta {
font-size: 0.74rem;
font-weight: 600;
margin-top: 0.32rem;
color: var(--emerald);
}
.kpi-delta.violet {
color: #C4B5FD;
}
.kpi-spark {
position: absolute;
right: 0;
bottom: 0;
width: 55%;
height: 82px;
pointer-events: none;
z-index: 1;
}

.glass-panel {
background: linear-gradient(160deg, rgba(19, 19, 31, 0.90) 0%, rgba(11, 11, 18, 0.94) 100%);
border: 1px solid var(--card-border);
border-radius: 18px;
padding: 1.15rem 1.25rem;
box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 12px 30px rgba(0, 0, 0, 0.36);
margin-bottom: 1rem;
}
.panel-head {
display: flex;
align-items: center;
justify-content: space-between;
margin-bottom: 0.85rem;
}
.panel-title {
font-size: 1.04rem;
font-weight: 700;
color: #FFFFFF;
letter-spacing: -0.01em;
}
.panel-badge {
font-size: 0.72rem;
font-weight: 600;
color: #B4B4C7;
background: rgba(255, 255, 255, 0.045);
border: 1px solid rgba(255, 255, 255, 0.08);
padding: 3px 10px;
border-radius: 999px;
}

.topic-row {
display: flex;
align-items: center;
justify-content: space-between;
gap: 12px;
padding: 0.7rem 0.85rem;
margin-bottom: 0.54rem;
border-radius: 13px;
background: rgba(255, 255, 255, 0.025);
border: 1px solid rgba(255, 255, 255, 0.06);
transition: border-color 0.18s ease, background 0.18s ease;
}
.topic-row:last-child {
margin-bottom: 0;
}
.topic-row:hover {
background: rgba(167, 139, 250, 0.065);
border-color: rgba(167, 139, 250, 0.25);
}
.topic-row-left {
display: flex;
align-items: center;
gap: 11px;
min-width: 0;
}
.topic-icon-tile {
width: 36px;
height: 36px;
flex-shrink: 0;
border-radius: 10px;
display: flex;
align-items: center;
justify-content: center;
background: linear-gradient(135deg, rgba(167, 139, 250, 0.22) 0%, rgba(45, 42, 74, 0.45) 100%);
border: 1px solid rgba(196, 181, 253, 0.18);
font-size: 0.95rem;
}
.topic-row-title {
font-size: 0.86rem;
font-weight: 600;
color: #F4F4FA;
white-space: nowrap;
overflow: hidden;
text-overflow: ellipsis;
}
.topic-row-sub {
font-size: 0.73rem;
color: var(--text-muted);
white-space: nowrap;
overflow: hidden;
text-overflow: ellipsis;
margin-top: 1px;
}
.topic-row-right {
text-align: right;
flex-shrink: 0;
}
.sev-tag {
display: inline-flex;
align-items: center;
gap: 5px;
font-size: 0.73rem;
font-weight: 600;
}
.sev-dot {
width: 7px;
height: 7px;
border-radius: 50%;
display: inline-block;
}
.topic-cnt {
font-size: 0.7rem;
color: var(--text-dim);
margin-top: 2px;
}

.dark-table-wrap {
overflow-x: auto;
}
.dark-table {
width: 100%;
border-collapse: collapse;
font-size: 0.83rem;
}
.dark-table th {
text-align: left;
font-size: 0.71rem;
font-weight: 600;
text-transform: uppercase;
letter-spacing: 0.06em;
color: var(--text-dim);
padding: 0.62rem 0.7rem;
border-bottom: 1px solid rgba(255, 255, 255, 0.07);
}
.dark-table td {
padding: 0.68rem 0.7rem;
border-bottom: 1px solid rgba(255, 255, 255, 0.045);
color: #E2E2EE;
vertical-align: middle;
}
.dark-table tr:last-child td {
border-bottom: none;
}
.dark-table tr:hover td {
background: rgba(167, 139, 250, 0.045);
}
.cat-pill {
display: inline-block;
font-size: 0.7rem;
font-weight: 600;
padding: 3px 9px;
border-radius: 999px;
border: 1px solid transparent;
}
.prog-wrap {
display: flex;
align-items: center;
gap: 8px;
}
.prog-track {
width: 70px;
height: 6px;
border-radius: 999px;
background: rgba(255, 255, 255, 0.08);
overflow: hidden;
}
.prog-fill {
height: 100%;
border-radius: 999px;
background: linear-gradient(90deg, #6D5CE7 0%, #C4B5FD 100%);
}

.ai-summary-text {
font-size: 0.84rem;
line-height: 1.62;
color: #B8B8CC;
margin-bottom: 1rem;
}
.mini-grid {
display: grid;
grid-template-columns: 1fr 1fr;
gap: 10px;
}
.mini-card {
background: rgba(255, 255, 255, 0.03);
border: 1px solid rgba(255, 255, 255, 0.07);
border-radius: 13px;
padding: 0.78rem 0.85rem;
}
.mini-card-label {
font-size: 0.72rem;
font-weight: 600;
color: var(--text-muted);
margin-bottom: 0.24rem;
}
.mini-card-val {
font-size: 1.05rem;
font-weight: 700;
color: #FFFFFF;
}
.mini-card-sub {
font-size: 0.72rem;
color: #A78BFA;
margin-top: 0.2rem;
}

.tweet-card {
background: rgba(255, 255, 255, 0.025);
border: 1px solid rgba(255, 255, 255, 0.065);
border-radius: 14px;
padding: 0.82rem 0.95rem;
margin-bottom: 0.6rem;
}
.tweet-meta {
display: flex;
justify-content: space-between;
align-items: center;
font-size: 0.74rem;
color: var(--text-muted);
margin-bottom: 0.4rem;
}
.tweet-body {
font-size: 0.84rem;
line-height: 1.52;
color: #EAEAF4;
}

.stTabs [data-baseweb="tab-list"] {
gap: 8px;
background: rgba(255, 255, 255, 0.03);
padding: 4px;
border-radius: 12px;
border: 1px solid rgba(255, 255, 255, 0.06);
}
.stTabs [data-baseweb="tab"] {
border-radius: 9px;
color: #8E8EA4;
font-weight: 600;
font-size: 0.82rem;
}
.stTabs [aria-selected="true"] {
background: rgba(167, 139, 250, 0.18) !important;
color: #FFFFFF !important;
}
</style>
"""


# ---------------------------------------------------------------------------
# Helper Visualisasi & Komponen HTML
# ---------------------------------------------------------------------------
def build_sparkline_svg(values: list[float], uid: str, stroke: str = "#A78BFA") -> str:
    """Bangun SVG kurva sparkline halus dengan gradient violet + titik puncak bercahaya."""
    vals = np.asarray(values, dtype=float)
    if len(vals) < 2:
        vals = np.array([1.0, 2.0, 1.5, 3.0])

    w, h = 160.0, 72.0
    pad_x, pad_top, pad_bot = 8.0, 14.0, 4.0
    vmin, vmax = float(vals.min()), float(vals.max())
    span = (vmax - vmin) if vmax > vmin else 1.0

    xs = np.linspace(pad_x, w - 2.0, len(vals))
    ys = h - pad_bot - ((vals - vmin) / span) * (h - pad_top - pad_bot)

    pts = list(zip(xs, ys))
    d_line = f"M {pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0 = pts[max(i - 1, 0)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(i + 2, len(pts) - 1)]
        c1x = p1[0] + (p2[0] - p0[0]) / 6.0
        c1y = p1[1] + (p2[1] - p0[1]) / 6.0
        c2x = p2[0] - (p3[0] - p1[0]) / 6.0
        c2y = p2[1] - (p3[1] - p1[1]) / 6.0
        d_line += f" C {c1x:.1f},{c1y:.1f} {c2x:.1f},{c2y:.1f} {p2[0]:.1f},{p2[1]:.1f}"

    d_area = f"{d_line} L {pts[-1][0]:.1f},{h:.1f} L {pts[0][0]:.1f},{h:.1f} Z"
    peak_idx = int(np.argmax(vals))
    px, py = pts[peak_idx]

    return clean_html(
        f"""
        <svg class="kpi-spark" viewBox="0 0 {int(w)} {int(h)}" preserveAspectRatio="none">
          <defs>
            <linearGradient id="grad_{uid}" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="{stroke}" stop-opacity="0.46" />
              <stop offset="100%" stop-color="{stroke}" stop-opacity="0.0" />
            </linearGradient>
          </defs>
          <path d="{d_area}" fill="url(#grad_{uid})" />
          <path d="{d_line}" fill="none" stroke="{stroke}" stroke-width="2.1" stroke-linecap="round" />
          <circle cx="{px:.1f}" cy="{py:.1f}" r="7.5" fill="{stroke}" fill-opacity="0.28" />
          <circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="#EDE9FE" stroke="{stroke}" stroke-width="1.5" />
        </svg>
        """
    )


def render_kpi_card(
    icon: str,
    title: str,
    value: str,
    delta: str,
    spark_vals: list[float],
    uid: str,
    delta_class: str = "",
) -> None:
    svg = build_sparkline_svg(spark_vals, uid=uid)
    render_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-header">
                <div class="kpi-icon-badge">{icon}</div>
                <div class="kpi-title">{html.escape(title)}</div>
            </div>
            <div class="kpi-body">
                <div>
                    <div class="kpi-value">{html.escape(value)}</div>
                    <div class="kpi-delta {delta_class}">{html.escape(delta)}</div>
                </div>
            </div>
            {svg}
        </div>
        """
    )


def apply_dark_plotly(fig: go.Figure, height: int = 360) -> go.Figure:
    """Terapkan tema gelap transparan + grid vertikal tipis seperti referensi Aivora."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#D6D6E6", size=12),
        margin=dict(l=16, r=16, t=24, b=24),
        hoverlabel=dict(
            bgcolor="#141424",
            bordercolor="rgba(167,139,250,0.45)",
            font=dict(color="#FFFFFF", size=12),
        ),
        legend=dict(
            bgcolor="rgba(12,12,20,0.65)",
            bordercolor="rgba(255,255,255,0.08)",
            borderwidth=1,
            font=dict(size=11, color="#C8C8DC"),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.055)",
        griddash="dot",
        zeroline=False,
        linecolor="rgba(255,255,255,0.08)",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.045)",
        zeroline=False,
        linecolor="rgba(255,255,255,0.08)",
    )
    return fig


def category_badge_html(category: str) -> str:
    styles = {
        "Krisis": ("rgba(248,113,113,0.16)", "#FCA5A5", "rgba(248,113,113,0.32)"),
        "Tata Kelola": ("rgba(251,146,60,0.16)", "#FDBA74", "rgba(251,146,60,0.32)"),
        "Opini Warga": ("rgba(167,139,250,0.18)", "#DDD6FE", "rgba(167,139,250,0.35)"),
        "Kebijakan": ("rgba(96,165,250,0.16)", "#93C5FD", "rgba(96,165,250,0.32)"),
        "Program": ("rgba(52,211,153,0.16)", "#6EE7B7", "rgba(52,211,153,0.32)"),
        "Ekonomi": ("rgba(251,191,36,0.16)", "#FDE68A", "rgba(251,191,36,0.32)"),
    }
    bg, fg, bd = styles.get(category, ("rgba(148,163,184,0.16)", "#CBD5E1", "rgba(148,163,184,0.3)"))
    return (
        f'<span class="cat-pill" style="background:{bg};color:{fg};border-color:{bd};">'
        f"{html.escape(category)}</span>"
    )


def severity_html(severity: str) -> str:
    colors = {
        "Tinggi": "#F87171",
        "Sedang": "#FBBF24",
        "Stabil": "#34D399",
    }
    c = colors.get(severity, "#A78BFA")
    return (
        f'<span class="sev-tag" style="color:{c};">'
        f'<span class="sev-dot" style="background:{c};box-shadow:0 0 8px {c};"></span>'
        f"{html.escape(severity)}</span>"
    )


# ---------------------------------------------------------------------------
# Sidebar Navigasi (4 Halaman Sesuai Tujuan Penelitian)
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    ("Dashboard", "⊞", "Dashboard"),
    ("Eksplorasi Topik", "◎", "Eksplorasi Topik"),
    ("Evaluasi & Reduksi", "◈", "Evaluasi & Reduksi"),
    ("Media & Engagement", "▤", "Media & Engagement"),
]


def render_sidebar() -> str:
    if "active_page" not in st.session_state or st.session_state["active_page"] not in {k for k, _, _ in NAV_ITEMS}:
        st.session_state["active_page"] = "Dashboard"

    with st.sidebar:
        render_html(
            """
            <div class="brand-row">
                <div class="brand-left">
                    <svg width="28" height="28" viewBox="0 0 32 32" fill="none">
                        <rect width="32" height="32" rx="9" fill="url(#logo_g)" fill-opacity="0.18"/>
                        <path d="M9 22C9 15.5 13 9 16 9C19 9 23 15.5 23 22C23 23.8 20.5 24.5 18.8 23.2L16 20.8L13.2 23.2C11.5 24.5 9 23.8 9 22Z" stroke="#FFFFFF" stroke-width="2.4" stroke-linejoin="round"/>
                        <circle cx="16" cy="15.2" r="2.1" fill="#C4B5FD"/>
                        <defs>
                            <linearGradient id="logo_g" x1="0" y1="0" x2="32" y2="32">
                                <stop stop-color="#C4B5FD"/>
                                <stop offset="1" stop-color="#6D5CE7"/>
                            </linearGradient>
                        </defs>
                    </svg>
                    <span class="brand-name">MBG Pulse</span>
                </div>
                <span class="brand-pill">BERTopic</span>
            </div>
            <div class="menu-label">MENU</div>
            """
        )

        for key, icon, label in NAV_ITEMS:
            is_active = st.session_state["active_page"] == key
            if st.button(
                f"{icon}   {label}",
                key=f"nav_{key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = key
                st.rerun()

        with st.container(key="sidebar_eval_box"):
            render_html(
                """
                <div class="sidebar-card-inner">
                    <div class="sidebar-card-icon">◈</div>
                    <div class="sidebar-card-title">Ringkasan Evaluasi</div>
                    <div class="sidebar-card-desc">
                        Reduksi 28 → 12 topik berbasis Coherence, Topic Diversity & Silhouette vs baseline.
                    </div>
                </div>
                """
            )
            if st.button("◈  Lihat Evaluasi Model", key="sidebar_cta_eval", width="stretch"):
                st.session_state["active_page"] = "Evaluasi & Reduksi"
                st.rerun()

        render_html(
            """
            <div style="margin-top:1.1rem;padding:0 0.4rem;font-size:0.71rem;color:#66667A;line-height:1.5;">
                Final Project Data Mining<br>
                Task: Cluster Analysis (Topic Modeling)<br>
                Dataset: Twitter/X MBG (Mei–Okt 2026)
            </div>
            """
        )

    return st.session_state["active_page"]


# ---------------------------------------------------------------------------
# Halaman 1: Dashboard Utama (Referensi Aivora)
# ---------------------------------------------------------------------------
def page_dashboard(bundle: DashboardBundle, summary_df: pd.DataFrame) -> None:
    df = bundle.df
    df_tot = bundle.df_tot
    df_red = bundle.df_red_eval

    # Top Bar: Kicker + Title + Inline Search + Lavender CTA Pill
    c_title, c_search, c_cta = st.columns([2.2, 1.4, 0.9], vertical_alignment="bottom")
    with c_title:
        render_html(
            """
            <div class="page-kicker">DASHBOARD</div>
            <div class="page-title">Topic Modeling Program MBG</div>
            <div class="page-sub">Identifikasi percakapan publik Twitter/X (Mei–Oktober 2026) · 12 Topik Final BERTopic</div>
            """
        )
    with c_search:
        search_q = st.text_input(
            "Cari topik atau kata kunci",
            placeholder="🔍 Cari topik, kata kunci, atau tweet...",
            label_visibility="collapsed",
            key="dash_search",
        )
    with c_cta:
        if st.button("◈ Lihat Evaluasi", key="top_cta_eval", width="stretch"):
            st.session_state["active_page"] = "Evaluasi & Reduksi"
            st.rerun()

    render_html("<div style='height:12px;'></div>")

    # Row 1: 4 KPI Sparkline Cards
    monthly_counts = (
        df["bulan"].value_counts().sort_index().tolist()
        if "bulan" in df.columns
        else [375, 1550, 1000, 697, 995, 396]
    )
    topic_counts_spark = summary_df["count"].tolist()[:8][::-1]

    bertopic_row = bundle.df_comp[bundle.df_comp["Model"].str.contains("BERTopic", case=False)]
    cv_val = float(bertopic_row["Coherence c_v"].iloc[0]) if not bertopic_row.empty else 0.7558
    div_val = (
        float(bertopic_row["Topic Diversity"].iloc[0])
        if ("Topic Diversity" in bertopic_row.columns and not bertopic_row.empty)
        else 0.8917
    )
    sil_val = float(bertopic_row["Silhouette"].iloc[0]) if not bertopic_row.empty else 0.3968

    cv_spark = df_red["Coherence c_v"].tolist()[::-1] if not df_red.empty else [0.67, 0.73, 0.76, 0.756, 0.745, 0.749]
    div_spark = (
        df_red["Topic Diversity"].tolist()
        if ("Topic Diversity" in df_red.columns and not df_red.empty)
        else [0.78, 0.85, 0.89, 0.89, 0.91]
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            icon="◫",
            title="Total Tweet Bersih",
            value=f"{len(df):,}",
            delta="80,5% retensi dari 6.229 raw",
            spark_vals=monthly_counts,
            uid="kpi1",
        )
    with k2:
        render_kpi_card(
            icon="◈",
            title="Topik Non-Outlier",
            value=f"{len(bundle.reduced_ids)}",
            delta="Tereduksi dari 28 topik awal",
            spark_vals=topic_counts_spark,
            uid="kpi2",
            delta_class="violet",
        )
    with k3:
        render_kpi_card(
            icon="✦",
            title="Coherence Score (c_v)",
            value=f"{cv_val:.4f}",
            delta="+0,0065 setelah reduksi",
            spark_vals=cv_spark,
            uid="kpi3",
        )
    with k4:
        render_kpi_card(
            icon="◎",
            title="Topic Diversity",
            value=f"{div_val * 100:.1f}%",
            delta=f"Silhouette UMAP {sil_val:.4f}",
            spark_vals=div_spark,
            uid="kpi4",
        )

    render_html("<div style='height:14px;'></div>")

    # Filter tabel jika ada query pencarian
    filtered_summary = summary_df.copy()
    if search_q.strip():
        q = search_q.strip().lower()
        mask = (
            filtered_summary["title"].str.lower().str.contains(q, na=False)
            | filtered_summary["keywords_full"].str.lower().str.contains(q, na=False)
            | filtered_summary["category"].str.lower().str.contains(q, na=False)
        )
        filtered_summary = filtered_summary[mask]

    # Row 2: Middle Bento Grid — Topik Prioritas (kiri) + Dinamika Timeline (kanan)
    col_left, col_right = st.columns([1.05, 1.55], gap="medium")

    with col_left:
        top_items = (filtered_summary if not filtered_summary.empty else summary_df).head(6)
        rows_html = []
        for _, r in top_items.iterrows():
            rows_html.append(
                f"""
                <div class="topic-row">
                    <div class="topic-row-left">
                        <div class="topic-icon-tile">{r['icon']}</div>
                        <div style="min-width:0;">
                            <div class="topic-row-title">T{int(r['topic'])} · {html.escape(r['title'])}</div>
                            <div class="topic-row-sub">{html.escape(r['keywords'])}</div>
                        </div>
                    </div>
                    <div class="topic-row-right">
                        {severity_html(r['severity'])}
                        <div class="topic-cnt">{int(r['count']):,} tweet ({r['share_pct']:.1f}%)</div>
                    </div>
                </div>
                """
            )
        render_html(
            f"""
            <div class="glass-panel">
                <div class="panel-head">
                    <div class="panel-title">Topik Prioritas MBG</div>
                    <div class="panel-badge">Top {len(top_items)} Volume</div>
                </div>
                {''.join(rows_html)}
            </div>
            """
        )

    with col_right:
        with st.container(border=True):
            h_l, h_r = st.columns([1.55, 1.25], vertical_alignment="center")
            with h_l:
                render_html('<div class="panel-title" style="padding-left:4px;">Dinamika Topik Sepanjang Waktu</div>')
            with h_r:
                chart_mode = st.radio(
                    "Mode grafik",
                    ["Tren Garis", "Timeline Puncak"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="dash_timeline_mode",
                )

            tot_clean = df_tot[df_tot["Topic"] != -1].copy()
            tot_clean["Timestamp_dt"] = pd.to_datetime(tot_clean["Timestamp"])
            tot_clean = tot_clean.sort_values("Timestamp_dt")
            top6_ids = summary_df["topic"].head(6).tolist()

            if chart_mode == "Tren Garis":
                fig = go.Figure()
                for tid in top6_ids:
                    sub = tot_clean[tot_clean["Topic"] == tid]
                    meta = get_topic_info_meta(tid, bundle.topic_reps)
                    fig.add_trace(
                        go.Scatter(
                            x=sub["Timestamp_dt"],
                            y=sub["Frequency"],
                            mode="lines+markers",
                            name=meta["short"],
                            line=dict(color=meta["color"], width=2.6, shape="spline"),
                            marker=dict(size=7, line=dict(width=1.5, color="#090910")),
                            hovertemplate=(
                                f"<b>{meta['short']}</b><br>"
                                "Periode: %{x|%d %b %Y}<br>"
                                "Volume: %{y} tweet<extra></extra>"
                            ),
                        )
                    )
                apply_dark_plotly(fig, height=390)
                fig.update_layout(
                    xaxis_title="",
                    yaxis_title="Frekuensi Tweet",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    margin=dict(l=14, r=14, t=42, b=14),
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
            else:
                fig = go.Figure()
                peak_rows = []
                for tid in top6_ids:
                    sub = tot_clean[tot_clean["Topic"] == tid].sort_values("Timestamp_dt")
                    if sub.empty:
                        continue
                    peak_idx = int(sub["Frequency"].idxmax())
                    peak_row = sub.loc[peak_idx]
                    active = sub[sub["Frequency"] >= sub["Frequency"].max() * 0.35]
                    start_dt = active["Timestamp_dt"].min()
                    end_dt = active["Timestamp_dt"].max()
                    if start_dt == end_dt:
                        end_dt = start_dt + pd.Timedelta(days=22)
                    else:
                        end_dt = end_dt + pd.Timedelta(days=14)
                    meta = get_topic_info_meta(tid, bundle.topic_reps)
                    peak_rows.append(
                        (meta["short"], start_dt, end_dt, peak_row["Timestamp_dt"], int(peak_row["Frequency"]), meta["color"])
                    )

                peak_rows.sort(key=lambda x: x[3])
                for lbl, sdt, edt, pdt, pfreq, col in peak_rows:
                    fig.add_trace(
                        go.Scatter(
                            x=[sdt, edt],
                            y=[lbl, lbl],
                            mode="lines",
                            line=dict(color=col, width=22),
                            opacity=0.25,
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[sdt, edt],
                            y=[lbl, lbl],
                            mode="lines",
                            line=dict(color=col, width=3.5),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[pdt],
                            y=[lbl],
                            mode="markers+text",
                            text=[f" Puncak: {pfreq} tweet"],
                            textposition="middle right",
                            textfont=dict(size=11, color="#EDE9FE"),
                            marker=dict(size=13, color=col, line=dict(width=2.5, color="#FFFFFF")),
                            showlegend=False,
                            hovertemplate=f"<b>{lbl}</b><br>Puncak: {pd.Timestamp(pdt):%d %b %Y} ({pfreq} tweet)<extra></extra>",
                        )
                    )

                apply_dark_plotly(fig, height=390)
                fig.update_layout(
                    xaxis_title="",
                    yaxis_title="",
                    yaxis=dict(autorange="reversed", showgrid=False),
                    margin=dict(l=10, r=95, t=20, b=14),
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # Row 3: Bottom Bento Grid — Tabel Ringkasan Klaster (kiri) + Insight & Implikasi (kanan)
    b_left, b_right = st.columns([1.62, 0.98], gap="medium")

    with b_left:
        table_df = filtered_summary if not filtered_summary.empty else summary_df
        max_share = float(summary_df["share_pct"].max()) or 1.0
        tr_list = []
        for _, r in table_df.iterrows():
            bar_w = min(100.0, (float(r["share_pct"]) / max_share) * 100.0)
            tr_list.append(
                f"""
                <tr>
                    <td style="font-weight:600;color:#FFFFFF;white-space:nowrap;">T{int(r['topic'])} · {html.escape(r['title'])}</td>
                    <td style="color:#9B9BB2;font-size:0.78rem;">{html.escape(r['keywords'])}</td>
                    <td>{category_badge_html(r['category'])}</td>
                    <td style="font-weight:600;white-space:nowrap;">{int(r['count']):,}</td>
                    <td style="color:#C4B5FD;font-weight:600;white-space:nowrap;">{r['avg_likes']:.1f}</td>
                    <td>
                        <div class="prog-wrap">
                            <div class="prog-track"><div class="prog-fill" style="width:{bar_w:.1f}%;"></div></div>
                            <span style="font-size:0.75rem;color:#C8C8DC;">{r['share_pct']:.1f}%</span>
                        </div>
                    </td>
                </tr>
                """
            )
        render_html(
            f"""
            <div class="glass-panel">
                <div class="panel-head">
                    <div class="panel-title">Ringkasan Klaster Topik MBG</div>
                    <div class="panel-badge">{len(table_df)} dari 12 Topik</div>
                </div>
                <div class="dark-table-wrap">
                    <table class="dark-table">
                        <thead>
                            <tr>
                                <th>Topik</th>
                                <th>Kata Kunci c-TF-IDF</th>
                                <th>Kategori</th>
                                <th>Tweet</th>
                                <th>Avg Likes</th>
                                <th>Proporsi</th>
                            </tr>
                        </thead>
                        <tbody>{''.join(tr_list)}</tbody>
                    </table>
                </div>
            </div>
            """
        )

    with b_right:
        t3_row = summary_df[summary_df["topic"] == 3]
        t7_row = summary_df[summary_df["topic"] == 7]
        t0_row = summary_df[summary_df["topic"] == 0]
        t3_warga = float(t3_row["warga_pct"].iloc[0]) if not t3_row.empty else 97.1
        t7_likes = float(t7_row["avg_likes"].iloc[0]) if not t7_row.empty else 360.9
        t0_cnt = int(t0_row["count"].iloc[0]) if not t0_row.empty else 749

        render_html(
            f"""
            <div class="glass-panel">
                <div class="panel-head">
                    <div class="panel-title">✦ Insight & Implikasi</div>
                    <div class="panel-badge">BERTopic</div>
                </div>
                <div class="ai-summary-text">
                    Percakapan publik Program MBG didominasi isu <b>kegagalan operasional & tata kelola</b>:
                    <b>Kasus Keracunan (T0)</b> memuncak drastis pada Agustus 2026 ({t0_cnt:,} tweet), sedangkan
                    <b>Penutupan Dapur SPPG (T7)</b> dan <b>Kritik Warga (T3)</b> memicu interaksi organik tertinggi.<br><br>
                    Terlihat <b>gap agenda</b> yang tajam: media fokus pada korupsi & pejabat (T1, T4, T11),
                    sementara kritik informal warga ({t3_warga:.1f}% non-media) berlangsung konstan tiap bulan.
                    Mitigasi <i>food safety</i>, audit dapur SPPG, dan <i>social listening</i> menjadi prioritas utama.
                </div>
                <div class="mini-grid">
                    <div class="mini-card">
                        <div class="mini-card-label">Engagement Tertinggi</div>
                        <div class="mini-card-val">{t7_likes:.1f} Likes</div>
                        <div class="mini-card-sub">T7 Dapur SPPG & T3 Kritik</div>
                    </div>
                    <div class="mini-card">
                        <div class="mini-card-label">Suara Organik Warga</div>
                        <div class="mini-card-val">{t3_warga:.1f}%</div>
                        <div class="mini-card-sub">Non-media pada Topik T3</div>
                    </div>
                    <div class="mini-card">
                        <div class="mini-card-label">Puncak Krisis</div>
                        <div class="mini-card-val">Agt 2026</div>
                        <div class="mini-card-sub">411 tweet T0 dalam 1 periode</div>
                    </div>
                    <div class="mini-card">
                        <div class="mini-card-label">Outlier Dipisahkan</div>
                        <div class="mini-card-val">{int((df['topic'] == -1).sum()):,}</div>
                        <div class="mini-card-sub">24,9% noise oleh HDBSCAN</div>
                    </div>
                </div>
            </div>
            """
        )

    # Jika user mengetik pencarian di top bar, tampilkan juga cuplikan tweet yang cocok
    if search_q.strip():
        q = search_q.strip().lower()
        tweet_matches = df[df["clean_text"].fillna("").str.lower().str.contains(q, na=False)].head(6)
        cards_html = []
        for _, row in tweet_matches.iterrows():
            meta = get_topic_info_meta(int(row["topic"]), bundle.topic_reps)
            src_lbl = "Akun Media" if bool(row.get("is_media", False)) else "Warga"
            dt_str = pd.Timestamp(row["created_at_dt"]).strftime("%d %b %Y %H:%M") if pd.notna(row["created_at_dt"]) else "-"
            cards_html.append(
                f"""
                <div class="tweet-card">
                    <div class="tweet-meta">
                        <span><b>@{html.escape(str(row.get('username', 'user')))}</b> · {src_lbl} · {dt_str}</span>
                        <span style="color:{meta['color']};font-weight:600;">{html.escape(meta['short'])}</span>
                    </div>
                    <div class="tweet-body">{html.escape(str(row.get('full_text', row['clean_text'])))}</div>
                </div>
                """
            )
        body = (
            "".join(cards_html)
            if cards_html
            else '<div style="color:#8E8EA4;font-size:0.84rem;">Tidak ada tweet yang mengandung kata kunci tersebut.</div>'
        )
        render_html(
            f"""
            <div class="glass-panel">
                <div class="panel-head">
                    <div class="panel-title">Hasil Pencarian Tweet: "{html.escape(search_q)}"</div>
                    <div class="panel-badge">{len(tweet_matches)} cuplikan ditampilkan</div>
                </div>
                {body}
            </div>
            """
        )


# ---------------------------------------------------------------------------
# Halaman 2: Eksplorasi Topik (MDS, UMAP 2D, c-TF-IDF, Tweet Explorer)
# ---------------------------------------------------------------------------
def page_eksplorasi(bundle: DashboardBundle, summary_df: pd.DataFrame) -> None:
    render_html(
        """
        <div class="page-kicker">EKSPLORASI KLASTER</div>
        <div class="page-title">Peta Semantik & Eksplorasi 12 Topik</div>
        <div class="page-sub">Visualisasi jarak antar-topik (MDS), sebaran 5.013 dokumen (UMAP 2D), bobot c-TF-IDF, dan penelusuran tweet</div>
        """
    )
    render_html("<div style='height:10px;'></div>")

    c1, c2 = st.columns([1.05, 1.35], gap="medium")

    with c1:
        with st.container(border=True):
            render_html(
                '<div class="panel-head"><div class="panel-title">Intertopic Distance Map 2D</div><div class="panel-badge">MDS Cosine</div></div>'
            )
            mds_coords = get_mds_coords(bundle)
            fig_mds = go.Figure()
            max_cnt = float(summary_df["count"].max()) or 1.0
            for idx, tid in enumerate(bundle.reduced_ids):
                meta = get_topic_info_meta(tid, bundle.topic_reps)
                cnt = int((bundle.df["topic"] == tid).sum())
                kws = ", ".join(w for w, _ in bundle.topic_reps.get(tid, [])[:5])
                size_px = 22 + (cnt / max_cnt) * 44
                fig_mds.add_trace(
                    go.Scatter(
                        x=[mds_coords[idx, 0]],
                        y=[mds_coords[idx, 1]],
                        mode="markers+text",
                        text=[f"T{tid}"],
                        textposition="middle center",
                        textfont=dict(color="#FFFFFF", size=10, family="Plus Jakarta Sans"),
                        marker=dict(
                            size=size_px,
                            color=meta["color"],
                            opacity=0.80,
                            line=dict(width=1.6, color="#FFFFFF"),
                        ),
                        name=meta["short"],
                        showlegend=False,
                        hovertemplate=(
                            f"<b>{meta['short']}</b><br>"
                            f"Kategori: {meta['category']}<br>"
                            f"Volume: {cnt:,} tweet<br>"
                            f"Kata kunci: {kws}<extra></extra>"
                        ),
                    )
                )
            apply_dark_plotly(fig_mds, height=420)
            fig_mds.update_layout(xaxis_title="Dimensi MDS-1", yaxis_title="Dimensi MDS-2")
            st.plotly_chart(fig_mds, width="stretch", config={"displayModeBar": False})

    with c2:
        with st.container(border=True):
            h1, h2 = st.columns([1.8, 1.0], vertical_alignment="center")
            with h1:
                render_html('<div class="panel-title">Peta Sebaran 5.013 Dokumen (UMAP 2D)</div>')
            with h2:
                show_out = st.toggle("Tampilkan Outlier (-1)", value=True, key="umap_show_out")

            fig_u = go.Figure()
            df_u = pd.DataFrame(
                {
                    "x": bundle.umap_2d[:, 0],
                    "y": bundle.umap_2d[:, 1],
                    "topic": bundle.df["topic"].to_numpy(),
                    "snippet": bundle.df["clean_text"].fillna("").str.slice(0, 95).to_numpy(),
                }
            )
            if show_out:
                out_sub = df_u[df_u["topic"] == -1]
                fig_u.add_trace(
                    go.Scattergl(
                        x=out_sub["x"],
                        y=out_sub["y"],
                        mode="markers",
                        name=f"Outlier (-1) [{len(out_sub):,}]",
                        marker=dict(size=4.5, color="#475569", opacity=0.32),
                        customdata=out_sub["snippet"],
                        hovertemplate="<b>Outlier (-1)</b><br>%{customdata}...<extra></extra>",
                    )
                )
            for tid in bundle.reduced_ids:
                sub = df_u[df_u["topic"] == tid]
                meta = get_topic_info_meta(tid, bundle.topic_reps)
                fig_u.add_trace(
                    go.Scattergl(
                        x=sub["x"],
                        y=sub["y"],
                        mode="markers",
                        name=meta["short"],
                        marker=dict(size=5.5, color=meta["color"], opacity=0.78),
                        customdata=sub["snippet"],
                        hovertemplate=f"<b>{meta['short']}</b><br>%{{customdata}}...<extra></extra>",
                    )
                )
            apply_dark_plotly(fig_u, height=420)
            fig_u.update_layout(
                xaxis_title="UMAP-1",
                yaxis_title="UMAP-2",
                legend=dict(font=dict(size=9.5), itemsizing="constant"),
            )
            st.plotly_chart(fig_u, width="stretch", config={"displayModeBar": False})

    render_html("<div style='height:8px;'></div>")

    with st.container(border=True):
        render_html(
            '<div class="panel-head"><div class="panel-title">Inspektor Topik & Sampel Tweet</div><div class="panel-badge">c-TF-IDF & Kualitatif</div></div>'
        )
        f1, f2, f3 = st.columns([1.6, 1.0, 1.4])
        topic_options = {get_topic_info_meta(tid, bundle.topic_reps)["short"]: tid for tid in bundle.reduced_ids}
        with f1:
            chosen_lbl = st.selectbox("Pilih Topik", list(topic_options.keys()), key="exp_topic_sel")
            chosen_tid = topic_options[chosen_lbl]
        with f2:
            src_filter = st.selectbox("Filter Akun", ["Semua", "Warga (Non-Media)", "Akun Media"], key="exp_src_sel")
        with f3:
            kw_filter = st.text_input("Filter kata dalam tweet", placeholder="Ketik kata...", key="exp_kw_filter")

        meta = get_topic_info_meta(chosen_tid, bundle.topic_reps)
        sub_df = bundle.df[bundle.df["topic"] == chosen_tid].copy()
        if src_filter == "Warga (Non-Media)":
            sub_df = sub_df[~sub_df["is_media"]]
        elif src_filter == "Akun Media":
            sub_df = sub_df[sub_df["is_media"]]
        if kw_filter.strip():
            sub_df = sub_df[sub_df["clean_text"].fillna("").str.contains(kw_filter.strip(), case=False, na=False)]

        d_left, d_right = st.columns([1.05, 1.45], gap="medium")
        with d_left:
            kw_pairs = bundle.topic_reps.get(chosen_tid, [])[:10][::-1]
            fig_kw = go.Figure(
                go.Bar(
                    x=[s for _, s in kw_pairs],
                    y=[w for w, _ in kw_pairs],
                    orientation="h",
                    marker=dict(color=meta["color"], line=dict(width=0)),
                    hovertemplate="Kata: <b>%{y}</b><br>Skor c-TF-IDF: %{x:.4f}<extra></extra>",
                )
            )
            apply_dark_plotly(fig_kw, height=340)
            fig_kw.update_layout(xaxis_title="Skor c-TF-IDF", yaxis_title="", margin=dict(l=10, r=12, t=12, b=24))
            st.plotly_chart(fig_kw, width="stretch", config={"displayModeBar": False})

            render_html(
                f"""
                <div class="mini-card" style="margin-top:8px;">
                    <div class="mini-card-label">Implikasi Topik {chosen_tid}</div>
                    <div style="font-size:0.82rem;color:#DDD6FE;line-height:1.55;">{html.escape(meta['implication'])}</div>
                </div>
                """
            )

        with d_right:
            st.caption(f"Menampilkan hingga 8 tweet teratas (diurutkan berdasarkan Likes) dari {len(sub_df):,} tweet yang cocok.")
            sort_col = "favorite_count" if "favorite_count" in sub_df.columns else "created_at_dt"
            cards = []
            for _, row in sub_df.sort_values(sort_col, ascending=False).head(8).iterrows():
                src_lbl = "Media" if bool(row.get("is_media", False)) else "Warga"
                dt_str = pd.Timestamp(row["created_at_dt"]).strftime("%d %b %Y") if pd.notna(row["created_at_dt"]) else "-"
                likes = int(row.get("favorite_count", 0))
                rts = int(row.get("retweet_count", 0))
                cards.append(
                    f"""
                    <div class="tweet-card">
                        <div class="tweet-meta">
                            <span><b>@{html.escape(str(row.get('username', 'user')))}</b> · {src_lbl} · {dt_str}</span>
                            <span>♥ {likes:,} · ↻ {rts:,}</span>
                        </div>
                        <div class="tweet-body">{html.escape(str(row.get('full_text', row['clean_text'])))}</div>
                    </div>
                    """
                )
            render_html("".join(cards) if cards else '<div style="color:#8E8EA4;">Tidak ada tweet cocok.</div>')


# ---------------------------------------------------------------------------
# Halaman 3: Evaluasi & Reduksi Topik (Alur Opsi 1 Lengkap)
# ---------------------------------------------------------------------------
def page_evaluasi(bundle: DashboardBundle) -> None:
    render_html(
        """
        <div class="page-kicker">EVALUASI & TUNING MODEL</div>
        <div class="page-title">Evaluasi Awal, Reduksi Topik & Baseline</div>
        <div class="page-sub">Alur evaluasi sistematis: Model Awal (28 topik) → Uji Skenario Reduksi (28 → 12) → Perbandingan K-Means & NMF</div>
        """
    )
    render_html("<div style='height:10px;'></div>")

    df_red = bundle.df_red_eval
    df_comp = bundle.df_comp

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("◈", "Model Awal → Final", "28 → 12", "Reduksi berbasis evaluasi", [28, 14, 12, 11, 9, 7], "ev1", "violet")
    with k2:
        render_kpi_card(
            "✦",
            "Coherence c_v Final",
            "0.7558",
            "Naik dari 0.7493 (awal)",
            df_red["Coherence c_v"].tolist() if not df_red.empty else [0.749, 0.756],
            "ev2",
        )
    with k3:
        render_kpi_card(
            "◎",
            "Topic Diversity Final",
            "0.8917",
            "Naik +0.1096 dari 0.7821",
            df_red["Topic Diversity"].tolist() if "Topic Diversity" in df_red.columns else [0.782, 0.892],
            "ev3",
        )
    with k4:
        render_kpi_card("◫", "Silhouette (UMAP 5D)", "0.3968", "vs K-Means 0.013 / NMF 0.015", [0.013, 0.0146, 0.3968], "ev4")

    render_html("<div style='height:12px;'></div>")

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Eksperimen Reduksi (28 → 12)",
            "2. Diagnostik Kemiripan Topik Awal",
            "3. Perbandingan Baseline (K-Means & NMF)",
        ]
    )

    with tab1:
        with st.container(border=True):
            render_html(
                '<div class="panel-head"><div class="panel-title">Evaluasi Trade-off Skenario Reduksi Topik</div><div class="panel-badge">nr_topics = 13 Dipilih</div></div>'
            )
            if not df_red.empty:
                fig_trade = go.Figure()
                x_lbls = [
                    f"{row['Skenario'].replace(' (Dipilih)', ' ★')}<br>({int(row['Topik Non-Outlier'])} topik)"
                    for _, row in df_red.iterrows()
                ]
                fig_trade.add_trace(
                    go.Scatter(
                        x=x_lbls,
                        y=df_red["Coherence c_v"],
                        mode="lines+markers+text",
                        name="Coherence c_v",
                        text=[f"{v:.4f}" for v in df_red["Coherence c_v"]],
                        textposition="top center",
                        line=dict(color="#60A5FA", width=2.8),
                        marker=dict(size=9),
                    )
                )
                if "Topic Diversity" in df_red.columns:
                    fig_trade.add_trace(
                        go.Scatter(
                            x=x_lbls,
                            y=df_red["Topic Diversity"],
                            mode="lines+markers+text",
                            name="Topic Diversity",
                            text=[f"{v:.4f}" for v in df_red["Topic Diversity"]],
                            textposition="top center",
                            line=dict(color="#C084FC", width=2.8),
                            marker=dict(size=9, symbol="square"),
                        )
                    )
                fig_trade.add_trace(
                    go.Scatter(
                        x=x_lbls,
                        y=df_red["Silhouette (UMAP)"],
                        mode="lines+markers+text",
                        name="Silhouette (UMAP 5D)",
                        text=[f"{v:.4f}" for v in df_red["Silhouette (UMAP)"]],
                        textposition="bottom center",
                        line=dict(color="#34D399", width=2.8),
                        marker=dict(size=9, symbol="triangle-up"),
                    )
                )
                apply_dark_plotly(fig_trade, height=390)
                fig_trade.update_layout(
                    yaxis_title="Nilai Metrik",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_trade, width="stretch", config={"displayModeBar": False})
                st.dataframe(df_red, width="stretch", hide_index=True)
            else:
                st.info("File `evaluasi_reduksi_topik.csv` belum ditemukan.")

    with tab2:
        with st.container(border=True):
            use_initial = bundle.initial_embs is not None and bundle.initial_reps is not None
            if use_initial:
                render_html(
                    '<div class="panel-head"><div class="panel-title">Matriks Kemiripan Kosinus 28 Topik Awal (Diagnostik Sebelum Reduksi)</div><div class="panel-badge">28 × 28 Cosine Similarity</div></div>'
                )
                non_out_awal = sorted(k for k in bundle.initial_keys_all if k != -1)
                sim_mat, _ = compute_cosine_similarity_matrix(bundle.initial_embs, bundle.initial_keys_all, non_out_awal)
                labels_hm = [
                    f"T{t}: {', '.join(w for w, _ in bundle.initial_reps.get(t, [])[:2])}"
                    for t in non_out_awal
                ]
            else:
                render_html(
                    '<div class="panel-head"><div class="panel-title">Matriks Kemiripan Kosinus 12 Topik Final</div><div class="panel-badge">12 × 12 Cosine Similarity</div></div>'
                )
                sim_mat, _ = compute_cosine_similarity_matrix(bundle.topic_embs, bundle.topic_keys_all, bundle.reduced_ids)
                labels_hm = [get_topic_info_meta(t, bundle.topic_reps)["short"] for t in bundle.reduced_ids]

            fig_hm = go.Figure(
                data=go.Heatmap(
                    z=sim_mat,
                    x=labels_hm,
                    y=labels_hm,
                    colorscale="Purples",
                    zmin=0.25,
                    zmax=1.0,
                    hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Cosine Similarity: %{z:.3f}<extra></extra>",
                )
            )
            apply_dark_plotly(fig_hm, height=620)
            fig_hm.update_layout(
                xaxis=dict(tickangle=45, tickfont=dict(size=9.5)),
                yaxis=dict(autorange="reversed", tickfont=dict(size=9.5)),
                margin=dict(l=16, r=16, t=16, b=90),
            )
            st.plotly_chart(fig_hm, width="stretch", config={"displayModeBar": False})

            if not bundle.df_hier.empty:
                st.markdown("**Urutan Penggabungan Hierarkis Terdekat (`hierarchical_topics.csv`)**")
                st.dataframe(
                    bundle.df_hier[["Parent_ID", "Parent_Name", "Topics", "Distance"]].head(12),
                    width="stretch",
                    hide_index=True,
                )

    with tab3:
        with st.container(border=True):
            render_html(
                '<div class="panel-head"><div class="panel-title">Perbandingan Model Baseline (k = 12 Topik)</div><div class="panel-badge">BERTopic vs K-Means vs NMF</div></div>'
            )
            if not df_comp.empty:
                cols_bar = st.columns(3)
                metric_specs = [
                    ("Coherence c_v", "Coherence c_v", ["#A78BFA", "#60A5FA", "#38BDF8"]),
                    ("Topic Diversity", "Topic Diversity", ["#C084FC", "#818CF8", "#34D399"]),
                    ("Silhouette", "Silhouette Score", ["#34D399", "#64748B", "#64748B"]),
                ]
                for col_slot, (m_col, m_title, colors) in zip(cols_bar, metric_specs):
                    if m_col not in df_comp.columns:
                        continue
                    with col_slot:
                        fig_b = go.Figure(
                            go.Bar(
                                x=df_comp["Model"],
                                y=df_comp[m_col],
                                marker=dict(color=colors[: len(df_comp)], cornerradius=8),
                                text=[f"{v:.4f}" for v in df_comp[m_col]],
                                textposition="outside",
                                hovertemplate="<b>%{x}</b><br>" + m_title + ": %{y:.4f}<extra></extra>",
                            )
                        )
                        apply_dark_plotly(fig_b, height=320)
                        fig_b.update_layout(
                            title=dict(text=m_title, font=dict(size=13, color="#FFFFFF")),
                            yaxis=dict(range=[0, float(df_comp[m_col].max()) * 1.24]),
                            xaxis=dict(tickangle=12, tickfont=dict(size=10)),
                        )
                        st.plotly_chart(fig_b, width="stretch", config={"displayModeBar": False})

                st.dataframe(df_comp, width="stretch", hide_index=True)
                render_html(
                    """
                    <div class="mini-card" style="margin-top:10px;">
                        <div class="mini-card-label">Interpretasi Evaluasi Komparatif</div>
                        <div style="font-size:0.83rem;color:#C8C8DC;line-height:1.6;">
                            <b>BERTopic</b> unggul sangat jauh pada kualitas pemisahan klaster (<i>Silhouette Score</i> <b>0,3968</b> vs K-Means 0,0130 & NMF 0,0146)
                            karena menggunakan <i>sentence embedding</i> semantik + UMAP dan memisahkan 24,9% <i>noise</i> ke klaster <code>-1</code>.
                            Selain itu, <i>Topic Diversity</i> BERTopic (<b>0,8917</b>) melampaui K-Means (0,7917) dengan koherensi <code>c_v</code> yang solid (<b>0,7558</b>).
                        </div>
                    </div>
                    """
                )


# ---------------------------------------------------------------------------
# Halaman 4: Media vs Warga, Engagement & Heatmap Waktu
# ---------------------------------------------------------------------------
def page_media_engagement(bundle: DashboardBundle, summary_df: pd.DataFrame) -> None:
    render_html(
        """
        <div class="page-kicker">ANALISIS IMPLIKASI DOMAIN</div>
        <div class="page-title">Gap Agenda Media vs Warga & Engagement</div>
        <div class="page-sub">Membedah perbedaan fokus pemberitaan akun media dengan opini organik warga serta pemicu interaksi tertinggi</div>
        """
    )
    render_html("<div style='height:10px;'></div>")

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        with st.container(border=True):
            render_html(
                '<div class="panel-head"><div class="panel-title">Proporsi Topik: Warga vs Akun Media</div><div class="panel-badge">Normalized per Kelompok</div></div>'
            )
            tab_m = pd.crosstab(bundle.df["topic"], bundle.df["is_media"], normalize="columns")
            tab_m = tab_m.rename(columns={False: "Warga", True: "Media"}).reindex(bundle.reduced_ids).fillna(0)
            y_lbls = [get_topic_info_meta(t, bundle.topic_reps)["short"] for t in bundle.reduced_ids]

            fig_m = go.Figure()
            fig_m.add_trace(
                go.Bar(
                    y=y_lbls,
                    x=tab_m["Warga"] * 100,
                    name="Warga (70,6%)",
                    orientation="h",
                    marker=dict(color="#A78BFA", cornerradius=5),
                    hovertemplate="<b>%{y}</b><br>Warga: %{x:.1f}%<extra></extra>",
                )
            )
            fig_m.add_trace(
                go.Bar(
                    y=y_lbls,
                    x=tab_m["Media"] * 100,
                    name="Akun Media (29,4%)",
                    orientation="h",
                    marker=dict(color="#FB923C", cornerradius=5),
                    hovertemplate="<b>%{y}</b><br>Media: %{x:.1f}%<extra></extra>",
                )
            )
            apply_dark_plotly(fig_m, height=450)
            fig_m.update_layout(
                barmode="group",
                xaxis_title="Proporsi dalam Kelompok (%)",
                yaxis=dict(autorange="reversed", tickfont=dict(size=10.5)),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False})

    with c2:
        with st.container(border=True):
            eh1, eh2 = st.columns([1.4, 1.0], vertical_alignment="center")
            with eh1:
                render_html('<div class="panel-title">Rata-rata Engagement per Topik</div>')
            with eh2:
                eng_choice = st.selectbox(
                    "Metrik",
                    ["Avg Likes (favorite_count)", "Avg Retweet (retweet_count)", "Avg Reply (reply_count)"],
                    label_visibility="collapsed",
                    key="eng_metric_sel",
                )
            col_map = {
                "Avg Likes (favorite_count)": ("avg_likes", "Rata-rata Likes", "#A78BFA"),
                "Avg Retweet (retweet_count)": ("avg_rt", "Rata-rata Retweet", "#34D399"),
                "Avg Reply (reply_count)": ("avg_reply", "Rata-rata Reply", "#FBBF24"),
            }
            eng_col, eng_lbl, eng_color = col_map[eng_choice]
            eng_sorted = summary_df.sort_values(eng_col, ascending=True)

            fig_e = go.Figure(
                go.Bar(
                    y=eng_sorted["short"],
                    x=eng_sorted[eng_col],
                    orientation="h",
                    marker=dict(color=eng_color, cornerradius=6),
                    text=[f"{v:.1f}" for v in eng_sorted[eng_col]],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>" + eng_lbl + ": %{x:.2f}<extra></extra>",
                )
            )
            apply_dark_plotly(fig_e, height=450)
            fig_e.update_layout(
                xaxis_title=eng_lbl,
                xaxis=dict(range=[0, float(eng_sorted[eng_col].max()) * 1.2]),
                yaxis=dict(tickfont=dict(size=10.5)),
            )
            st.plotly_chart(fig_e, width="stretch", config={"displayModeBar": False})

    render_html("<div style='height:8px;'></div>")

    with st.container(border=True):
        render_html(
            '<div class="panel-head"><div class="panel-title">Heatmap Intensitas 12 Topik Melintasi 6 Periode Waktu</div><div class="panel-badge">Topics Over Time</div></div>'
        )
        tot_clean = bundle.df_tot[bundle.df_tot["Topic"] != -1].copy()
        tot_clean["Timestamp_dt"] = pd.to_datetime(tot_clean["Timestamp"])
        piv = (
            tot_clean.pivot_table(index="Topic", columns="Timestamp_dt", values="Frequency", aggfunc="sum")
            .reindex(bundle.reduced_ids)
            .fillna(0)
            .astype(int)
        )
        y_piv = [get_topic_info_meta(int(t), bundle.topic_reps)["short"] for t in piv.index]
        x_piv = [pd.Timestamp(c).strftime("%d %b %Y") for c in piv.columns]

        fig_tot_hm = go.Figure(
            data=go.Heatmap(
                z=piv.values,
                x=x_piv,
                y=y_piv,
                text=piv.values,
                texttemplate="%{text}",
                textfont=dict(size=11),
                colorscale=[[0.0, "#0F0F1C"], [0.35, "#3B2D7A"], [0.7, "#7C5CE6"], [1.0, "#DDD6FE"]],
                hovertemplate="<b>%{y}</b><br>Periode: %{x}<br>Frekuensi: %{z} tweet<extra></extra>",
            )
        )
        apply_dark_plotly(fig_tot_hm, height=460)
        fig_tot_hm.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_tot_hm, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    render_html(CUSTOM_CSS)
    page = render_sidebar()

    try:
        bundle = get_bundle()
    except FileNotFoundError as exc:
        st.error(
            f"Artefak hasil pemodelan belum ditemukan: `{exc}`.\n\n"
            "Jalankan `notebooks/02_bertopic.ipynb` dan `notebooks/03_evaluasi_analisis.ipynb` terlebih dahulu."
        )
        st.stop()

    summary_df = get_summary_df(bundle)

    if page == "Dashboard":
        page_dashboard(bundle, summary_df)
    elif page == "Eksplorasi Topik":
        page_eksplorasi(bundle, summary_df)
    elif page == "Evaluasi & Reduksi":
        page_evaluasi(bundle)
    elif page == "Media & Engagement":
        page_media_engagement(bundle, summary_df)


if __name__ == "__main__":
    main()
