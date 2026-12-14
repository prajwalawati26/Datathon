"""Reusable Streamlit UI components, Motion UI CSS, glassmorphism cards, and gauges."""

from __future__ import annotations

import base64
import html
import os
from typing import List

import plotly.graph_objects as go
import streamlit as st

from src.config import FEATURE_DOMAIN_RULES, FEATURE_LABELS, FEATURE_UNITS, THEME_COLORS
from src.farmer_visuals import get_crop_visual
from src.i18n import format_crop_name, get_feature_label, t
from src.ui_helpers import render_clean_html


DASHBOARD_BG_PATH = os.path.join("assets", "images", "dashboard_bg.jpg")


@st.cache_data(show_spinner=False)
def _load_background_base64(image_path: str) -> str:
    """Read and base64-encode the exact dashboard background image bytes."""
    if not os.path.isfile(image_path):
        return ""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def inject_custom_css() -> None:
    """Inject modern agritech Motion UI CSS, glassmorphism, animations, and responsive theme."""
    bg_b64 = _load_background_base64(DASHBOARD_BG_PATH)
    if bg_b64:
        app_bg_css = (
            f'background-image: linear-gradient(rgba(255, 255, 255, 0.72), rgba(244, 250, 246, 0.78)), url("data:image/jpeg;base64,{bg_b64}"); '
            "background-size: cover; "
            "background-position: center; "
            "background-repeat: no-repeat; "
            "background-attachment: fixed;"
        )
    else:
        app_bg_css = (
            "background: radial-gradient(circle at 12% 8%, rgba(216, 243, 220, 0.42) 0%, rgba(255, 255, 255, 1) 42%), "
            "radial-gradient(circle at 92% 20%, rgba(167, 243, 208, 0.28) 0%, rgba(255, 255, 255, 1) 38%), #FFFFFF;"
        )

    css = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600;700&family=Noto+Sans+Kannada:wght@400;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html {{ scroll-behavior: smooth; }}
html, body, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', 'Noto Sans Kannada', 'Noto Sans Devanagari', 'Segoe UI', system-ui, -apple-system, sans-serif;
}}
[data-testid="stHeader"] {{
    background: transparent !important;
}}
.stApp {{
    {app_bg_css}
    color: #1B2A22;
}}
.block-container {{
    padding-top: 1.2rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
    background: rgba(255, 255, 255, 0.56);
    backdrop-filter: blur(4px);
    -webkit-backdrop-filter: blur(4px);
    border-radius: 18px;
    margin-top: 0.6rem;
    animation: agroFadeSlideUp 0.42s cubic-bezier(0.22, 1, 0.36, 1) both;
}}

/* Motion UI Keyframes */
@keyframes agroFadeSlideUp {{
    from {{ opacity: 0; transform: translateY(14px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes agroRevealPop {{
    from {{ opacity: 0; transform: scale(0.97) translateY(10px); }}
    to {{ opacity: 1; transform: scale(1) translateY(0); }}
}}
@keyframes agroFloatSlow {{
    0%, 100% {{ transform: translateY(0px) rotate(0deg); }}
    50% {{ transform: translateY(-9px) rotate(4deg); }}
}}
@keyframes agroBarGrow {{
    from {{ width: 0%; }}
}}
@keyframes agroPulseDot {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.45); }}
    50% {{ box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }}
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }}
}}

/* Sidebar Glass Styling */
[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, rgba(241, 248, 243, 0.96) 0%, rgba(226, 244, 234, 0.94) 100%);
    border-right: 1px solid #C8E6D3;
}}
[data-testid="stSidebar"] .stRadio > div {{ gap: 0.28rem; }}
[data-testid="stSidebar"] .stRadio label {{
    background-color: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid #D5EBDD;
    border-radius: 11px;
    padding: 0.46rem 0.78rem;
    transition: transform 0.18s ease, background-color 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    font-weight: 600;
    color: #1B4332;
}}
[data-testid="stSidebar"] .stRadio label:hover {{
    background-color: #D8F3DC;
    border-color: #10B981;
    transform: translateX(3px);
    box-shadow: 0 4px 12px rgba(16, 185, 129, 0.12);
}}

/* Smooth Button Hover Polish */
div.stButton > button, div.stDownloadButton > button {{
    border-radius: 11px !important;
    font-weight: 700 !important;
    transition: transform 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease !important;
}}
div.stButton > button:hover, div.stDownloadButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(27, 67, 50, 0.16) !important;
}}

h1, h2, h3 {{ color: #1B4332 !important; font-weight: 800 !important; letter-spacing: -0.015em; }}

/* Glassmorphic Executive Hero Banner */
.agro-hero {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(128deg, #0B251B 0%, #1B4332 42%, #065F46 78%, #10B981 125%);
    color: #FFFFFF;
    padding: 1.85rem 2.2rem;
    border-radius: 20px;
    margin-bottom: 0.95rem;
    box-shadow: 0 16px 38px rgba(11, 37, 27, 0.20);
    border: 1px solid rgba(167, 243, 208, 0.28);
    animation: agroFadeSlideUp 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.agro-hero-float-1 {{
    position: absolute;
    right: 34px;
    top: 20px;
    font-size: 2.3rem;
    opacity: 0.22;
    animation: agroFloatSlow 6s ease-in-out infinite;
    pointer-events: none;
}}
.agro-hero-float-2 {{
    position: absolute;
    right: 115px;
    bottom: 18px;
    font-size: 1.7rem;
    opacity: 0.18;
    animation: agroFloatSlow 7.5s ease-in-out 1.2s infinite;
    pointer-events: none;
}}
.agro-hero-pills {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.65rem; }}
.agro-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(255, 255, 255, 0.13);
    backdrop-filter: blur(8px);
    -webkit-backdrop-filter: blur(8px);
    border: 1px solid rgba(216, 243, 220, 0.35);
    color: #ECFDF5;
    padding: 0.22rem 0.72rem;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}}
.agro-hero h1 {{ color: #FFFFFF !important; margin: 0 0 0.4rem 0; font-size: 2.1rem; line-height: 1.15; }}
.agro-hero p {{ color: #D1FAE5; margin: 0; font-size: 1.03rem; max-width: 820px; line-height: 1.45; }}

/* Pipeline Readiness Stepper */
.agro-stepper {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 0.6rem;
    margin-bottom: 1.15rem;
    animation: agroFadeSlideUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.agro-step {{
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.62rem 0.85rem;
    border-radius: 13px;
    border: 1px solid rgba(167, 243, 208, 0.55);
    background: rgba(255, 255, 255, 0.78);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    font-size: 0.82rem;
    font-weight: 600;
    color: #5C7266;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}}
.agro-step:hover {{ transform: translateY(-2px); }}
.agro-step.done {{ background: rgba(236, 253, 245, 0.92); border-color: #34D399; color: #065F46; }}
.agro-step.active {{
    background: linear-gradient(135deg, #1B4332 0%, #065F46 100%);
    border-color: #1B4332;
    color: #FFFFFF;
    box-shadow: 0 6px 16px rgba(6, 95, 70, 0.22);
}}
.agro-step-num {{
    width: 23px;
    height: 23px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    font-weight: 800;
    flex-shrink: 0;
    background: #E2EFE7;
    color: #2D6A4F;
}}
.agro-step.done .agro-step-num {{ background: #059669; color: #FFFFFF; }}
.agro-step.active .agro-step-num {{
    background: #6EE7B7;
    color: #064E3B;
    animation: agroPulseDot 2.2s infinite;
}}

/* Glass Cards & Feature Grid */
.agro-card {{
    background: rgba(255, 255, 255, 0.86);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(167, 243, 208, 0.65);
    border-left: 5px solid #059669;
    border-radius: 15px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.95rem;
    box-shadow: 0 8px 24px rgba(27, 67, 50, 0.06);
    transition: transform 0.20s ease, box-shadow 0.20s ease;
    animation: agroFadeSlideUp 0.45s ease both;
}}
.agro-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(6, 95, 70, 0.10);
}}

.agro-feature-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.85rem;
    margin: 0.6rem 0 1.25rem 0;
}}
.agro-feature-card {{
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.92) 0%, rgba(236, 253, 245, 0.80) 100%);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid #A7F3D0;
    border-top: 4px solid #059669;
    border-radius: 16px;
    padding: 1.1rem 1.15rem;
    box-shadow: 0 6px 20px rgba(6, 95, 70, 0.07);
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
    animation: agroFadeSlideUp 0.50s ease both;
}}
.agro-feature-card:hover {{
    transform: translateY(-5px);
    box-shadow: 0 14px 30px rgba(6, 95, 70, 0.14);
    border-color: #10B981;
}}
.agro-feature-icon {{
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: linear-gradient(135deg, #D1FAE5 0%, #A7F3D0 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
    margin-bottom: 0.65rem;
}}
.agro-feature-title {{ font-size: 1.0rem; font-weight: 800; color: #064E3B; margin-bottom: 0.3rem; }}
.agro-feature-desc {{ font-size: 0.83rem; color: #3F5A4D; line-height: 1.42; }}

/* KPI Tiles */
.agro-kpi {{
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.94) 0%, rgba(240, 253, 244, 0.90) 100%);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid #BBF7D0;
    border-top: 4px solid #059669;
    border-radius: 15px;
    padding: 0.95rem 1.1rem;
    text-align: left;
    margin-bottom: 0.5rem;
    box-shadow: 0 6px 18px rgba(6, 95, 70, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: agroFadeSlideUp 0.45s ease both;
}}
.agro-kpi:hover {{ transform: translateY(-3px); box-shadow: 0 12px 26px rgba(6, 95, 70, 0.12); }}
.agro-kpi-top {{ display: flex; justify-content: space-between; align-items: center; }}
.agro-kpi-label {{ font-size: 0.74rem; font-weight: 700; color: #4F6358; text-transform: uppercase; letter-spacing: 0.05em; }}
.agro-kpi-icon {{ font-size: 1.15rem; }}
.agro-kpi-value {{ font-size: 1.58rem; font-weight: 800; color: #064E3B; margin-top: 0.25rem; line-height: 1.15; }}
.agro-kpi-sub {{ font-size: 0.80rem; font-weight: 600; color: #059669; margin-top: 0.22rem; }}

/* Spec Grid */
.agro-spec-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 0.75rem; margin: 0.6rem 0 1.2rem 0; }}
.agro-spec-card {{
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid #D1FAE5;
    border-radius: 13px;
    padding: 0.88rem 0.95rem;
    box-shadow: 0 4px 12px rgba(27, 67, 50, 0.04);
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}}
.agro-spec-card:hover {{ transform: translateY(-3px); box-shadow: 0 8px 20px rgba(6, 95, 70, 0.10); }}
.agro-spec-code {{ display: inline-block; background: #D1FAE5; color: #064E3B; font-weight: 800; font-size: 0.74rem; padding: 0.15rem 0.5rem; border-radius: 6px; margin-bottom: 0.35rem; }}
.agro-spec-name {{ font-size: 0.92rem; font-weight: 700; color: #1B4332; }}
.agro-spec-meta {{ font-size: 0.78rem; color: #4F6358; margin-top: 0.2rem; }}

/* Podium Cards for Top-3 Crops */
.agro-podium-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.85rem; margin: 0.75rem 0 1.1rem 0; }}
.agro-podium-card {{
    background: rgba(255, 255, 255, 0.92);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1.5px solid #BBF7D0;
    border-radius: 16px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 6px 18px rgba(27, 67, 50, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    animation: agroRevealPop 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.agro-podium-card:hover {{ transform: translateY(-3px); box-shadow: 0 12px 26px rgba(6, 95, 70, 0.12); }}
.agro-podium-card.rank1 {{
    background: linear-gradient(135deg, #D1FAE5 0%, #ECFDF5 65%, #FFFFFF 100%);
    border: 2px solid #065F46;
}}
.agro-podium-rank {{ font-size: 0.74rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; color: #059669; }}
.agro-podium-crop {{ font-size: 1.35rem; font-weight: 800; color: #064E3B; margin: 0.25rem 0; }}
.agro-bar-track {{ width: 100%; height: 9px; background: #E2EFE7; border-radius: 999px; overflow: hidden; margin: 0.45rem 0 0.25rem 0; }}
.agro-bar-fill {{
    height: 100%;
    background: linear-gradient(90deg, #10B981, #065F46);
    border-radius: 999px;
    animation: agroBarGrow 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
}}

/* Warning & Prediction Banners */
.agro-warning-box {{
    background-color: #FFFBEB;
    border: 1px solid #F59E0B;
    border-left: 5px solid #B45309;
    border-radius: 13px;
    padding: 0.95rem 1.15rem;
    color: #78350F;
    margin: 0.85rem 0;
    font-size: 0.92rem;
    box-shadow: 0 4px 12px rgba(180, 83, 9, 0.06);
}}
.agro-prediction-banner {{
    background: linear-gradient(135deg, #D1FAE5 0%, #ECFDF5 60%, #FFFFFF 100%);
    border: 2px solid #065F46;
    border-radius: 18px;
    padding: 1.5rem 1.75rem;
    margin: 0.75rem 0 1.1rem 0;
    box-shadow: 0 12px 30px rgba(6, 95, 70, 0.14);
    animation: agroRevealPop 0.48s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.agro-prediction-crop {{ font-size: 2.2rem; font-weight: 800; color: #064E3B; margin: 0.25rem 0; }}
.agro-badge {{
    display: inline-block;
    background-color: #065F46;
    color: #FFFFFF;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}}
.agro-badge-ok {{
    display: inline-block;
    background-color: #059669;
    color: #FFFFFF;
    padding: 0.26rem 0.78rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}}
.agro-section-head {{
    border-bottom: 2px solid #D1FAE5;
    padding-bottom: 0.45rem;
    margin-bottom: 0.9rem;
    animation: agroFadeSlideUp 0.35s ease both;
}}

@media (max-width: 1024px) {{
    .agro-feature-grid {{ grid-template-columns: repeat(2, 1fr); }}
}}
@media (max-width: 900px) {{
    .agro-stepper {{ grid-template-columns: 1fr 1fr; }}
    .agro-podium-grid {{ grid-template-columns: 1fr; }}
}}
@media (max-width: 768px) {{
    .stApp {{ background-attachment: scroll; }}
}}
@media (max-width: 600px) {{
    .agro-feature-grid {{ grid-template-columns: 1fr; }}
    .agro-hero {{ padding: 1.35rem 1.25rem; }}
    .agro-hero h1 {{ font-size: 1.55rem; }}
}}
</style>
"""
    render_clean_html(css)


def render_hero_banner(
    title: str = "Smart Crop Recommendation System",
    subtitle: str = "Make smarter farming decisions using soil nutrients and environmental data.",
    status_pill: str = "AGROGUIDE • SMART AGRICULTURE AI",
    lang: str = "en",
) -> None:
    """Render the glassmorphic Motion UI hero banner with ambient floating accents."""
    render_clean_html(
        f"""
        <div class="agro-hero">
            <div class="agro-hero-float-1">🌿</div>
            <div class="agro-hero-float-2">🌾</div>
            <div class="agro-hero-pills">
                <span class="agro-pill">🌱 {html.escape(status_pill)}</span>
                <span class="agro-pill">🛡️ {html.escape(t("hero_pill_2", lang))}</span>
                <span class="agro-pill">⚡ {html.escape(t("hero_pill_3", lang))}</span>
            </div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """
    )


def render_core_feature_cards(lang: str = "en") -> None:
    """Render the 4 required SaaS feature highlight cards on the landing dashboard."""
    features = [
        ("🧪", t("feat_1_title", lang), t("feat_1_desc", lang)),
        ("🌦️", t("feat_2_title", lang), t("feat_2_desc", lang)),
        ("🤖", t("feat_3_title", lang), t("feat_3_desc", lang)),
        ("📊", t("feat_4_title", lang), t("feat_4_desc", lang)),
    ]
    cards = []
    for icon, title, desc in features:
        cards.append(
            f'<div class="agro-feature-card">'
            f'<div class="agro-feature-icon">{icon}</div>'
            f'<div class="agro-feature-title">{html.escape(title)}</div>'
            f'<div class="agro-feature-desc">{html.escape(desc)}</div>'
            f'</div>'
        )
    render_clean_html(f'<div class="agro-feature-grid">{"".join(cards)}</div>')


def render_pipeline_stepper(
    has_dataset: bool,
    has_clean: bool,
    has_models: bool,
    has_recommendation: bool,
    current_section: str,
    lang: str = "en",
) -> None:
    """Render a live 5-stage pipeline readiness progress bar across the top of the app."""
    steps = [
        ("1", t("step_1", lang), has_dataset, current_section.startswith("2.")),
        ("2", t("step_2", lang), has_clean, current_section.startswith("3.")),
        ("3", t("step_3", lang), has_clean, current_section.startswith("4.")),
        ("4", t("step_4", lang), has_models, current_section.startswith(("5.", "6.", "8."))),
        ("5", t("step_5", lang), has_recommendation, current_section.startswith(("7.", "⚡"))),
    ]
    items_html = []
    for num, label, is_done, is_active in steps:
        cls = "agro-step"
        if is_active:
            cls += " active"
        elif is_done:
            cls += " done"
        mark = "✓" if (is_done and not is_active) else num
        items_html.append(
            f'<div class="{cls}"><span class="agro-step-num">{mark}</span><span>{html.escape(label)}</span></div>'
        )
    render_clean_html(f'<div class="agro-stepper">{"".join(items_html)}</div>')


def render_kpi_card(label: str, value: str, subtitle: str = "", icon: str = "🌿") -> None:
    """Render a styled glassmorphic KPI metric card."""
    sub_html = f'<div class="agro-kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    render_clean_html(
        f"""
        <div class="agro-kpi">
            <div class="agro-kpi-top">
                <div class="agro-kpi-label">{html.escape(label)}</div>
                <div class="agro-kpi-icon">{html.escape(icon)}</div>
            </div>
            <div class="agro-kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """
    )


def render_section_header(title: str, description: str = "") -> None:
    """Render a structured section header with subtle bottom rule."""
    render_clean_html(f'<div class="agro-section-head"><h2 style="margin:0;">{html.escape(title)}</h2></div>')
    if description:
        st.caption(description)


def render_feature_spec_grid(lang: str = "en") -> None:
    """Render a crisp 7-card specification grid for all soil and climate input measurements."""
    roles = {
        "N": "Vegetative leaf & stem growth",
        "P": "Root development & flowering",
        "K": "Water regulation & disease resilience",
        "temperature": "Thermal germination & growth window",
        "humidity": "Transpiration & moisture stress",
        "ph": "Nutrient availability & soil acidity",
        "rainfall": "Seasonal water supply index",
    }
    cards = []
    for col in FEATURE_LABELS:
        label = get_feature_label(col, lang)
        rule = FEATURE_DOMAIN_RULES[col]
        unit = FEATURE_UNITS[col]
        cards.append(
            f'<div class="agro-spec-card">'
            f'<span class="agro-spec-code">{html.escape(col)}</span>'
            f'<div class="agro-spec-name">{html.escape(label)}</div>'
            f'<div class="agro-spec-meta">Unit: <strong>{html.escape(unit)}</strong></div>'
            f'<div class="agro-spec-meta">Valid Bounds: {rule.hard_min:g} to {rule.hard_max:g}</div>'
            f'<div class="agro-spec-meta">{html.escape(roles[col])}</div>'
            f'</div>'
        )
    render_clean_html(f'<div class="agro-spec-grid">{"".join(cards)}</div>')


def plot_quality_gauge(score: float, grade: str) -> go.Figure:
    """Render an executive radial gauge chart for the 0-100 Dataset Quality Score."""
    bar_color = "#1B4332" if score >= 85 else ("#059669" if score >= 70 else ("#D97706" if score >= 55 else "#B91C1C"))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 30, "color": THEME_COLORS["dark_green"]}},
            title={"text": f"Dataset Quality Score<br><span style='font-size:0.85em;color:#059669'>{grade}</span>", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#4F6358"},
                "bar": {"color": bar_color},
                "bgcolor": "#F4F9F6",
                "borderwidth": 1,
                "bordercolor": "#A7F3D0",
                "steps": [
                    {"range": [0, 55], "color": "#FEE2E2"},
                    {"range": [55, 75], "color": "#FEF3C7"},
                    {"range": [75, 90], "color": "#D1FAE5"},
                    {"range": [90, 100], "color": "#A7F3D0"},
                ],
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=25, r=25, t=55, b=15), paper_bgcolor="white")
    return fig


def plot_quality_breakdown_bars(breakdown: List) -> go.Figure:
    """Horizontal bar chart of the 5 transparent dataset quality sub-scores."""
    criteria = [b.criterion for b in breakdown][::-1]
    scores = [b.score for b in breakdown][::-1]
    weights = [f"{b.weight:.0%} wt" for b in breakdown][::-1]
    colors = ["#1B4332" if s >= 90 else ("#059669" if s >= 75 else "#D97706") for s in scores]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=criteria,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f}/100 ({w})" for s, w in zip(scores, weights)],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(text="Quality Audit Sub-Scores by Criterion", font=dict(size=15, color=THEME_COLORS["dark_green"])),
        xaxis=dict(range=[0, 122], title="Criterion Score (/100)"),
        yaxis=dict(title=""),
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        height=270,
        margin=dict(l=20, r=30, t=45, b=35),
    )
    return fig


def render_top3_podium(top_suggestions: List, supports_scores: bool, lang: str = "en") -> None:
    """Render ranked top-3 crop suggestion cards with crop icons, localized names, category labels, and animated score bars."""
    cards_html = []
    for sug in top_suggestions:
        rank_label = (
            t("rank_1", lang)
            if sug.rank == 1
            else (f"🥈 #{sug.rank} {t('rank_alt', lang)}" if sug.rank == 2 else f"🥉 #{sug.rank} {t('rank_alt', lang)}")
        )
        cls = "agro-podium-card rank1" if sug.rank == 1 else "agro-podium-card"
        pct = max(0.0, min(100.0, sug.model_score * 100.0))
        score_text = f"{html.escape(t('rel_score', lang))}: <strong>{pct:.1f}%</strong>" if supports_scores else "Score N/A"
        icon, category = get_crop_visual(sug.crop)
        display_crop = format_crop_name(sug.crop, lang)
        cards_html.append(
            f'<div class="{cls}">'
            f'<div class="agro-podium-rank">{rank_label}</div>'
            f'<div style="display:flex; align-items:center; gap:0.55rem; margin:0.3rem 0 0.15rem 0;">'
            f'<span style="font-size:1.7rem; line-height:1;">{icon}</span>'
            f'<div>'
            f'<div class="agro-podium-crop" style="margin:0;">{html.escape(display_crop)}</div>'
            f'<div style="font-size:0.75rem; font-weight:600; color:#059669;">{html.escape(category)}</div>'
            f'</div>'
            f'</div>'
            f'<div class="agro-bar-track"><div class="agro-bar-fill" style="width:{pct:.1f}%;"></div></div>'
            f'<div style="font-size:0.82rem; color:#4F6358;">{score_text}</div>'
            f'</div>'
        )
    render_clean_html(f'<div class="agro-podium-grid">{"".join(cards_html)}</div>')


def render_auto_rank_cards(top_suggestions: List, supports_scores: bool, lang: str = "en") -> None:
    """Render Rank 1, Rank 2, Rank 3 cards for Automatic Crop Recommendation with clear model-score labels."""
    rank_titles = {
        1: "🥇 Rank 1: Top Recommended Crop",
        2: "🥈 Rank 2: Second Recommended Crop",
        3: "🥉 Rank 3: Third Recommended Crop",
    }
    cards_html = []
    for sug in top_suggestions[:3]:
        cls = "agro-podium-card rank1" if sug.rank == 1 else "agro-podium-card"
        icon, category = get_crop_visual(sug.crop)
        display_crop = format_crop_name(sug.crop, lang)
        rank_title = rank_titles.get(sug.rank, f"Rank {sug.rank}")
        if supports_scores:
            pct = max(0.0, min(100.0, sug.model_score * 100.0))
            score_block = (
                f'<div class="agro-bar-track"><div class="agro-bar-fill" style="width:{pct:.1f}%;"></div></div>'
                f'<div style="font-size:0.80rem; color:#4F6358;">'
                f'Model Score: <strong>{pct:.1f}%</strong> '
                f'<span style="font-size:0.74rem; color:#6B7280;">(not a guaranteed success probability)</span>'
                f'</div>'
            )
        else:
            score_block = (
                '<div style="font-size:0.80rem; color:#4F6358; margin-top:0.35rem;">'
                'Model prediction score not exposed by estimator'
                '</div>'
            )
        cards_html.append(
            f'<div class="{cls}">'
            f'<div class="agro-podium-rank">{html.escape(rank_title)}</div>'
            f'<div style="display:flex; align-items:center; gap:0.55rem; margin:0.35rem 0 0.2rem 0;">'
            f'<span style="font-size:1.85rem; line-height:1;">{icon}</span>'
            f'<div>'
            f'<div class="agro-podium-crop" style="margin:0;">{html.escape(display_crop)}</div>'
            f'<div style="font-size:0.76rem; font-weight:600; color:#059669;">{html.escape(category)}</div>'
            f'</div>'
            f'</div>'
            f'{score_block}'
            f'</div>'
        )
    render_clean_html(f'<div class="agro-podium-grid">{"".join(cards_html)}</div>')


def render_agronomic_disclaimer(lang: str = "en") -> None:
    """Render the mandatory responsible-use and local validation notice."""
    render_clean_html(
        f"""
        <div class="agro-warning-box">
            <strong>{html.escape(t("disclaimer_title", lang))}</strong> {html.escape(t("disclaimer_body", lang))}
        </div>
        """
    )
