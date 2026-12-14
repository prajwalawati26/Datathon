"""Project-level architecture, ML workflow, and data-flow graphs (Interactive SVG, Plotly, & High-DPI PNG)."""

from __future__ import annotations

import os
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from src.config import GRAPHS_DIR, THEME_COLORS
from src.data_cleaning import CleaningReport


def build_architecture_html_svg() -> str:
    """
    Build a high-resolution, interactive HTML5 + SVG 5-layer system architecture diagram
    for AgroGuide, featuring swimlane tiers, parallel ML pipelines, and a Zero-Leakage Boundary.
    """
    return """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }
  body { margin: 0; padding: 6px; background: #FFFFFF; color: #1B2A22; }
  .arch-wrap {
    border: 1.5px solid #CBE7D4;
    border-radius: 16px;
    background: linear-gradient(180deg, #FFFFFF 0%, #F7FBF8 100%);
    padding: 14px;
    box-shadow: 0 8px 26px rgba(27, 67, 50, 0.08);
  }
  .arch-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #D8F3DC;
  }
  .arch-title { font-size: 16px; font-weight: 800; color: #1B4332; letter-spacing: -0.01em; }
  .arch-sub { font-size: 11.5px; color: #4F6358; margin-top: 2px; }
  .legend { display: flex; gap: 12px; font-size: 11px; color: #2D6A4F; font-weight: 600; flex-wrap: wrap; }
  .legend span { display: inline-flex; align-items: center; gap: 5px; }
  .dot { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
  svg { width: 100%; height: auto; display: block; }
  .node-card { transition: transform 0.18s ease, filter 0.18s ease; cursor: default; }
  .node-card:hover { filter: drop-shadow(0 6px 12px rgba(27, 67, 50, 0.22)); }
</style>
</head>
<body>
<div class="arch-wrap">
  <div class="arch-header">
    <div>
      <div class="arch-title">AgroGuide – 5-Tier Smart Crop Recommendation System Architecture</div>
      <div class="arch-sub">End-to-End Leak-Free ML Pipeline &bull; Stratified Cross-Validation &bull; Macro-F1 Model Governance &bull; Explainable Decision Support</div>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#1B4332;"></i> Core Engine</span>
      <span><i class="dot" style="background:#2D6A4F;"></i> Preprocessing / EDA</span>
      <span><i class="dot" style="background:#0F766E;"></i> Evaluation / XAI</span>
      <span><i class="dot" style="background:#D97706;"></i> Leakage Guard / Advisory</span>
    </div>
  </div>

  <svg viewBox="0 0 1160 645" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="gDark" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#1B4332"/><stop offset="100%" stop-color="#2D6A4F"/>
      </linearGradient>
      <linearGradient id="gMed" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#2D6A4F"/><stop offset="100%" stop-color="#40916C"/>
      </linearGradient>
      <linearGradient id="gTeal" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#0F766E"/><stop offset="100%" stop-color="#14B8A6"/>
      </linearGradient>
      <linearGradient id="gGold" x1="0%" y1="0%" x2="100%" y2="100%">
        <stop offset="0%" stop-color="#B45309"/><stop offset="100%" stop-color="#D97706"/>
      </linearGradient>
      <marker id="arrowGreen" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto">
        <path d="M0,0 L8,3.5 L0,7 Z" fill="#2D6A4F"/>
      </marker>
      <marker id="arrowTeal" markerWidth="9" markerHeight="9" refX="7" refY="3.5" orient="auto">
        <path d="M0,0 L8,3.5 L0,7 Z" fill="#0F766E"/>
      </marker>
    </defs>

    <!-- TIER 1: DATA INGESTION & QUALITY GOVERNANCE -->
    <rect x="14" y="10" width="1132" height="106" rx="12" fill="#F2F9F4" stroke="#B7E4C7" stroke-width="1.5"/>
    <text x="28" y="30" font-size="11" font-weight="800" fill="#1B4332" letter-spacing="0.8">TIER 1 &bull; DATA INGESTION, SCHEMA VALIDATION &amp; QUALITY GOVERNANCE</text>

    <g class="node-card">
      <rect x="30" y="40" width="240" height="64" rx="10" fill="url(#gDark)"/>
      <text x="150" y="63" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">CSV Upload / Local Data</text>
      <text x="150" y="81" text-anchor="middle" font-size="10.5" fill="#D8F3DC">UTF-8/Latin-1 Safe Parser &bull; Header Template</text>
      <text x="150" y="95" text-anchor="middle" font-size="9.5" fill="#B7E4C7">7 Features + 1 Crop Target (label)</text>
    </g>

    <g class="node-card">
      <rect x="325" y="40" width="250" height="64" rx="10" fill="url(#gMed)"/>
      <text x="450" y="63" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">Column Alias &amp; Type Auditor</text>
      <text x="450" y="81" text-anchor="middle" font-size="10.5" fill="#E8F5EE">Maps Nitrogen/temp_c/soil_ph/crop</text>
      <text x="450" y="95" text-anchor="middle" font-size="9.5" fill="#D8F3DC">Detects Missing, Non-Numeric &amp; Dupes</text>
    </g>

    <g class="node-card">
      <rect x="630" y="40" width="245" height="64" rx="10" fill="url(#gMed)"/>
      <text x="752" y="63" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">Transparent Quality Scorer</text>
      <text x="752" y="81" text-anchor="middle" font-size="10.5" fill="#E8F5EE">0–100 Weighted Score (5 Checks)</text>
      <text x="752" y="95" text-anchor="middle" font-size="9.5" fill="#D8F3DC">Schema, Completeness, Uniqueness, Validity</text>
    </g>

    <g class="node-card">
      <rect x="925" y="40" width="205" height="64" rx="10" fill="#FFFFFF" stroke="#2D6A4F" stroke-width="1.8"/>
      <text x="1027" y="62" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1B4332">Provenance Metadata</text>
      <text x="1027" y="79" text-anchor="middle" font-size="10" fill="#4F6358">Source, Uploader, Version,</text>
      <text x="1027" y="93" text-anchor="middle" font-size="10" fill="#4F6358">Licence &amp; Scope Limits</text>
    </g>

    <line x1="270" y1="72" x2="319" y2="72" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <line x1="575" y1="72" x2="624" y2="72" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <line x1="875" y1="72" x2="919" y2="72" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>

    <!-- TIER 2: DATA CLEANING & EXPLORATORY ANALYTICS -->
    <rect x="14" y="130" width="1132" height="112" rx="12" fill="#F2F9F4" stroke="#B7E4C7" stroke-width="1.5"/>
    <text x="28" y="150" font-size="11" font-weight="800" fill="#1B4332" letter-spacing="0.8">TIER 2 &bull; CLEANING PIPELINE &amp; EXPLORATORY DATA ANALYSIS (EDA)</text>

    <g class="node-card">
      <rect x="30" y="160" width="330" height="70" rx="10" fill="url(#gDark)"/>
      <text x="195" y="182" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">Conservative Cleaning Pipeline</text>
      <text x="195" y="199" text-anchor="middle" font-size="10.2" fill="#D8F3DC">&bull; Exclude missing labels (never invent)</text>
      <text x="195" y="213" text-anchor="middle" font-size="10.2" fill="#D8F3DC">&bull; Remove exact dupes &bull; Flag impossible values</text>
      <text x="195" y="226" text-anchor="middle" font-size="9.5" fill="#95D5B2">Preserves valid crop-specific IQR outliers</text>
    </g>

    <g class="node-card">
      <rect x="415" y="160" width="230" height="70" rx="10" fill="#FFFFFF" stroke="#40916C" stroke-width="1.8"/>
      <text x="530" y="183" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1B4332">Sankey &amp; Outlier Audit</text>
      <text x="530" y="200" text-anchor="middle" font-size="10" fill="#4F6358">Row retention flow, IQR fences,</text>
      <text x="530" y="214" text-anchor="middle" font-size="10" fill="#4F6358">Clean CSV export &amp; logs</text>
    </g>

    <g class="node-card">
      <rect x="700" y="160" width="430" height="70" rx="10" fill="url(#gMed)"/>
      <text x="915" y="182" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">8+ Interactive EDA Visualizations (Plotly + Seaborn)</text>
      <text x="915" y="199" text-anchor="middle" font-size="10.2" fill="#E8F5EE">1. Crop Balance  2. N-P-K  3. Temp &amp; Humidity  4. Soil pH</text>
      <text x="915" y="214" text-anchor="middle" font-size="10.2" fill="#E8F5EE">5. Rainfall  6. Correlation Matrix  7. Crop Boxplots  8. Z-Score Outliers</text>
    </g>

    <!-- Connector Tier 1 -> Tier 2 -->
    <path d="M 450 104 L 450 122 L 195 122 L 195 154" fill="none" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <line x1="360" y1="195" x2="409" y2="195" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <line x1="645" y1="195" x2="694" y2="195" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>

    <!-- ZERO LEAKAGE FIREWALL DIVIDER -->
    <line x1="14" y1="256" x2="1146" y2="256" stroke="#D97706" stroke-width="2.2" stroke-dasharray="8,6"/>
    <rect x="355" y="244" width="450" height="22" rx="11" fill="#FEF3C7" stroke="#D97706" stroke-width="1.4"/>
    <text x="580" y="259" text-anchor="middle" font-size="10.5" font-weight="800" fill="#92400E">ANTI-DATA-LEAKAGE BOUNDARY &bull; STRATIFIED SPLIT BEFORE PREPROCESSING FIT</text>

    <!-- TIER 3: ML TRAINING PIPELINES -->
    <rect x="14" y="274" width="1132" height="122" rx="12" fill="#EEF7F1" stroke="#95D5B2" stroke-width="1.5"/>
    <text x="28" y="294" font-size="11" font-weight="800" fill="#1B4332" letter-spacing="0.8">TIER 3 &bull; LEAK-FREE SCIKIT-LEARN TRAINING &amp; STRATIFIED CROSS-VALIDATION</text>

    <g class="node-card">
      <rect x="30" y="304" width="235" height="78" rx="10" fill="url(#gGold)"/>
      <text x="147" y="328" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">Stratified Train / Test Split</text>
      <text x="147" y="346" text-anchor="middle" font-size="10.2" fill="#FEF3C7">80% Train / 20% Held-Out Test</text>
      <text x="147" y="361" text-anchor="middle" font-size="10" fill="#FEF3C7">LabelEncoder fit ONLY on y_train</text>
      <text x="147" y="374" text-anchor="middle" font-size="9.5" fill="#FDE68A">5-Fold Stratified CV on Train</text>
    </g>

    <g class="node-card">
      <rect x="315" y="304" width="245" height="78" rx="10" fill="url(#gMed)"/>
      <text x="437" y="328" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">Sklearn Feature Transformer</text>
      <text x="437" y="346" text-anchor="middle" font-size="10.2" fill="#E8F5EE">1. SimpleImputer(strategy="median")</text>
      <text x="437" y="361" text-anchor="middle" font-size="10.2" fill="#E8F5EE">2. StandardScaler()</text>
      <text x="437" y="375" text-anchor="middle" font-size="9.5" fill="#D8F3DC">Fitted strictly on X_train inside Pipeline</text>
    </g>

    <!-- Parallel 3 Classifiers -->
    <g class="node-card">
      <rect x="615" y="300" width="160" height="82" rx="9" fill="#FFFFFF" stroke="#6B7280" stroke-width="1.6"/>
      <text x="695" y="324" text-anchor="middle" font-size="12" font-weight="700" fill="#374151">Dummy Classifier</text>
      <text x="695" y="341" text-anchor="middle" font-size="10" fill="#6B7280">Baseline Reference</text>
      <text x="695" y="357" text-anchor="middle" font-size="9.5" fill="#6B7280">strategy="most_frequent"</text>
      <text x="695" y="372" text-anchor="middle" font-size="9.5" fill="#B45309">Sanity Check Floor</text>
    </g>

    <g class="node-card">
      <rect x="795" y="300" width="165" height="82" rx="9" fill="url(#gMed)"/>
      <text x="877" y="324" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">Decision Tree</text>
      <text x="877" y="341" text-anchor="middle" font-size="10" fill="#E8F5EE">Interpretable Splits</text>
      <text x="877" y="357" text-anchor="middle" font-size="9.5" fill="#D8F3DC">Configurable max_depth</text>
      <text x="877" y="372" text-anchor="middle" font-size="9.5" fill="#D8F3DC">min_samples_leaf=2</text>
    </g>

    <g class="node-card">
      <rect x="980" y="300" width="150" height="82" rx="9" fill="url(#gDark)"/>
      <text x="1055" y="324" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">Random Forest</text>
      <text x="1055" y="341" text-anchor="middle" font-size="10" fill="#D8F3DC">Bagged Ensemble</text>
      <text x="1055" y="357" text-anchor="middle" font-size="9.5" fill="#B7E4C7">50–400 Trees</text>
      <text x="1055" y="372" text-anchor="middle" font-size="9.5" fill="#B7E4C7">Variance Reduction</text>
    </g>

    <path d="M 195 230 L 195 244" fill="none" stroke="#2D6A4F" stroke-width="2.2"/>
    <path d="M 195 266 L 195 288 L 147 288 L 147 298" fill="none" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <line x1="265" y1="343" x2="309" y2="343" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <!-- Fan-out to 3 classifiers -->
    <path d="M 560 343 L 609 343" fill="none" stroke="#2D6A4F" stroke-width="2" marker-end="url(#arrowGreen)"/>
    <path d="M 560 343 C 585 343, 585 286, 877 286 L 877 294" fill="none" stroke="#2D6A4F" stroke-width="1.8" marker-end="url(#arrowGreen)"/>
    <path d="M 560 343 C 590 343, 590 279, 1055 279 L 1055 294" fill="none" stroke="#2D6A4F" stroke-width="1.8" marker-end="url(#arrowGreen)"/>

    <!-- TIER 4: EVALUATION, EXPLAINABILITY & PERSISTENCE -->
    <rect x="14" y="408" width="1132" height="104" rx="12" fill="#F0FDFA" stroke="#99F6E4" stroke-width="1.5"/>
    <text x="28" y="428" font-size="11" font-weight="800" fill="#0F766E" letter-spacing="0.8">TIER 4 &bull; MODEL EVALUATION, EXPLAINABILITY &amp; JOBLIB PERSISTENCE</text>

    <g class="node-card">
      <rect x="30" y="438" width="350" height="62" rx="10" fill="url(#gTeal)"/>
      <text x="205" y="460" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">Held-Out Test Evaluation &amp; Macro-F1 Gate</text>
      <text x="205" y="477" text-anchor="middle" font-size="10.2" fill="#CCFBF1">Accuracy, Precision, Recall, Macro F1, Overfit Gap</text>
      <text x="205" y="491" text-anchor="middle" font-size="9.5" fill="#99F6E4">Confusion Matrix &amp; Per-Crop Classification Report</text>
    </g>

    <g class="node-card">
      <rect x="430" y="438" width="350" height="62" rx="10" fill="url(#gMed)"/>
      <text x="605" y="460" text-anchor="middle" font-size="13" font-weight="700" fill="#FFFFFF">Dual Explainability Engine (Non-Causal)</text>
      <text x="605" y="477" text-anchor="middle" font-size="10.2" fill="#E8F5EE">Tree Impurity Importance + Permutation Macro-F1 Drop</text>
      <text x="605" y="491" text-anchor="middle" font-size="9.5" fill="#D8F3DC">Feature Ranking &amp; Predictive vs. Causal Warning</text>
    </g>

    <g class="node-card">
      <rect x="830" y="438" width="300" height="62" rx="10" fill="#FFFFFF" stroke="#0F766E" stroke-width="1.8"/>
      <text x="980" y="460" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0F766E">Joblib Artifact Bundle</text>
      <text x="980" y="477" text-anchor="middle" font-size="10" fill="#4F6358">Persists 3 Pipelines + LabelEncoder</text>
      <text x="980" y="491" text-anchor="middle" font-size="9.5" fill="#4F6358">models/agroguide_model_bundle.joblib</text>
    </g>

    <!-- Fan-in from 3 classifiers to Evaluation -->
    <path d="M 695 382 L 695 398 L 205 398 L 205 432" fill="none" stroke="#0F766E" stroke-width="2" marker-end="url(#arrowTeal)"/>
    <path d="M 877 382 L 877 398 L 205 398" fill="none" stroke="#0F766E" stroke-width="1.8"/>
    <path d="M 1055 382 L 1055 398 L 205 398" fill="none" stroke="#0F766E" stroke-width="1.8"/>
    <line x1="380" y1="469" x2="424" y2="469" stroke="#0F766E" stroke-width="2.2" marker-end="url(#arrowTeal)"/>
    <line x1="780" y1="469" x2="824" y2="469" stroke="#0F766E" stroke-width="2.2" marker-end="url(#arrowTeal)"/>

    <!-- TIER 5: DECISION SUPPORT, VALIDATION & REPORTING -->
    <rect x="14" y="524" width="1132" height="108" rx="12" fill="#F2F9F4" stroke="#B7E4C7" stroke-width="1.5"/>
    <text x="28" y="544" font-size="11" font-weight="800" fill="#1B4332" letter-spacing="0.8">TIER 5 &bull; CROP RECOMMENDATION, EMPIRICAL PROFILE CHECK &amp; RESPONSIBLE ADVISORY</text>

    <g class="node-card">
      <rect x="30" y="554" width="250" height="64" rx="10" fill="url(#gDark)"/>
      <text x="155" y="576" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">User Input Validator</text>
      <text x="155" y="593" text-anchor="middle" font-size="10" fill="#D8F3DC">Physical Bounds &amp; Extrapolation</text>
      <text x="155" y="607" text-anchor="middle" font-size="9.5" fill="#B7E4C7">7 Soil/Climate Inputs Checked</text>
    </g>

    <g class="node-card">
      <rect x="330" y="554" width="280" height="64" rx="10" fill="url(#gMed)"/>
      <text x="470" y="576" text-anchor="middle" font-size="12.5" font-weight="700" fill="#FFFFFF">Top-3 Scored Crops + IQR Profile</text>
      <text x="470" y="593" text-anchor="middle" font-size="10" fill="#E8F5EE">Empirical Comparison vs. Training Q1–Q3</text>
      <text x="470" y="607" text-anchor="middle" font-size="9.5" fill="#D8F3DC">Scores &ne; Guaranteed Yield Probabilities</text>
    </g>

    <g class="node-card">
      <rect x="660" y="554" width="225" height="64" rx="10" fill="#FFFFFF" stroke="#2D6A4F" stroke-width="1.8"/>
      <text x="772" y="576" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1B4332">Report &amp; Result Exports</text>
      <text x="772" y="593" text-anchor="middle" font-size="10" fill="#4F6358">Downloadable Analysis (.md)</text>
      <text x="772" y="607" text-anchor="middle" font-size="10" fill="#4F6358">&amp; Prediction CSV / Summary</text>
    </g>

    <g class="node-card">
      <rect x="920" y="554" width="210" height="64" rx="10" fill="#FEF3C7" stroke="#D97706" stroke-width="1.8"/>
      <text x="1025" y="575" text-anchor="middle" font-size="12" font-weight="800" fill="#92400E">Agronomic Gate</text>
      <text x="1025" y="592" text-anchor="middle" font-size="9.8" fill="#78350F">Local Soil Lab Testing &amp;</text>
      <text x="1025" y="606" text-anchor="middle" font-size="9.8" fill="#78350F">Expert Validation Required</text>
    </g>

    <path d="M 980 500 L 980 516 L 155 516 L 155 548" fill="none" stroke="#2D6A4F" stroke-width="2" marker-end="url(#arrowGreen)"/>
    <line x1="280" y1="586" x2="324" y2="586" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <line x1="610" y1="586" x2="654" y2="586" stroke="#2D6A4F" stroke-width="2.2" marker-end="url(#arrowGreen)"/>
    <line x1="885" y1="586" x2="914" y2="586" stroke="#D97706" stroke-width="2.2"/>
  </svg>
</div>
</body>
</html>
"""


def build_architecture_plotly_graph() -> go.Figure:
    """
    Create an interactive multi-tier Plotly architecture graph (complementing the HTML/SVG blueprint).
    """
    nodes = [
        (0.12, 0.80, "1. CSV Ingestion &<br>Schema Mapper", "N,P,K,Temp,Hum,pH,Rain,Label<br>Quality Score (0-100)", "#1B4332"),
        (0.37, 0.80, "2. Conservative<br>Cleaning Engine", "Exclude Missing Labels<br>Dedup & Bounds Check", "#2D6A4F"),
        (0.63, 0.80, "3. Exploratory<br>Data Analysis", "8+ Interactive Charts<br>Correlation & Outliers", "#40916C"),
        (0.88, 0.80, "4. Stratified Split<br>(Zero Leakage)", "80/20 Train-Test Split<br>Train-Only LabelEncoder", "#B45309"),
        (0.88, 0.28, "5. Sklearn Pipelines<br>(3 Classifiers)", "Median Impute + Scale<br>Dummy | DT | RF + CV", "#1B4332"),
        (0.63, 0.28, "6. Macro-F1<br>Model Selection", "Accuracy, Prec, Recall,<br>F1 & Confusion Matrix", "#0F766E"),
        (0.37, 0.28, "7. Explainability<br>& Joblib Bundle", "Impurity + Permutation<br>Non-Causation Notice", "#2D6A4F"),
        (0.12, 0.28, "8. Crop Recommender<br>& Validation", "Top-3 Crops, IQR Check<br>& Report Downloads", "#1B4332"),
    ]
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]

    fig = go.Figure()
    # Tier backgrounds
    fig.add_shape(type="rect", x0=0.01, y0=0.58, x1=0.99, y1=0.98, fillcolor="#F2F9F4", line=dict(color="#B7E4C7", width=1.5), layer="below")
    fig.add_shape(type="rect", x0=0.01, y0=0.06, x1=0.99, y1=0.48, fillcolor="#EEF7F1", line=dict(color="#95D5B2", width=1.5), layer="below")
    fig.add_shape(type="line", x0=0.01, y0=0.53, x1=0.99, y1=0.53, line=dict(color="#D97706", width=2, dash="dash"))

    for src_idx, dst_idx in edges:
        x0, y0 = nodes[src_idx][0], nodes[src_idx][1]
        x1, y1 = nodes[dst_idx][0], nodes[dst_idx][1]
        fig.add_annotation(
            x=x1, y=y1, ax=x0, ay=y0,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.3, arrowwidth=2.3, arrowcolor="#2D6A4F",
            standoff=42, startstandoff=42,
        )

    for x, y, title, subtitle, color in nodes:
        fig.add_shape(
            type="rect",
            x0=x - 0.10, y0=y - 0.13, x1=x + 0.10, y1=y + 0.13,
            fillcolor=color, line=dict(color="#D8F3DC", width=2), layer="below",
        )
        fig.add_annotation(x=x, y=y + 0.045, text=f"<b>{title}</b>", showarrow=False, font=dict(color="white", size=11.5), align="center")
        fig.add_annotation(x=x, y=y - 0.06, text=subtitle, showarrow=False, font=dict(color="#E8F5EE", size=9.5), align="center")

    fig.add_annotation(x=0.50, y=0.53, text="<b>ANTI-DATA-LEAKAGE BOUNDARY (Fit Preprocessing Only on Training Split)</b>", showarrow=False, font=dict(color="#92400E", size=10), bgcolor="#FEF3C7", bordercolor="#D97706", borderwidth=1)

    fig.update_layout(
        title=dict(text="AgroGuide System Architecture & Leak-Free ML Pipeline", font=dict(size=17, color=THEME_COLORS["dark_green"])),
        xaxis=dict(range=[0.0, 1.0], showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(range=[0.0, 1.02], showgrid=False, zeroline=False, showticklabels=False),
        paper_bgcolor="white", plot_bgcolor="white", height=420, margin=dict(l=15, r=15, t=55, b=15),
    )
    return fig


def build_cleaning_flow_sankey(report: CleaningReport) -> go.Figure:
    """Sankey diagram visualizing row retention and exclusions during data cleaning."""
    orig = report.original_rows
    kept = report.cleaned_rows
    miss_t = report.missing_target_rows_removed
    dups = report.duplicates_removed
    imp_r = report.impossible_rows_removed
    all_miss = report.all_missing_feature_rows_removed

    labels = [
        f"Raw Uploaded Rows ({orig})",
        f"Cleaned Modeling Dataset ({kept})",
        f"Excluded: Missing Crop Label ({miss_t})",
        f"Removed: Exact Duplicates ({dups})",
        f"Removed: Impossible Row Action ({imp_r})",
        f"Removed: All Features Missing ({all_miss})",
    ]
    sources = [0, 0, 0, 0, 0]
    targets = [1, 2, 3, 4, 5]
    values = [max(kept, 0), max(miss_t, 0), max(dups, 0), max(imp_r, 0), max(all_miss, 0)]
    link_colors = [
        "rgba(45, 106, 79, 0.45)",
        "rgba(185, 28, 28, 0.45)",
        "rgba(217, 119, 6, 0.45)",
        "rgba(180, 83, 9, 0.45)",
        "rgba(107, 114, 128, 0.45)",
    ]

    f_src, f_tgt, f_val, f_col = [], [], [], []
    for i, (s, t, v, c) in enumerate(zip(sources, targets, values, link_colors)):
        if i == 0 or v > 0:
            f_src.append(s)
            f_tgt.append(t)
            f_val.append(max(v, 1 if i == 0 else 0))
            f_col.append(c)

    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=18, thickness=22, line=dict(color="#1B4332", width=1),
                    label=labels, color=["#1B4332", "#40916C", "#B91C1C", "#D97706", "#B45309", "#6B7280"],
                ),
                link=dict(source=f_src, target=f_tgt, value=f_val, color=f_col),
            )
        ]
    )
    fig.update_layout(
        title=dict(text="Data Cleaning Record Flow (Raw Rows → Cleaned Dataset)", font=dict(size=16, color=THEME_COLORS["dark_green"])),
        paper_bgcolor="white", font=dict(size=12, color=THEME_COLORS["text_dark"]), height=320, margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    title: str,
    body: str,
    title_color: str = "#FFFFFF",
    body_color: str = "#E8F5EE",
    lw: float = 1.6,
) -> None:
    """Draw a crisp rounded component card on the architecture canvas."""
    card = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.06,rounding_size=0.16",
        linewidth=lw,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(card)
    ax.text(
        x + w / 2,
        y + h - 0.30,
        title,
        ha="center",
        va="center",
        fontsize=10.0,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + (h - 0.42) / 2,
        body,
        ha="center",
        va="center",
        fontsize=8.1,
        color=body_color,
        linespacing=1.32,
        zorder=4,
    )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#2D6A4F",
    rad: float = 0.0,
) -> None:
    """Draw a clean directional connector arrow."""
    arrow = patches.FancyArrowPatch(
        start,
        end,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        linewidth=1.9,
        color=color,
        zorder=5,
    )
    ax.add_patch(arrow)


def _draw_ortho_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    color: str = "#2D6A4F",
) -> None:
    """Draw a crisp orthogonal connector polyline with an arrowhead on the final segment."""
    if len(points) < 2:
        return
    if len(points) > 2:
        xs = [p[0] for p in points[:-1]]
        ys = [p[1] for p in points[:-1]]
        ax.plot(xs, ys, color=color, linewidth=1.9, solid_capstyle="round", solid_joinstyle="round", zorder=5)
    arrow = patches.FancyArrowPatch(
        points[-2],
        points[-1],
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        linewidth=1.9,
        color=color,
        zorder=5,
    )
    ax.add_patch(arrow)


def export_architecture_diagram_png(output_path: Optional[str] = None) -> str:
    """Render a 5-layer publication-grade Matplotlib PNG blueprint of the AgroGuide Architecture."""
    if output_path is None:
        os.makedirs(GRAPHS_DIR, exist_ok=True)
        output_path = os.path.join(GRAPHS_DIR, "agroguide_architecture_pipeline.png")
    else:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(16.5, 11.2), dpi=220)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 11.2)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Title Banner
    header_bg = patches.FancyBboxPatch(
        (0.3, 10.15), 15.9, 0.85,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor="#1B4332", edgecolor="#1B4332", zorder=1,
    )
    ax.add_patch(header_bg)
    ax.text(
        8.25, 10.68,
        "AgroGuide – 5-Tier Smart Crop Recommendation System Architecture",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color="#FFFFFF", zorder=2,
    )
    ax.text(
        8.25, 10.33,
        "DATATHON 2026 Agriculture Track  |  Leak-Free Scikit-Learn Pipelines  |  Macro-F1 Governance  |  Explainable Decision Support",
        ha="center", va="center", fontsize=9.8, color="#D8F3DC", zorder=2,
    )

    # Tier Swimlanes (generous gaps between tiers for orthogonal routing)
    tiers = [
        (0.3, 8.20, 15.9, 1.65, "#F2F9F4", "#B7E4C7", "TIER 1 • DATA INGESTION & AUDIT", "#1B4332"),
        (0.3, 6.22, 15.9, 1.65, "#F2F9F4", "#B7E4C7", "TIER 2 • CLEANING & EDA", "#1B4332"),
        (0.3, 3.66, 15.9, 1.92, "#EEF7F1", "#95D5B2", "TIER 3 • LEAK-FREE ML TRAINING", "#1B4332"),
        (0.3, 1.82, 15.9, 1.54, "#F0FDFA", "#99F6E4", "TIER 4 • EVALUATION, XAI & JOBLIB", "#0F766E"),
        (0.3, 0.16, 15.9, 1.38, "#F8FBF9", "#CBE7D4", "TIER 5 • RECOMMENDATION & ADVISORY", "#1B4332"),
    ]
    for x, y, w, h, fc, ec, label, lc in tiers:
        lane = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03,rounding_size=0.14",
            linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=1,
        )
        ax.add_patch(lane)
        ax.text(
            x + 0.22, y + h - 0.19, label,
            ha="left", va="center", fontsize=8.6, fontweight="bold", color=lc,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor=ec, lw=1.0),
            zorder=2,
        )

    # --- TIER 1 CARDS ---
    _draw_box(ax, 0.55, 8.34, 3.45, 1.12, "#1B4332", "#D8F3DC",
              "1A. CSV Upload & Safe Parser", "UTF-8 / Latin-1 fallback\nBlank CSV template download\nLocal data/ auto-detection")
    _draw_box(ax, 4.45, 8.34, 3.65, 1.12, "#2D6A4F", "#D8F3DC",
              "1B. Schema Alias & Type Auditor", "Maps N, P, K, Temp, Hum, pH, Rain, Label\nDetects non-numeric & missing cells\nFlags impossible physical bounds")
    _draw_box(ax, 8.55, 8.34, 3.70, 1.12, "#40916C", "#D8F3DC",
              "1C. Dataset Quality Scorer (0–100)", "5 Weighted Criteria: Schema (20%),\nCompleteness (25%), Uniqueness (15%),\nValidity (25%), Label Integrity (15%)")
    _draw_box(ax, 12.70, 8.34, 3.25, 1.12, "#FFFFFF", "#2D6A4F",
              "1D. Provenance & Metadata", "Records source, uploader, version,\nlicence, feature scope & limitations\nIncluded in all report exports",
              title_color="#1B4332", body_color="#4F6358")
    _draw_arrow(ax, (4.05, 8.90), (4.40, 8.90))
    _draw_arrow(ax, (8.15, 8.90), (8.50, 8.90))
    _draw_arrow(ax, (12.30, 8.90), (12.65, 8.90))

    # --- TIER 2 CARDS ---
    _draw_box(ax, 0.55, 6.36, 4.55, 1.12, "#1B4332", "#D8F3DC",
              "2A. Conservative Cleaning Pipeline", "Excludes missing target labels (never invented)\nRemoves exact duplicates • Coerces invalid values\nPreserves legitimate crop-specific IQR outliers")
    _draw_box(ax, 5.55, 6.36, 3.25, 1.12, "#FFFFFF", "#40916C",
              "2B. Audit & Sankey Flow", "Original vs. cleaned row counts\nIQR fence summary per feature\nDownloadable cleaned CSV",
              title_color="#1B4332", body_color="#4F6358")
    _draw_box(ax, 9.25, 6.36, 6.70, 1.12, "#2D6A4F", "#D8F3DC",
              "2C. Exploratory Data Analysis Suite (8+ Interactive Visualizations)",
              "1. Crop Balance   2. N-P-K Histograms   3. Temp & Humidity   4. Soil pH\n5. Rainfall + Box   6. Correlation Matrix   7. Crop Boxplots   8. Z-Score Outliers")
    # Clean orthogonal drop from 1B -> 2A (enters right side of 2A at x=4.55, clear of TIER 2 badge)
    _draw_ortho_arrow(ax, [(6.27, 8.28), (6.27, 8.02), (4.55, 8.02), (4.55, 7.54)])
    _draw_arrow(ax, (5.16, 6.92), (5.50, 6.92))
    _draw_arrow(ax, (8.85, 6.92), (9.20, 6.92))

    # --- ANTI-LEAKAGE BOUNDARY ---
    ax.plot([0.3, 16.2], [5.89, 5.89], linestyle="--", linewidth=2.0, color="#D97706", zorder=4)
    ax.text(
        9.40, 5.89,
        "  ANTI-DATA-LEAKAGE BOUNDARY  •  TRAIN / TEST SPLIT EXECUTED BEFORE IMPUTATION, SCALING & ENCODING  ",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF3C7", edgecolor="#D97706", lw=1.3),
        zorder=6,
    )

    # --- TIER 3 CARDS ---
    _draw_box(ax, 0.55, 3.82, 3.30, 1.24, "#B45309", "#FDE68A",
              "3A. Stratified Split & Encoder", "80% Train / 20% Held-Out Test\nLabelEncoder fit ONLY on y_train\n5-Fold Stratified CV on Train")
    _draw_box(ax, 4.30, 3.82, 3.45, 1.24, "#2D6A4F", "#D8F3DC",
              "3B. Sklearn Preprocessing Pipe", "1. SimpleImputer(strategy='median')\n2. StandardScaler()\nFitted strictly on X_train")
    _draw_box(ax, 8.20, 3.82, 2.35, 1.24, "#FFFFFF", "#6B7280",
              "3C-1. Dummy Classifier", "Baseline Reference\nstrategy='most_frequent'\nSanity-check floor",
              title_color="#374151", body_color="#4B5563")
    _draw_box(ax, 10.85, 3.82, 2.40, 1.24, "#40916C", "#D8F3DC",
              "3C-2. Decision Tree", "Non-linear Rule Splits\nConfigurable max_depth\nmin_samples_leaf=2")
    _draw_box(ax, 13.55, 3.82, 2.40, 1.24, "#1B4332", "#D8F3DC",
              "3C-3. Random Forest", "Bagged Tree Ensemble\n50–400 estimators\nVariance reduction")

    # Clean vertical drop from 2A -> 3A at x=3.55 (left of centered-right leakage pill, clear of TIER 3 badge)
    _draw_ortho_arrow(ax, [(3.55, 6.30), (3.55, 5.12)], color="#2D6A4F")
    _draw_arrow(ax, (3.91, 4.44), (4.24, 4.44))
    # Fan-out bus from 3B into 3C-1, 3C-2, 3C-3 (bus at y=5.26 sits cleanly above all 3 cards)
    _draw_arrow(ax, (7.80, 4.44), (8.14, 4.44))
    _draw_ortho_arrow(ax, [(6.02, 5.12), (6.02, 5.28), (12.05, 5.28), (12.05, 5.12)], color="#40916C")
    _draw_ortho_arrow(ax, [(12.05, 5.28), (14.75, 5.28), (14.75, 5.12)], color="#1B4332")

    # --- TIER 4 CARDS ---
    _draw_box(ax, 0.55, 1.96, 5.20, 1.06, "#0F766E", "#CCFBF1",
              "4A. Held-Out Test Evaluation & Macro-F1 Selection Gate",
              "Accuracy, Macro Precision, Macro Recall, Macro F1 (Primary), Weighted F1\nTrain–Test Overfit Gap • Interactive Confusion Matrix • Classification Report")
    _draw_box(ax, 6.15, 1.96, 5.15, 1.06, "#2D6A4F", "#D8F3DC",
              "4B. Dual Explainability Engine (Non-Causal)",
              "Tree Split Impurity Importance + Held-Out Permutation Macro-F1 Drop\nPlain-language driver summary + explicit non-causation warning")
    _draw_box(ax, 11.70, 1.96, 4.25, 1.06, "#FFFFFF", "#0F766E",
              "4C. Joblib Model Artifact Bundle",
              "Saves all 3 Pipelines + LabelEncoder + Split Info\nmodels/agroguide_model_bundle.joblib",
              title_color="#0F766E", body_color="#4F6358")

    # Fan-in collector bus in inter-tier gap y=3.50 (below Tier 3, above Tier 4) entering 4A at x=4.95
    ax.plot([9.37, 9.37], [3.76, 3.50], color="#0F766E", lw=1.9, zorder=5)
    ax.plot([12.05, 12.05], [3.76, 3.50], color="#0F766E", lw=1.9, zorder=5)
    ax.plot([14.75, 14.75], [3.76, 3.50], color="#0F766E", lw=1.9, zorder=5)
    _draw_ortho_arrow(ax, [(14.75, 3.50), (4.95, 3.50), (4.95, 3.08)], color="#0F766E")

    _draw_arrow(ax, (5.80, 2.49), (6.10, 2.49), color="#0F766E")
    _draw_arrow(ax, (11.35, 2.49), (11.65, 2.49), color="#0F766E")

    # --- TIER 5 CARDS ---
    _draw_box(ax, 0.55, 0.28, 3.50, 0.90, "#1B4332", "#D8F3DC",
              "5A. Strict Input Validator", "Checks bounds & training range\nFlags extrapolation warnings")
    _draw_box(ax, 4.40, 0.28, 4.25, 0.90, "#2D6A4F", "#D8F3DC",
              "5B. Top-3 Crops & Empirical Profile", "Predicts top-3 scored categories\nCompares input vs. crop IQR (Q1–Q3)")
    _draw_box(ax, 9.00, 0.28, 3.30, 0.90, "#FFFFFF", "#2D6A4F",
              "5C. Report & CSV Exports", "Full Markdown Analysis Report\nPrediction CSV & Summary",
              title_color="#1B4332", body_color="#4F6358")
    _draw_box(ax, 12.65, 0.28, 3.30, 0.90, "#FEF3C7", "#D97706",
              "5D. Agronomic Validation Gate", "Scores ≠ yield probability\nLocal lab & expert check required",
              title_color="#92400E", body_color="#78350F")

    # Clean orthogonal drop from 4C -> 5A through inter-tier gap y=1.68 (enters 5A at x=3.85, clear of TIER 5 badge)
    _draw_ortho_arrow(ax, [(13.80, 1.90), (13.80, 1.68), (3.85, 1.68), (3.85, 1.24)], color="#1B4332")
    _draw_arrow(ax, (4.10, 0.73), (4.35, 0.73))
    _draw_arrow(ax, (8.70, 0.73), (8.95, 0.73))
    _draw_arrow(ax, (12.35, 0.73), (12.60, 0.73), color="#D97706")

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return output_path
