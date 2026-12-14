"""Exploratory Data Analysis (EDA) visualizations and data-driven observations."""

from __future__ import annotations

from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

from src.config import CHART_PALETTE, FEATURE_COLUMNS, FEATURE_LABELS, TARGET_COLUMN, THEME_COLORS


def _apply_plotly_theme(fig: go.Figure, title: str, height: int = 440) -> go.Figure:
    """Apply consistent AgroGuide typography and green/white styling to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=17, color=THEME_COLORS["dark_green"])),
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        font=dict(color=THEME_COLORS["text_dark"], size=12),
        height=height,
        margin=dict(l=55, r=30, t=60, b=55),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E5EFE9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E5EFE9", zeroline=False)
    return fig


def plot_crop_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """1. Crop distribution bar chart with observed balance summary."""
    counts = df[TARGET_COLUMN].value_counts().reset_index()
    counts.columns = ["Crop", "Count"]
    counts = counts.sort_values("Count", ascending=True)

    fig = px.bar(
        counts,
        x="Count",
        y="Crop",
        orientation="h",
        text="Count",
        color="Count",
        color_continuous_scale=["#95D5B2", "#2D6A4F", "#1B4332"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False)
    _apply_plotly_theme(
        fig,
        "1. Crop Class Distribution Across Dataset",
        height=max(420, min(850, 26 * len(counts) + 120)),
    )
    fig.update_xaxes(title_text="Number of Records")
    fig.update_yaxes(title_text="Crop Label")

    n_crops = len(counts)
    min_c, max_c = int(counts["Count"].min()), int(counts["Count"].max())
    ratio = min_c / max(1, max_c)
    if ratio >= 0.9:
        balance_note = "The dataset is well balanced across crop categories."
    elif ratio >= 0.5:
        balance_note = "The dataset has moderate class imbalance across crop categories."
    else:
        balance_note = (
            "The dataset shows substantial class imbalance; stratified splitting and "
            "Macro F1-score are critical to prevent majority-class bias."
        )

    obs = (
        f"**Observation:** There are **{n_crops}** distinct crop categories with record counts "
        f"ranging from **{min_c}** (`{counts.iloc[0]['Crop']}`) to **{max_c}** (`{counts.iloc[-1]['Crop']}`). "
        f"{balance_note}"
    )
    return fig, obs


def plot_npk_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """2. Nitrogen, Phosphorus, and Potassium (N, P, K) distributions."""
    npk_cols = ["N", "P", "K"]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[FEATURE_LABELS[c] for c in npk_cols],
        horizontal_spacing=0.08,
    )
    colors = ["#1B4332", "#40916C", "#52B788"]
    stats_parts: List[str] = []

    for idx, (col, color) in enumerate(zip(npk_cols, colors), start=1):
        vals = df[col].dropna()
        fig.add_trace(
            go.Histogram(x=vals, nbinsx=28, name=col, marker_color=color, opacity=0.88),
            row=1,
            col=idx,
        )
        fig.update_xaxes(title_text=FEATURE_LABELS[col], row=1, col=idx)
        if idx == 1:
            fig.update_yaxes(title_text="Record Count", row=1, col=idx)
        stats_parts.append(
            f"**{col}** (median {vals.median():.1f}, IQR {vals.quantile(0.75) - vals.quantile(0.25):.1f}, "
            f"range {vals.min():.1f}–{vals.max():.1f})"
        )

    _apply_plotly_theme(fig, "2. Soil Macronutrient (N, P, K) Distributions", height=420)
    fig.update_layout(showlegend=False)

    obs = (
        "**Observation:** Macronutrient distributions in the cleaned dataset: "
        + "; ".join(stats_parts)
        + ". Multimodal peaks or long upper tails typically reflect distinct crop-group nutrient regimes in the sample."
    )
    return fig, obs


def plot_temp_humidity_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """3. Temperature and Humidity distributions plus joint relationship."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Temperature (°C) Distribution", "Relative Humidity (%) Distribution"],
        horizontal_spacing=0.10,
    )
    temp = df["temperature"].dropna()
    hum = df["humidity"].dropna()

    fig.add_trace(
        go.Histogram(x=temp, nbinsx=28, name="Temperature", marker_color="#D97706", opacity=0.85),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Histogram(x=hum, nbinsx=28, name="Humidity", marker_color="#0F766E", opacity=0.85),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Temperature (°C)", row=1, col=1)
    fig.update_xaxes(title_text="Relative Humidity (%)", row=1, col=2)
    fig.update_yaxes(title_text="Record Count", row=1, col=1)
    fig.update_yaxes(title_text="Record Count", row=1, col=2)

    _apply_plotly_theme(fig, "3. Temperature and Humidity Distributions", height=420)
    fig.update_layout(showlegend=False)

    corr_th = df[["temperature", "humidity"]].dropna().corr().iloc[0, 1] if len(df) > 2 else 0.0
    obs = (
        f"**Observation:** Temperature spans **{temp.min():.1f}°C to {temp.max():.1f}°C** "
        f"(median **{temp.median():.1f}°C**), while relative humidity spans **{hum.min():.1f}% to {hum.max():.1f}%** "
        f"(median **{hum.median():.1f}%**). Linear Pearson correlation between temperature and humidity in this sample "
        f"is **{corr_th:.2f}**."
    )
    return fig, obs


def plot_ph_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """4. Soil pH distribution with neutral pH 7.0 reference."""
    ph = df["ph"].dropna()
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=ph,
            nbinsx=30,
            marker_color="#2D6A4F",
            opacity=0.88,
            name="Soil pH",
        )
    )
    fig.add_vline(
        x=7.0,
        line_dash="dash",
        line_color="#B45309",
        annotation_text="Neutral pH (7.0)",
        annotation_position="top right",
    )
    _apply_plotly_theme(fig, "4. Soil pH Distribution", height=400)
    fig.update_xaxes(title_text="Soil pH (0–14 scale)")
    fig.update_yaxes(title_text="Record Count")

    acidic_pct = float((ph < 6.5).mean() * 100)
    neutral_pct = float(((ph >= 6.5) & (ph <= 7.5)).mean() * 100)
    alkaline_pct = float((ph > 7.5).mean() * 100)

    obs = (
        f"**Observation:** Soil pH ranges from **{ph.min():.2f} to {ph.max():.2f}** with a median of "
        f"**{ph.median():.2f}**. Roughly **{acidic_pct:.1f}%** of records fall below pH 6.5, "
        f"**{neutral_pct:.1f}%** lie in the 6.5–7.5 band, and **{alkaline_pct:.1f}%** exceed pH 7.5."
    )
    return fig, obs


def plot_rainfall_distribution(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """5. Rainfall distribution with marginal box plot."""
    rain = df["rainfall"].dropna()
    fig = px.histogram(
        df.dropna(subset=["rainfall"]),
        x="rainfall",
        nbins=32,
        marginal="box",
        color_discrete_sequence=["#0284C7"],
    )
    _apply_plotly_theme(fig, "5. Rainfall Distribution (with Box Plot)", height=430)
    fig.update_xaxes(title_text="Rainfall (mm)")
    fig.update_yaxes(title_text="Record Count", row=1, col=1)

    skew_val = float(rain.skew()) if len(rain) > 2 else 0.0
    skew_desc = "right-skewed" if skew_val > 0.5 else ("left-skewed" if skew_val < -0.5 else "roughly symmetric")
    obs = (
        f"**Observation:** Rainfall ranges from **{rain.min():.1f} mm to {rain.max():.1f} mm** "
        f"(median **{rain.median():.1f} mm**, mean **{rain.mean():.1f} mm**). "
        f"The distribution is **{skew_desc}** (skewness = {skew_val:.2f}), indicating wide water-regime variation across crops."
    )
    return fig, obs


def plot_correlation_heatmap(df: pd.DataFrame) -> Tuple[go.Figure, plt.Figure, str]:
    """6. Correlation heatmap (Plotly interactive + Seaborn static) across the 7 measurements."""
    corr = df[FEATURE_COLUMNS].corr(numeric_only=True).round(2)

    fig_plotly = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=[FEATURE_LABELS[c] for c in corr.columns],
            y=[FEATURE_LABELS[c] for c in corr.index],
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=corr.values,
            texttemplate="%{text:.2f}",
            hovertemplate="%{y} vs %{x}: r = %{z:.2f}<extra></extra>",
        )
    )
    _apply_plotly_theme(fig_plotly, "6. Feature Correlation Heatmap (Pearson r)", height=480)
    fig_plotly.update_xaxes(side="bottom", tickangle=-25)

    # Also build a crisp Seaborn matplotlib figure for report/export & dual-library showcase
    fig_mpl, ax = plt.subplots(figsize=(7.5, 5.5), dpi=140)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Pearson r)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    # Find strongest off-diagonal pair
    corr_unstacked = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
    if len(corr_unstacked) > 0:
        max_pair = corr_unstacked.idxmax()
        max_r = corr.loc[max_pair[0], max_pair[1]]
        pair_text = (
            f"The strongest linear correlation is between **{max_pair[0]}** and **{max_pair[1]}** "
            f"(r = **{max_r:.2f}**)."
        )
    else:
        pair_text = "Insufficient records to compute pairwise correlations."

    obs = (
        f"**Observation:** {pair_text} Remember that Pearson correlation captures only linear association "
        "and does not imply causation or rule out non-linear multi-feature crop boundaries."
    )
    return fig_plotly, fig_mpl, obs


def plot_feature_across_crops(df: pd.DataFrame, feature: str = "rainfall") -> Tuple[go.Figure, str]:
    """7. Feature comparison across crop categories (ordered box plot)."""
    if feature not in FEATURE_COLUMNS:
        feature = "rainfall"

    valid = df[[feature, TARGET_COLUMN]].dropna()
    order = (
        valid.groupby(TARGET_COLUMN)[feature]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig = px.box(
        valid,
        x=TARGET_COLUMN,
        y=feature,
        category_orders={TARGET_COLUMN: order},
        color=TARGET_COLUMN,
        color_discrete_sequence=CHART_PALETTE,
    )
    _apply_plotly_theme(
        fig,
        f"7. {FEATURE_LABELS[feature]} Comparison Across Crops (Ordered by Median)",
        height=480,
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Crop Label", tickangle=-40)
    fig.update_yaxes(title_text=FEATURE_LABELS[feature])

    medians = valid.groupby(TARGET_COLUMN)[feature].median().sort_values(ascending=False)
    top_crop, top_val = medians.index[0], medians.iloc[0]
    bot_crop, bot_val = medians.index[-1], medians.iloc[-1]

    obs = (
        f"**Observation:** Across crops in this dataset, **{top_crop}** exhibits the highest median "
        f"{FEATURE_LABELS[feature]} (**{top_val:.2f}**), whereas **{bot_crop}** exhibits the lowest median "
        f"(**{bot_val:.2f}**). Distinct separation between boxes indicates discriminative signal for tree-based models."
    )
    return fig, obs


def plot_outlier_analysis(df: pd.DataFrame) -> Tuple[go.Figure, str]:
    """8. Standardized (z-score) box plot across all 7 numerical features for outlier inspection."""
    melted_frames: List[pd.DataFrame] = []
    outlier_counts: Dict[str, int] = {}

    for col in FEATURE_COLUMNS:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        std = s.std()
        z = (s - s.mean()) / std if std > 0 else (s - s.mean())
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        iqr_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        outlier_counts[col] = iqr_out
        melted_frames.append(
            pd.DataFrame({"Feature": FEATURE_LABELS[col], "Z-Score": z.values, "Raw Value": s.values})
        )

    long_df = pd.concat(melted_frames, ignore_index=True) if melted_frames else pd.DataFrame()
    fig = px.box(
        long_df,
        x="Feature",
        y="Z-Score",
        color="Feature",
        color_discrete_sequence=CHART_PALETTE,
        points="outliers",
        hover_data=["Raw Value"],
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#6B7280")
    _apply_plotly_theme(
        fig,
        "8. Outlier Analysis Across Features (Standardized Z-Score Box Plots)",
        height=450,
    )
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title_text="Soil / Climate Feature", tickangle=-20)
    fig.update_yaxes(title_text="Standardized Z-Score (SD from Mean)")

    total_out = sum(outlier_counts.values())
    top_feat = max(outlier_counts, key=outlier_counts.get) if outlier_counts else "N/A"
    top_cnt = outlier_counts.get(top_feat, 0)
    obs = (
        f"**Observation:** Using the 1.5×IQR rule across individual features, **{total_out}** feature-level "
        f"statistical outlier points were detected, led by **{top_feat}** ({top_cnt} points). "
        "Because multi-crop datasets combine diverse ecological niches, these points often represent valid "
        "high-demand crops rather than measurement errors."
    )
    return fig, obs
