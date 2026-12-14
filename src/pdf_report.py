"""Smart PDF Report generator using Matplotlib PdfPages (zero extra dependencies)."""

from __future__ import annotations

import io
import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages

from src.config import FEATURE_COLUMNS, FEATURE_LABELS, FEATURE_UNITS
from src.data_cleaning import CleaningReport
from src.data_loader import DatasetAuditReport
from src.evaluation import build_comparison_table
from src.ml_pipeline import TrainingBundle
from src.recommender import RecommendationResult


def _wrap_lines(text: str, width: int = 92) -> List[str]:
    """Wrap long prose cleanly for PDF pages."""
    lines: List[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            lines.append("")
        else:
            lines.extend(textwrap.wrap(raw, width=width))
    return lines


def generate_smart_pdf_report(
    dataset_name: Optional[str] = None,
    metadata: Optional[Dict[str, str]] = None,
    audit: Optional[DatasetAuditReport] = None,
    cleaning: Optional[CleaningReport] = None,
    bundle: Optional[Union[TrainingBundle, Dict[str, Any]]] = None,
    feature_importance_df: Optional[pd.DataFrame] = None,
    recommendation: Optional[RecommendationResult] = None,
    cleaned_df: Optional[pd.DataFrame] = None,
) -> bytes:
    """
    Generate a multi-page AgroGuide Smart Agricultural PDF Report from actual application data.
    Gracefully adapts to whichever sections (dataset, training, prediction) are currently available.
    """
    buf = io.BytesIO()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = metadata or {}

    with PdfPages(buf) as pdf:
        # ------------------------------------------------------------------
        # PAGE 1: Executive Summary, Dataset Audit & Crop Recommendation
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 Portrait
        fig.patch.set_facecolor("#FFFFFF")
        ax = fig.add_axes([0.06, 0.05, 0.88, 0.90])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        # Top green header banner
        header_rect = plt.Rectangle((0, 0.90), 1, 0.095, facecolor="#1B4332", edgecolor="none")
        ax.add_patch(header_rect)
        ax.text(0.03, 0.96, "AgroGuide – Smart Crop Recommendation Report", fontsize=16, fontweight="bold", color="#FFFFFF", va="center")
        ax.text(0.03, 0.922, f"Generated: {ts}   |   Dataset: {dataset_name or 'Persisted Model Only'}", fontsize=9.2, color="#D8F3DC", va="center")

        y = 0.87

        # Section 1: Recommendation Summary (if available)
        ax.text(0.01, y, "1. Crop Recommendation Summary", fontsize=12.5, fontweight="bold", color="#1B4332")
        y -= 0.015
        ax.plot([0.01, 0.99], [y, y], color="#95D5B2", lw=1.2)
        y -= 0.028

        if recommendation is not None and recommendation.is_valid:
            top_str = " | ".join(
                f"#{s.rank} {s.crop.title()} ({s.model_score * 100:.1f}%)" if recommendation.supports_scores else f"#{s.rank} {s.crop.title()}"
                for s in recommendation.top_suggestions[:3]
            )
            ax.text(0.02, y, f"Primary Recommended Crop: {recommendation.predicted_crop.title()}", fontsize=11, fontweight="bold", color="#065F46")
            y -= 0.024
            ax.text(0.02, y, f"Model Used: {recommendation.model_used}", fontsize=9.5, color="#1B2A22")
            y -= 0.022
            ax.text(0.02, y, f"Top-3 Ranked Suggestions: {top_str}", fontsize=9.5, color="#1B2A22")
            y -= 0.022
            ax.text(0.02, y, "Note: Model scores indicate relative classifier confidence—not guaranteed crop success probabilities.", fontsize=8.5, style="italic", color="#4F6358")
            y -= 0.028

            # Input parameters compact grid
            inp_parts = [f"{FEATURE_LABELS[k]}: {v:.2f} {FEATURE_UNITS[k]}" for k, v in recommendation.inputs.items()]
            for line in _wrap_lines("Submitted Inputs: " + " | ".join(inp_parts), width=95):
                ax.text(0.02, y, line, fontsize=8.8, color="#1B2A22")
                y -= 0.019
            if recommendation.validation_warnings:
                y -= 0.006
                for w in recommendation.validation_warnings[:3]:
                    for line in _wrap_lines(f"Warning: {w}", width=92):
                        ax.text(0.02, y, line, fontsize=8.3, color="#B45309")
                        y -= 0.018
        else:
            ax.text(0.02, y, "No crop prediction has been executed in the current session yet.", fontsize=9.5, color="#4F6358")
            y -= 0.028

        y -= 0.02

        # Section 2: Dataset Audit & Cleaning Summary
        ax.text(0.01, y, "2. Dataset Quality & Cleaning Summary", fontsize=12.5, fontweight="bold", color="#1B4332")
        y -= 0.015
        ax.plot([0.01, 0.99], [y, y], color="#95D5B2", lw=1.2)
        y -= 0.028

        if audit is not None:
            summary_lines = [
                f"Total Raw Records: {audit.total_rows:,}   |   Total Columns: {audit.total_columns}   |   Crop Classes: {len(audit.crop_distribution)}",
                f"Dataset Quality Score: {audit.quality_score:.1f} / 100 ({audit.quality_grade})",
                f"Missing Cells (Raw): {audit.total_missing_cells:,}   |   Exact Duplicates (Raw): {audit.exact_duplicate_rows:,}",
            ]
            if cleaning is not None:
                summary_lines.extend(
                    [
                        f"Cleaned Rows Retained: {cleaning.cleaned_rows:,} (Removed: {cleaning.rows_removed_total:,})",
                        f"Missing Labels Excluded: {cleaning.missing_target_rows_removed}   |   Duplicates Removed: {cleaning.duplicates_removed}",
                        f"Feature NaNs Deferred to Train-Only Pipeline Imputer: {cleaning.total_feature_nans_for_imputation}",
                    ]
                )
            for ln in summary_lines:
                ax.text(0.02, y, ln, fontsize=9.2, color="#1B2A22")
                y -= 0.022
        else:
            ax.text(0.02, y, "No CSV dataset was uploaded in this session (using persisted model artifact if available).", fontsize=9.2, color="#4F6358")
            y -= 0.024

        if meta:
            y -= 0.01
            for fld in ("source", "version", "licence"):
                if meta.get(fld):
                    for line in _wrap_lines(f"{fld.title()}: {meta[fld]}", width=92):
                        ax.text(0.02, y, line, fontsize=8.4, color="#4F6358")
                        y -= 0.018

        y -= 0.02

        # Section 3: Dataset Limitations & Responsible Use
        ax.text(0.01, y, "3. Dataset Limitations & Responsible Agronomic Use", fontsize=12.5, fontweight="bold", color="#1B4332")
        y -= 0.015
        ax.plot([0.01, 0.99], [y, y], color="#95D5B2", lw=1.2)
        y -= 0.026

        limits = [
            "• Historical dataset records may not represent every geographical region, altitude, or soil taxonomy.",
            "• Soil texture, micronutrients, irrigation, seed genetics, pests, and market economics are not included.",
            "• Feature importance reflects statistical predictive utility, NOT biological or agronomic causation.",
            "• Model outputs are exploratory decision-support suggestions, NOT verified agricultural advice.",
            "• Always conduct accredited local soil testing and consult an agricultural expert before planting.",
        ]
        for lim in limits:
            for line in _wrap_lines(lim, width=94):
                if y < 0.06:
                    break
                ax.text(0.02, y, line, fontsize=8.8, color="#1B2A22")
                y -= 0.019

        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ------------------------------------------------------------------
        # PAGE 2: Model Evaluation Comparison & Feature Importance Charts
        # ------------------------------------------------------------------
        if isinstance(bundle, TrainingBundle):
            comp_df = build_comparison_table(bundle)
            fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
            fig2.patch.set_facecolor("#FFFFFF")
            fig2.suptitle(
                "AgroGuide – Model Evaluation & Explainability",
                fontsize=14.5,
                fontweight="bold",
                color="#1B4332",
                y=0.97,
            )

            # Top subplot: Model Comparison Grouped Bars
            ax1 = fig2.add_axes([0.10, 0.56, 0.84, 0.32])
            metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]
            x = np.arange(len(comp_df))
            width = 0.19
            colors = ["#95D5B2", "#52B788", "#2D6A4F", "#1B4332"]
            for i, (m, col) in enumerate(zip(metrics, colors)):
                ax1.bar(x + (i - 1.5) * width, comp_df[m], width, label=m, color=col)
            ax1.set_xticks(x)
            ax1.set_xticklabels(comp_df["Model"], fontsize=8.8)
            ax1.set_ylim(0, 1.14)
            ax1.set_ylabel("Score (0.0 – 1.0)")
            ax1.set_title(
                f"Held-Out Test Evaluation (Best Selected by Macro F1: {bundle.best_model_name})",
                fontsize=11,
                fontweight="bold",
                color="#1B4332",
            )
            ax1.legend(loc="lower right", fontsize=8)
            ax1.grid(axis="y", linestyle="--", alpha=0.4)

            # Middle text summary of metrics table
            ax_tbl = fig2.add_axes([0.08, 0.42, 0.86, 0.11])
            ax_tbl.axis("off")
            tbl_lines = [
                f"{r['Model']}: Acc={r['Accuracy']:.4f} | Prec={r['Macro Precision']:.4f} | "
                f"Rec={r['Macro Recall']:.4f} | Macro F1={r['Macro F1-Score']:.4f} | CV={r['CV Macro F1 (Train)']}"
                for _, r in comp_df.iterrows()
            ]
            ax_tbl.text(0.0, 0.85, "Observed Evaluation Metrics:", fontsize=10, fontweight="bold", color="#1B4332")
            for idx, tline in enumerate(tbl_lines):
                ax_tbl.text(0.01, 0.60 - idx * 0.22, tline, fontsize=8.4, color="#1B2A22")

            # Bottom subplot: Feature Importance
            if feature_importance_df is not None and not feature_importance_df.empty:
                ax2 = fig2.add_axes([0.24, 0.09, 0.70, 0.29])
                imp_sorted = feature_importance_df.sort_values("Model Importance (%)", ascending=True)
                ax2.barh(imp_sorted["Display Name"], imp_sorted["Model Importance (%)"], color="#2D6A4F")
                ax2.set_xlabel("Relative Feature Importance (%)")
                ax2.set_title(
                    f"Feature Importance – {bundle.best_model_name} (Does Not Imply Causation)",
                    fontsize=10.5,
                    fontweight="bold",
                    color="#1B4332",
                )
                ax2.grid(axis="x", linestyle="--", alpha=0.4)

            pdf.savefig(fig2, bbox_inches="tight")
            plt.close(fig2)

        # ------------------------------------------------------------------
        # PAGE 3: Exploratory Data Analysis Charts (if cleaned_df available)
        # ------------------------------------------------------------------
        if cleaned_df is not None and len(cleaned_df) >= 3:
            fig3 = plt.figure(figsize=(8.27, 11.69), dpi=150)
            fig3.patch.set_facecolor("#FFFFFF")
            fig3.suptitle(
                "AgroGuide – Exploratory Data Insights",
                fontsize=14.5,
                fontweight="bold",
                color="#1B4332",
                y=0.97,
            )

            ax_crop = fig3.add_axes([0.22, 0.55, 0.72, 0.35])
            counts = cleaned_df["label"].astype(str).value_counts().sort_values(ascending=True)
            counts.plot(kind="barh", color="#2D6A4F", ax=ax_crop)
            ax_crop.set_title("Crop Class Distribution (Cleaned Dataset)", fontsize=11, fontweight="bold", color="#1B4332")
            ax_crop.set_xlabel("Record Count")
            ax_crop.set_ylabel("Crop")
            ax_crop.tick_params(axis="y", labelsize=8)

            ax_corr = fig3.add_axes([0.14, 0.08, 0.76, 0.38])
            corr = cleaned_df[FEATURE_COLUMNS].corr(numeric_only=True)
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", vmin=-1, vmax=1, square=True, ax=ax_corr)
            ax_corr.set_title("Soil & Climate Feature Correlation Matrix (Pearson r)", fontsize=11, fontweight="bold", color="#1B4332")

            pdf.savefig(fig3, bbox_inches="tight")
            plt.close(fig3)

    buf.seek(0)
    return buf.getvalue()
