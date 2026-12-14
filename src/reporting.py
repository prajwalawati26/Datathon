"""Downloadable analysis reports and prediction result exports."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Dict, Optional

import pandas as pd

from src.data_cleaning import CleaningReport
from src.data_loader import DatasetAuditReport
from src.evaluation import build_comparison_table
from src.ml_pipeline import TrainingBundle
from src.recommender import RecommendationResult


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Convert a DataFrame to a GitHub-flavored Markdown table without external dependencies."""
    if df.empty:
        return "_No records._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(row[c]).replace("|", "\\|").replace("\n", " ") for c in df.columns]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + rows)


def generate_analysis_report_markdown(
    dataset_name: str,
    metadata: Dict[str, str],
    audit: DatasetAuditReport,
    cleaning: Optional[CleaningReport] = None,
    bundle: Optional[TrainingBundle] = None,
    feature_importance_df: Optional[pd.DataFrame] = None,
) -> str:
    """Compile an end-to-end AgroGuide analysis report in Markdown format."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# AgroGuide – Smart Crop Recommendation Analysis Report",
        f"**Generated:** {ts}  ",
        f"**Dataset File:** {dataset_name}",
        "",
        "---",
        "## 1. Dataset Documentation & Metadata",
        f"- **Source:** {metadata.get('source', 'N/A')}",
        f"- **Uploader:** {metadata.get('uploader', 'N/A')}",
        f"- **Version:** {metadata.get('version', 'N/A')}",
        f"- **Licence:** {metadata.get('licence', 'N/A')}",
        f"- **Features:** {metadata.get('features', 'N/A')}",
        f"- **Documented Limitations:** {metadata.get('limitations', 'N/A')}",
        "",
        "## 2. Dataset Quality Audit",
        f"- **Total Raw Records:** {audit.total_rows}",
        f"- **Total Raw Columns:** {audit.total_columns}",
        f"- **Distinct Crop Classes:** {len(audit.crop_distribution)}",
        f"- **Total Missing Cells:** {audit.total_missing_cells}",
        f"- **Exact Duplicate Rows:** {audit.exact_duplicate_rows}",
        f"- **Dataset Quality Score:** **{audit.quality_score:.1f} / 100** ({audit.quality_grade})",
        "",
        "| Quality Criterion | Weight | Score | Weighted Points | Details |",
        "|---|---:|---:|---:|---|",
    ]
    for item in audit.quality_breakdown:
        lines.append(
            f"| {item.criterion} | {item.weight:.0%} | {item.score:.1f} | "
            f"{item.weighted_points:.2f} | {item.detail} |"
        )

    if cleaning is not None:
        lines.extend(
            [
                "",
                "## 3. Data Cleaning & Preprocessing Summary",
                f"- **Original Rows:** {cleaning.original_rows}",
                f"- **Cleaned Rows:** {cleaning.cleaned_rows}",
                f"- **Total Rows Removed:** {cleaning.rows_removed_total}",
                f"- **Missing Target Label Rows Excluded:** {cleaning.missing_target_rows_removed}",
                f"- **Exact Duplicates Removed:** {cleaning.duplicates_removed} (of {cleaning.duplicates_detected} detected)",
                f"- **Non-Numeric Feature Cells Coerced to NaN:** {sum(cleaning.non_numeric_cells_detected.values())}",
                f"- **Physically Impossible Feature Cells Identified:** {sum(cleaning.impossible_cells_detected.values())}",
                f"- **Feature NaNs Imputed Inside Train-Only Pipeline:** {cleaning.total_feature_nans_for_imputation}",
                "",
                "### Cleaning Decisions",
            ]
        )
        for dec in cleaning.cleaning_decisions:
            lines.append(f"- **{dec['Step']}:** {dec['Action']} — *{dec['Rationale']}*")

    if bundle is not None:
        comp_df = build_comparison_table(bundle)
        lines.extend(
            [
                "",
                "## 4. Machine Learning Evaluation Comparison",
                f"- **Train / Test Split:** {bundle.split_info['train_rows']} train / {bundle.split_info['test_rows']} test "
                f"(stratified={bundle.split_info['stratified']}, CV folds={bundle.split_info['cv_folds']})",
                f"- **Selected Best Model:** **{bundle.best_model_name}**",
                f"- **Selection Rationale:** {bundle.selection_rationale}",
                "",
                _df_to_markdown(comp_df),
            ]
        )

    if feature_importance_df is not None and not feature_importance_df.empty:
        lines.extend(
            [
                "",
                "## 5. Feature Importance Ranking",
                _df_to_markdown(feature_importance_df),
                "",
                "> **Causation Note:** Feature importance reflects predictive contribution within this trained model "
                "and dataset; it does not establish biological or agronomic causation.",
            ]
        )

    lines.extend(
        [
            "",
            "## 6. Responsible Use & Limitations",
            "- Dataset records may not represent every geographical region, soil texture, or microclimate.",
            "- Variables such as irrigation, seed genetics, pests, micronutrients, season, and market prices are excluded.",
            "- Predictions are ML-based decision-support suggestions, NOT verified agronomic advice.",
            "- Always conduct local soil testing and consult qualified agricultural experts before planting decisions.",
        ]
    )
    return "\n".join(lines)


def generate_prediction_csv(result: RecommendationResult) -> bytes:
    """Export the prediction inputs, top-3 suggestions, and empirical comparison to CSV."""
    rows = []
    for sug in result.top_suggestions:
        row = {
            "rank": sug.rank,
            "recommended_crop": sug.crop,
            "relative_model_score": round(sug.model_score, 4),
            "model_used": result.model_used,
        }
        row.update({f"input_{k}": v for k, v in result.inputs.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def generate_prediction_markdown(
    result: RecommendationResult,
    farmer_name: str = "",
    plot_name: str = "",
) -> str:
    """Export a readable Markdown summary of the crop recommendation result."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# AgroGuide – Crop Recommendation Result",
        f"**Generated:** {ts}  ",
    ]
    if farmer_name.strip():
        lines.append(f"**Farmer:** {farmer_name.strip()}  ")
    if plot_name.strip():
        lines.append(f"**Field / Village Plot:** {plot_name.strip()}  ")
    lines.extend(
        [
            f"**Model Used:** {result.model_used}  ",
            f"**Primary Predicted Crop:** **{result.predicted_crop}**",
            "",
            "## Top Model-Scored Crop Categories",
            "| Rank | Crop Category | Relative Model Score |",
            "|---:|---|---:|",
        ]
    )
    for sug in result.top_suggestions:
        lines.append(f"| {sug.rank} | {sug.crop} | {sug.model_score * 100:.2f}% |")

    lines.extend(
        [
            "",
            "## Input Measurements & Dataset Comparison",
            "| Feature | Your Input | Unit | Predicted Crop Median | Predicted Crop IQR | Empirical Status |",
            "|---|---:|---|---:|---|---|",
        ]
    )
    for row in result.nutrient_comparison:
        lines.append(
            f"| {row.display_name} | {row.user_value} | {row.unit} | "
            f"{row.crop_median} | {row.crop_q1_q3} | {row.empirical_status} |"
        )

    if result.validation_warnings:
        lines.extend(["", "## Validation Warnings"])
        for w in result.validation_warnings:
            lines.append(f"- {w}")

    lines.extend(
        [
            "",
            "## Agronomic Validation Disclaimer",
            "- Model scores reflect classifier confidence on historical dataset patterns, NOT guaranteed probabilities of crop success.",
            "- Local laboratory soil testing and consultation with an agricultural extension specialist are required before field implementation.",
        ]
    )
    return "\n".join(lines)
