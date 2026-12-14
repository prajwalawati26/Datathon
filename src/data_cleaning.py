"""Data cleaning, invalid/outlier inspection, and transparent reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import EXPECTED_COLUMNS, FEATURE_COLUMNS, FEATURE_DOMAIN_RULES, TARGET_COLUMN


@dataclass
class CleaningConfig:
    """User-configurable data cleaning options with conservative defaults."""

    remove_exact_duplicates: bool = True
    impossible_value_action: str = "coerce_to_nan"  # "coerce_to_nan" or "drop_row"
    drop_all_missing_feature_rows: bool = True
    preserve_statistical_outliers: bool = True


@dataclass
class OutlierSummaryRow:
    """IQR and domain-based outlier summary for one numerical feature."""

    feature: str
    q1: float
    median: float
    q3: float
    iqr: float
    lower_fence: float
    upper_fence: float
    iqr_outlier_count: int
    iqr_outlier_pct: float
    min_val: float
    max_val: float
    suspicious_count: int
    impossible_count: int


@dataclass
class CleaningReport:
    """Comprehensive audit of cleaning actions and decisions."""

    original_rows: int
    cleaned_rows: int
    rows_removed_total: int
    missing_values_per_column_before: Dict[str, int]
    missing_target_rows_removed: int
    all_missing_feature_rows_removed: int
    duplicates_detected: int
    duplicates_removed: int
    non_numeric_cells_detected: Dict[str, int]
    impossible_cells_detected: Dict[str, int]
    impossible_rows_removed: int
    impossible_cells_coerced_to_nan: int
    suspicious_cells_flagged: Dict[str, int]
    feature_nans_deferred_to_pipeline_imputer: Dict[str, int]
    total_feature_nans_for_imputation: int
    outlier_summary: List[OutlierSummaryRow] = field(default_factory=list)
    cleaning_decisions: List[Dict[str, str]] = field(default_factory=list)
    invalid_sample_records: pd.DataFrame = field(default_factory=pd.DataFrame)


def _is_missing_string_mask(series: pd.Series) -> pd.Series:
    """Identify missing or blank string tokens."""
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        stripped = series.astype(str).str.strip()
        return series.isna() | (stripped == "") | (stripped.str.lower().isin(["nan", "none", "null", "na"]))
    return series.isna()


def compute_outlier_summary(df_numeric: pd.DataFrame) -> List[OutlierSummaryRow]:
    """Compute IQR fences and domain-boundary outlier counts without removing rows."""
    rows: List[OutlierSummaryRow] = []
    for col in FEATURE_COLUMNS:
        s = pd.to_numeric(df_numeric[col], errors="coerce").dropna()
        if len(s) == 0:
            continue
        q1 = float(s.quantile(0.25))
        median = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        iqr_outliers = int(((s < lower_fence) | (s > upper_fence)).sum())

        rule = FEATURE_DOMAIN_RULES[col]
        imp_count = int(((s < rule.hard_min) | (s > rule.hard_max)).sum())
        susp_count = int(
            (
                ((s >= rule.hard_min) & (s < rule.suspicious_min))
                | ((s > rule.suspicious_max) & (s <= rule.hard_max))
            ).sum()
        )
        rows.append(
            OutlierSummaryRow(
                feature=col,
                q1=round(q1, 3),
                median=round(median, 3),
                q3=round(q3, 3),
                iqr=round(iqr, 3),
                lower_fence=round(lower_fence, 3),
                upper_fence=round(upper_fence, 3),
                iqr_outlier_count=iqr_outliers,
                iqr_outlier_pct=round(iqr_outliers / len(s) * 100.0, 2),
                min_val=round(float(s.min()), 3),
                max_val=round(float(s.max()), 3),
                suspicious_count=susp_count,
                impossible_count=imp_count,
            )
        )
    return rows


def clean_dataset(
    standardized_df: pd.DataFrame,
    config: Optional[CleaningConfig] = None,
) -> Tuple[pd.DataFrame, CleaningReport]:
    """
    Execute the AgroGuide data cleaning pipeline on a schema-standardized DataFrame.

    Important anti-leakage design:
    - Missing numerical feature values (including coerced non-numeric/impossible values)
      are converted to NaN here and NOT imputed globally across the full dataset.
    - Median imputation is performed strictly inside the Scikit-learn Pipeline fitted
      only on X_train during ML training, preventing train-test data leakage.
    - Missing target labels are excluded (never fabricated).
    - Statistical outliers are preserved and documented rather than blindly deleted.
    """
    if config is None:
        config = CleaningConfig()

    df = standardized_df[EXPECTED_COLUMNS].copy()
    original_rows = len(df)

    # 1. Missing counts before cleaning (including blank string tokens)
    missing_before: Dict[str, int] = {}
    for col in EXPECTED_COLUMNS:
        missing_before[col] = int(_is_missing_string_mask(df[col]).sum())

    # Track sample invalid records for transparent inspection
    invalid_records_frames: List[pd.DataFrame] = []

    # 2. Clean target labels & exclude missing target rows (never invent crop labels)
    target_missing_mask = _is_missing_string_mask(df[TARGET_COLUMN])
    missing_target_removed = int(target_missing_mask.sum())
    if missing_target_removed > 0:
        sample = df.loc[target_missing_mask].head(10).copy()
        sample["Issue"] = "Missing target crop label (excluded)"
        invalid_records_frames.append(sample)
    df = df.loc[~target_missing_mask].copy()
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()

    # 3. Convert numerical columns and identify non-numeric entries
    non_numeric_counts: Dict[str, int] = {}
    for col in FEATURE_COLUMNS:
        orig_missing = _is_missing_string_mask(df[col])
        coerced = pd.to_numeric(df[col], errors="coerce")
        non_num_mask = (~orig_missing) & coerced.isna()
        non_num_count = int(non_num_mask.sum())
        non_numeric_counts[col] = non_num_count
        if non_num_count > 0:
            sample = df.loc[non_num_mask].head(5).copy()
            sample["Issue"] = f"Non-numeric value in '{col}' (coerced to NaN)"
            invalid_records_frames.append(sample)
        df[col] = coerced.astype(float)

    # 4. Exact duplicate detection & removal
    duplicates_detected = int(df.duplicated().sum())
    duplicates_removed = 0
    if config.remove_exact_duplicates and duplicates_detected > 0:
        df = df.drop_duplicates(keep="first").reset_index(drop=True)
        duplicates_removed = duplicates_detected
    else:
        df = df.reset_index(drop=True)

    # 5. Detect physically impossible & suspicious measurements
    impossible_counts: Dict[str, int] = {}
    suspicious_counts: Dict[str, int] = {}
    impossible_row_mask = pd.Series(False, index=df.index)
    impossible_cells_coerced = 0

    for col in FEATURE_COLUMNS:
        rule = FEATURE_DOMAIN_RULES[col]
        vals = df[col]
        imp_mask = vals.notna() & ((vals < rule.hard_min) | (vals > rule.hard_max))
        susp_mask = vals.notna() & (
            ((vals >= rule.hard_min) & (vals < rule.suspicious_min))
            | ((vals > rule.suspicious_max) & (vals <= rule.hard_max))
        )
        impossible_counts[col] = int(imp_mask.sum())
        suspicious_counts[col] = int(susp_mask.sum())

        if impossible_counts[col] > 0:
            sample = df.loc[imp_mask].head(5).copy()
            sample["Issue"] = (
                f"Physically impossible '{col}' outside [{rule.hard_min}, {rule.hard_max}]"
            )
            invalid_records_frames.append(sample)
            impossible_row_mask = impossible_row_mask | imp_mask
            if config.impossible_value_action == "coerce_to_nan":
                df.loc[imp_mask, col] = np.nan
                impossible_cells_coerced += int(imp_mask.sum())

    impossible_rows_removed = 0
    if config.impossible_value_action == "drop_row" and impossible_row_mask.any():
        impossible_rows_removed = int(impossible_row_mask.sum())
        df = df.loc[~impossible_row_mask].reset_index(drop=True)

    # 6. Drop rows where ALL 7 features are missing (no signal for prediction)
    all_missing_mask = df[FEATURE_COLUMNS].isna().all(axis=1)
    all_missing_removed = 0
    if config.drop_all_missing_feature_rows and all_missing_mask.any():
        all_missing_removed = int(all_missing_mask.sum())
        df = df.loc[~all_missing_mask].reset_index(drop=True)

    # 7. Remaining feature NaNs will be imputed inside sklearn Pipeline (fit on train only)
    deferred_nans: Dict[str, int] = {
        col: int(df[col].isna().sum()) for col in FEATURE_COLUMNS
    }
    total_deferred_nans = int(sum(deferred_nans.values()))

    # 8. Outlier analysis summary on cleaned numeric distributions
    outlier_summary = compute_outlier_summary(df)

    # 9. Document all cleaning decisions transparently
    decisions: List[Dict[str, str]] = [
        {
            "Step": "Target Label Handling",
            "Action": f"Excluded {missing_target_removed} row(s) with missing crop label.",
            "Rationale": (
                "Supervised classification requires ground-truth labels. Missing labels are never "
                "guessed or fabricated because doing so would corrupt model training and evaluation."
            ),
        },
        {
            "Step": "Numeric Type Coercion",
            "Action": (
                f"Converted 7 feature columns to float64; flagged {sum(non_numeric_counts.values())} "
                "non-numeric cell(s) as NaN."
            ),
            "Rationale": (
                "Corrupted text tokens inside numeric columns cannot be fed directly to ML estimators; "
                "coercing to NaN preserves the rest of the record for train-only imputation."
            ),
        },
        {
            "Step": "Duplicate Removal",
            "Action": (
                f"Detected {duplicates_detected} exact duplicate row(s); removed {duplicates_removed}."
                if config.remove_exact_duplicates
                else f"Detected {duplicates_detected} exact duplicate row(s); retained per user setting."
            ),
            "Rationale": (
                "Exact duplicate rows can appear in both train and test splits, artificially inflating "
                "validation accuracy and biasing tree splits."
            ),
        },
        {
            "Step": "Impossible Physical Measurements",
            "Action": (
                f"Identified {sum(impossible_counts.values())} impossible cell(s); "
                + (
                    f"coerced {impossible_cells_coerced} cell(s) to NaN."
                    if config.impossible_value_action == "coerce_to_nan"
                    else f"dropped {impossible_rows_removed} row(s)."
                )
            ),
            "Rationale": (
                "Values such as pH < 0 or > 14, humidity > 100% or < 0%, or negative rainfall/nutrients "
                "violate physical laws and reflect sensor or data-entry errors."
            ),
        },
        {
            "Step": "Statistical Outliers (IQR & Suspicious Ranges)",
            "Action": (
                f"Retained valid extreme values across features "
                f"(flagged {sum(suspicious_counts.values())} suspicious cell(s) for review)."
            ),
            "Rationale": (
                "In agronomy, crops naturally occupy distinct ecological niches (e.g., grapes/apples tolerate "
                "much higher potassium; rice/coconut grow in high rainfall). Blindly removing IQR outliers "
                "would discard valid crop signatures."
            ),
        },
        {
            "Step": "Leak-Free Missing Value Imputation",
            "Action": (
                f"Deferred {total_deferred_nans} missing feature cell(s) to Scikit-learn Pipeline "
                "(SimpleImputer with median, fitted ONLY on training split)."
            ),
            "Rationale": (
                "Computing global medians across the full dataset before train/test splitting leaks test-set "
                "distribution statistics into training. Median imputation is robust to skewed agricultural features."
            ),
        },
    ]

    invalid_sample_df = (
        pd.concat(invalid_records_frames, ignore_index=True).head(30)
        if invalid_records_frames
        else pd.DataFrame()
    )

    cleaned_rows = len(df)
    report = CleaningReport(
        original_rows=original_rows,
        cleaned_rows=cleaned_rows,
        rows_removed_total=original_rows - cleaned_rows,
        missing_values_per_column_before=missing_before,
        missing_target_rows_removed=missing_target_removed,
        all_missing_feature_rows_removed=all_missing_removed,
        duplicates_detected=duplicates_detected,
        duplicates_removed=duplicates_removed,
        non_numeric_cells_detected=non_numeric_counts,
        impossible_cells_detected=impossible_counts,
        impossible_rows_removed=impossible_rows_removed,
        impossible_cells_coerced_to_nan=impossible_cells_coerced,
        suspicious_cells_flagged=suspicious_counts,
        feature_nans_deferred_to_pipeline_imputer=deferred_nans,
        total_feature_nans_for_imputation=total_deferred_nans,
        outlier_summary=outlier_summary,
        cleaning_decisions=decisions,
        invalid_sample_records=invalid_sample_df,
    )

    return df, report
