"""Dataset loading, schema mapping, validation, and transparent data-quality assessment."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import (
    COLUMN_ALIASES,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_DOMAIN_RULES,
    TARGET_COLUMN,
)
from src.ui_helpers import get_logger

logger = get_logger("agroguide.data_loader")


def _normalize_col_name(name: str) -> str:
    """Normalize a column header for alias matching."""
    cleaned = str(name).strip().lower()
    cleaned = re.sub(r"[\s\-()/]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


@dataclass
class QualityBreakdownItem:
    """A single transparent component of the Dataset Quality Score."""

    criterion: str
    weight: float
    score: float
    weighted_points: float
    detail: str


@dataclass
class DatasetAuditReport:
    """Complete pre-cleaning validation and quality audit for an uploaded CSV."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    raw_columns: List[str] = field(default_factory=list)
    column_mapping: Dict[str, str] = field(default_factory=dict)
    extra_columns: List[str] = field(default_factory=list)
    missing_required_columns: List[str] = field(default_factory=list)
    total_rows: int = 0
    total_columns: int = 0
    missing_by_column: Dict[str, int] = field(default_factory=dict)
    total_missing_cells: int = 0
    missing_target_count: int = 0
    exact_duplicate_rows: int = 0
    non_numeric_by_column: Dict[str, int] = field(default_factory=dict)
    impossible_values_by_column: Dict[str, int] = field(default_factory=dict)
    suspicious_values_by_column: Dict[str, int] = field(default_factory=dict)
    crop_distribution: pd.DataFrame = field(default_factory=pd.DataFrame)
    dtype_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    quality_score: float = 0.0
    quality_grade: str = "Unavailable"
    quality_breakdown: List[QualityBreakdownItem] = field(default_factory=list)


def map_columns(columns: List[str]) -> Tuple[Dict[str, str], List[str], List[str], List[str]]:
    """
    Map raw CSV column names to canonical expected columns using COLUMN_ALIASES.

    Returns:
        mapping: {raw_col_name: canonical_name}
        missing_canonical: list of canonical columns not found
        extra_cols: raw columns that did not match any expected column
        ambiguity_errors: errors if multiple raw columns map to the same canonical column
    """
    alias_lookup: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        alias_lookup[_normalize_col_name(canonical)] = canonical
        for alias in aliases:
            alias_lookup[_normalize_col_name(alias)] = canonical

    mapping: Dict[str, str] = {}
    canonical_to_raws: Dict[str, List[str]] = {}
    extra_cols: List[str] = []

    for raw_col in columns:
        norm = _normalize_col_name(raw_col)
        if norm in alias_lookup:
            canonical = alias_lookup[norm]
            canonical_to_raws.setdefault(canonical, []).append(raw_col)
            if canonical not in mapping.values():
                mapping[raw_col] = canonical
        else:
            extra_cols.append(raw_col)

    ambiguity_errors: List[str] = []
    for canonical, raws in canonical_to_raws.items():
        if len(raws) > 1:
            ambiguity_errors.append(
                f"Multiple columns map to '{canonical}': {raws}. Please rename or remove duplicate columns."
            )

    missing_canonical = [col for col in EXPECTED_COLUMNS if col not in canonical_to_raws]
    return mapping, missing_canonical, extra_cols, ambiguity_errors


def read_csv_safely(source: Union[str, bytes, BinaryIO]) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read a CSV file or uploaded buffer with encoding fallbacks and clear error reporting."""
    raw_bytes: bytes
    if isinstance(source, str):
        try:
            with open(source, "rb") as f:
                raw_bytes = f.read()
        except OSError as exc:
            return None, f"Unable to read file '{source}': {exc}"
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        try:
            raw_bytes = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
        except Exception as exc:
            return None, f"Unable to read uploaded file stream: {exc}"

    if not raw_bytes or not raw_bytes.strip():
        return None, "The uploaded CSV file is empty."

    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            if df.empty and len(df.columns) == 0:
                return None, "The CSV file contains no columns or rows."
            if len(df) == 0:
                return None, "The CSV file contains headers but zero data rows."
            return df, None
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError:
            return None, "The CSV file contains no parseable data."
        except pd.errors.ParserError as exc:
            return None, f"CSV parsing error: {exc}"
        except Exception as exc:
            logger.warning("Unexpected error reading CSV: %s", exc, exc_info=True)
            return None, f"Unexpected error reading CSV: {exc}"

    return None, f"Failed to decode CSV file using UTF-8 or Latin-1 encodings: {last_error}"


def audit_dataset(raw_df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], DatasetAuditReport]:
    """
    Validate schema, standardize column names, and produce a comprehensive DatasetAuditReport.

    Does NOT alter, impute, drop, or invent any rows or values.
    """
    report = DatasetAuditReport(
        is_valid=False,
        raw_columns=[str(c) for c in raw_df.columns],
        total_rows=int(len(raw_df)),
        total_columns=int(len(raw_df.columns)),
    )

    if raw_df is None or len(raw_df) == 0:
        report.errors.append("Dataset has zero rows.")
        return None, report

    mapping, missing_cols, extra_cols, ambiguity_errors = map_columns([str(c) for c in raw_df.columns])
    report.column_mapping = mapping
    report.missing_required_columns = missing_cols
    report.extra_columns = extra_cols

    if ambiguity_errors:
        report.errors.extend(ambiguity_errors)

    if missing_cols:
        report.errors.append(
            "Missing required column(s): "
            + ", ".join(missing_cols)
            + ". Expected columns: N, P, K, temperature, humidity, ph, rainfall, label."
        )

    if report.errors:
        return None, report

    if extra_cols:
        report.warnings.append(
            f"Unmapped extra column(s) found and excluded from modeling features: {', '.join(extra_cols)}."
        )

    # Rename mapped columns to canonical names; keep a standardized view of canonical columns
    df = raw_df.copy()
    df.columns = [str(c) for c in df.columns]
    df = df.rename(columns=mapping)
    # Preserve extra columns separately if needed, but keep canonical order first
    ordered_cols = EXPECTED_COLUMNS + [c for c in df.columns if c not in EXPECTED_COLUMNS]
    df = df[ordered_cols]

    # Check non-numeric entries and missing values on canonical columns
    n_rows = len(df)
    missing_by_col: Dict[str, int] = {}
    non_numeric_by_col: Dict[str, int] = {}
    impossible_by_col: Dict[str, int] = {}
    suspicious_by_col: Dict[str, int] = {}
    dtype_rows: List[Dict[str, Any]] = []

    for col in EXPECTED_COLUMNS:
        series = df[col]
        # Treat blank strings in object columns as missing
        if series.dtype == object or pd.api.types.is_string_dtype(series):
            stripped = series.astype(str).str.strip()
            is_blank = series.isna() | (stripped == "") | (stripped.str.lower().isin(["nan", "none", "null", "na"]))
            missing_count = int(is_blank.sum())
        else:
            missing_count = int(series.isna().sum())
        missing_by_col[col] = missing_count

        if col in FEATURE_COLUMNS:
            coerced = pd.to_numeric(series, errors="coerce")
            # Non-numeric means originally non-missing, yet failed numeric coercion
            if series.dtype == object or pd.api.types.is_string_dtype(series):
                stripped = series.astype(str).str.strip()
                orig_present = ~(series.isna() | (stripped == "") | (stripped.str.lower().isin(["nan", "none", "null", "na"])))
            else:
                orig_present = ~series.isna()
            non_num_mask = orig_present & coerced.isna()
            non_num_count = int(non_num_mask.sum())
            non_numeric_by_col[col] = non_num_count

            rule = FEATURE_DOMAIN_RULES[col]
            valid_num = coerced.dropna()
            imp_count = int(((valid_num < rule.hard_min) | (valid_num > rule.hard_max)).sum())
            susp_count = int(
                (
                    ((valid_num >= rule.hard_min) & (valid_num < rule.suspicious_min))
                    | ((valid_num > rule.suspicious_max) & (valid_num <= rule.hard_max))
                ).sum()
            )
            impossible_by_col[col] = imp_count
            suspicious_by_col[col] = susp_count

            dtype_rows.append(
                {
                    "Column": col,
                    "Raw Dtype": str(series.dtype),
                    "Expected Type": "Numeric (float/int)",
                    "Missing": missing_count,
                    "Non-Numeric": non_num_count,
                    "Impossible": imp_count,
                    "Suspicious Outliers": susp_count,
                }
            )
        else:
            # Target label column
            non_numeric_by_col[col] = 0
            impossible_by_col[col] = 0
            suspicious_by_col[col] = 0
            dtype_rows.append(
                {
                    "Column": col,
                    "Raw Dtype": str(series.dtype),
                    "Expected Type": "Categorical (crop label)",
                    "Missing": missing_count,
                    "Non-Numeric": 0,
                    "Impossible": 0,
                    "Suspicious Outliers": 0,
                }
            )

    report.missing_by_column = missing_by_col
    report.total_missing_cells = int(sum(missing_by_col.values()))
    report.missing_target_count = int(missing_by_col.get(TARGET_COLUMN, 0))
    report.non_numeric_by_column = non_numeric_by_col
    report.impossible_values_by_column = impossible_by_col
    report.suspicious_values_by_column = suspicious_by_col
    report.dtype_summary = pd.DataFrame(dtype_rows)

    # Exact duplicates across canonical columns
    canonical_df = df[EXPECTED_COLUMNS]
    report.exact_duplicate_rows = int(canonical_df.duplicated().sum())

    # Crop distribution (excluding missing target labels)
    raw_labels = canonical_df[TARGET_COLUMN].copy()
    valid_label_mask = ~(
        raw_labels.isna()
        | (raw_labels.astype(str).str.strip() == "")
        | (raw_labels.astype(str).str.strip().str.lower().isin(["nan", "none", "null", "na"]))
    )
    clean_labels = raw_labels[valid_label_mask].astype(str).str.strip()
    if len(clean_labels) > 0:
        counts = clean_labels.value_counts().reset_index()
        counts.columns = ["Crop", "Count"]
        counts["Percentage (%)"] = (counts["Count"] / len(clean_labels) * 100.0).round(2)
        report.crop_distribution = counts
    else:
        report.errors.append("Target column 'label' contains zero valid non-missing crop labels.")
        return None, report

    if clean_labels.nunique() < 2:
        report.warnings.append(
            f"Only {clean_labels.nunique()} unique crop label found. Multi-class classification requires at least 2 crop classes."
        )

    # Transparent Dataset Quality Score (0 - 100)
    total_expected_cells = max(1, n_rows * len(EXPECTED_COLUMNS))
    total_feature_cells = max(1, n_rows * len(FEATURE_COLUMNS))

    # 1. Schema Completeness (20%): all 8 expected columns present & mapped
    schema_score = 100.0  # Already passed required check
    if extra_cols:
        schema_score = max(85.0, 100.0 - 2.5 * len(extra_cols))

    # 2. Completeness / Missing Values (25%): fraction of non-missing cells
    missing_ratio = report.total_missing_cells / total_expected_cells
    completeness_score = max(0.0, 100.0 * (1.0 - missing_ratio * 2.0))  # 50% missing -> 0

    # 3. Uniqueness / Duplicate Rate (15%): fraction of non-duplicate rows
    dup_ratio = report.exact_duplicate_rows / max(1, n_rows)
    uniqueness_score = max(0.0, 100.0 * (1.0 - dup_ratio * 2.0))

    # 4. Type & Physical Validity (25%): non-numeric + physically impossible values in features
    invalid_feature_cells = sum(non_numeric_by_col.values()) + sum(impossible_by_col.values())
    invalid_ratio = invalid_feature_cells / total_feature_cells
    validity_score = max(0.0, 100.0 * (1.0 - invalid_ratio * 3.0))

    # 5. Target Label Integrity & Class Balance (15%)
    target_present_ratio = (n_rows - report.missing_target_count) / max(1, n_rows)
    if len(report.crop_distribution) >= 2:
        min_count = report.crop_distribution["Count"].min()
        max_count = report.crop_distribution["Count"].max()
        balance_ratio = min_count / max(1, max_count)
        target_score = 100.0 * (0.7 * target_present_ratio + 0.3 * balance_ratio)
    else:
        target_score = 40.0 * target_present_ratio

    breakdown = [
        QualityBreakdownItem(
            criterion="Schema Compliance",
            weight=0.20,
            score=round(schema_score, 1),
            weighted_points=round(schema_score * 0.20, 2),
            detail=(
                "All 8 required columns matched cleanly."
                if not extra_cols
                else f"All 8 required columns matched; {len(extra_cols)} extra unmapped column(s) ignored."
            ),
        ),
        QualityBreakdownItem(
            criterion="Cell Completeness",
            weight=0.25,
            score=round(completeness_score, 1),
            weighted_points=round(completeness_score * 0.25, 2),
            detail=f"{report.total_missing_cells} missing cell(s) out of {total_expected_cells} ({missing_ratio * 100:.2f}%).",
        ),
        QualityBreakdownItem(
            criterion="Row Uniqueness",
            weight=0.15,
            score=round(uniqueness_score, 1),
            weighted_points=round(uniqueness_score * 0.15, 2),
            detail=f"{report.exact_duplicate_rows} exact duplicate row(s) out of {n_rows} ({dup_ratio * 100:.2f}%).",
        ),
        QualityBreakdownItem(
            criterion="Type & Physical Validity",
            weight=0.25,
            score=round(validity_score, 1),
            weighted_points=round(validity_score * 0.25, 2),
            detail=(
                f"{sum(non_numeric_by_col.values())} non-numeric and "
                f"{sum(impossible_by_col.values())} physically impossible feature cell(s)."
            ),
        ),
        QualityBreakdownItem(
            criterion="Target Label Integrity & Balance",
            weight=0.15,
            score=round(target_score, 1),
            weighted_points=round(target_score * 0.15, 2),
            detail=(
                f"{report.missing_target_count} missing label(s); "
                f"{len(report.crop_distribution)} crop classes (min/max count ratio: "
                f"{report.crop_distribution['Count'].min()}/{report.crop_distribution['Count'].max()})."
            ),
        ),
    ]

    total_quality = round(sum(item.weighted_points for item in breakdown), 1)
    if total_quality >= 90:
        grade = "Excellent"
    elif total_quality >= 75:
        grade = "Good"
    elif total_quality >= 55:
        grade = "Fair (Cleaning Recommended)"
    else:
        grade = "Poor (Significant Cleaning Required)"

    report.quality_breakdown = breakdown
    report.quality_score = total_quality
    report.quality_grade = grade
    report.is_valid = True

    return df, report


def get_csv_template_bytes() -> bytes:
    """Return a clean header-only CSV template for users."""
    return (",".join(EXPECTED_COLUMNS) + "\n").encode("utf-8")
