"""Tests for data cleaning pipeline, duplicate removal, and outlier preservation."""

import numpy as np
import pandas as pd

from src.data_cleaning import CleaningConfig, clean_dataset
from src.data_loader import audit_dataset


def test_cleaning_excludes_missing_labels_and_removes_duplicates():
    raw = pd.DataFrame(
        {
            "N": [90, 90, 40, 20, "oops"],
            "P": [42, 42, 60, 30, 50],
            "K": [43, 43, 20, 20, 45],
            "temperature": [21.0, 21.0, 26.0, 29.0, 24.0],
            "humidity": [82.0, 82.0, 60.0, 115.0, 70.0],  # 115 is physically impossible
            "ph": [6.5, 6.5, 6.2, 6.8, 7.0],
            "rainfall": [210.0, 210.0, 80.0, 90.0, 140.0],
            "label": ["rice", "rice", "maize", None, "rice"],
        }
    )
    std_df, _ = audit_dataset(raw)
    cleaned_df, report = clean_dataset(std_df, CleaningConfig())

    assert report.original_rows == 5
    assert report.missing_target_rows_removed == 1
    assert report.duplicates_detected == 1
    assert report.duplicates_removed == 1
    assert report.cleaned_rows == 3  # 5 - 1 missing label - 1 duplicate
    assert report.non_numeric_cells_detected["N"] == 1
    assert np.isnan(cleaned_df.loc[cleaned_df["label"] == "rice", "N"].iloc[-1])


def test_cleaning_coerces_impossible_values_and_preserves_valid_outliers():
    # Build 20 normal rows + 1 extreme but physically valid K value (210) + 1 impossible pH (-2)
    rows = []
    for i in range(20):
        rows.append([50 + i % 5, 40, 40, 25.0, 70.0, 6.5, 120.0, "maize" if i % 2 == 0 else "rice"])
    rows.append([30, 130, 210, 22.0, 82.0, 6.1, 70.0, "grapes"])   # valid high K outlier
    rows.append([45, 50, 45, 24.0, 75.0, -2.0, 100.0, "maize"])     # impossible pH = -2.0
    raw = pd.DataFrame(rows, columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"])

    std_df, _ = audit_dataset(raw)
    cleaned_df, report = clean_dataset(std_df, CleaningConfig(remove_exact_duplicates=False))

    assert "grapes" in cleaned_df["label"].values  # Statistical outlier preserved
    assert report.impossible_cells_detected["ph"] == 1
    assert report.impossible_cells_coerced_to_nan == 1
    assert cleaned_df["ph"].isna().sum() == 1
