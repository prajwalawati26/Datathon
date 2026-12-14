"""Tests for CSV loading, schema mapping, validation, and quality scoring."""

import io
import pandas as pd

from src.data_loader import audit_dataset, map_columns, read_csv_safely


def test_map_columns_handles_variations():
    raw_cols = ["Nitrogen", "phosphorous", "K_ppm", "temp_c", "Relative Humidity", "soil_ph", "rainfall_mm", "crop_label"]
    mapping, missing, extra, errors = map_columns(raw_cols)
    assert missing == []
    assert extra == []
    assert errors == []
    assert set(mapping.values()) == {"N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"}


def test_missing_required_columns_fails_validation():
    df = pd.DataFrame({"N": [40, 50], "P": [30, 35], "label": ["rice", "maize"]})
    std_df, report = audit_dataset(df)
    assert std_df is None
    assert not report.is_valid
    assert len(report.missing_required_columns) == 5
    assert any("Missing required column" in err for err in report.errors)


def test_read_csv_safely_rejects_empty():
    df, err = read_csv_safely(io.BytesIO(b""))
    assert df is None
    assert err is not None


def test_audit_dataset_counts_issues_without_modifying_rows():
    df = pd.DataFrame(
        {
            "N": [90, 90, "bad_text", 20],
            "P": [42, 42, 50, 30],
            "K": [43, 43, 40, 25],
            "temperature": [21.5, 21.5, 24.0, 28.0],
            "humidity": [82.0, 82.0, 120.0, 65.0],  # 120.0 is impossible
            "ph": [6.5, 6.5, 6.8, 16.0],           # 16.0 is impossible
            "rainfall": [202.0, 202.0, 150.0, 80.0],
            "label": ["rice", "rice", "maize", None],
        }
    )
    std_df, report = audit_dataset(df)
    assert report.is_valid
    assert std_df is not None
    assert report.total_rows == 4
    assert report.exact_duplicate_rows == 1
    assert report.missing_target_count == 1
    assert report.non_numeric_by_column["N"] == 1
    assert report.impossible_values_by_column["humidity"] == 1
    assert report.impossible_values_by_column["ph"] == 1
    assert 0.0 <= report.quality_score <= 100.0
