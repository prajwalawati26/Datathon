"""Tests for crop recommendation input validation, persisted bundle inference, top-3 scoring, and exports."""

from pathlib import Path

from src.auto_recommender import recommend_baseline_automatically, recommend_batch_automatically
from src.data_cleaning import CleaningConfig, clean_dataset
from src.data_loader import audit_dataset
from src.ml_pipeline import load_saved_bundle, save_training_bundle, train_and_evaluate_models
from src.recommender import get_bundle_medians, plot_user_vs_crop_profile, recommend_crop, validate_user_inputs
from src.reporting import generate_prediction_csv, generate_prediction_markdown
from tests.test_ml_pipeline import _make_separable_crop_fixture


def test_validate_user_inputs_rejects_impossible_bounds_and_empty_inputs():
    ok, _, errors, _ = validate_user_inputs(
        {"N": -10, "P": 40, "K": 40, "temperature": 25, "humidity": 120, "ph": 15.5, "rainfall": 100}
    )
    assert not ok
    assert len(errors) == 3  # N < 0, humidity > 100, ph > 14

    ok_empty, _, errors_empty, _ = validate_user_inputs(
        {"N": None, "P": "", "K": 40, "temperature": 25, "humidity": 70, "ph": 6.5, "rainfall": 100}
    )
    assert not ok_empty
    assert len(errors_empty) == 2


def test_recommend_crop_returns_top3_and_nutrient_comparison():
    raw_df = _make_separable_crop_fixture()
    std_df, _ = audit_dataset(raw_df)
    cleaned_df, _ = clean_dataset(std_df, CleaningConfig())
    bundle = train_and_evaluate_models(cleaned_df)

    res = recommend_crop(
        bundle,
        {"N": 86, "P": 44, "K": 41, "temperature": 23.0, "humidity": 83.0, "ph": 6.4, "rainfall": 225.0},
    )
    assert res.is_valid
    assert res.predicted_crop == "rice"
    assert len(res.top_suggestions) == 3
    assert len(res.nutrient_comparison) == 7

    csv_bytes = generate_prediction_csv(res)
    md_text = generate_prediction_markdown(res, farmer_name="Ramesh", plot_name="North Plot")
    assert b"rice" in csv_bytes
    assert "Ramesh" in md_text
    assert "Agronomic Validation Disclaimer" in md_text


def test_recommend_crop_works_from_persisted_joblib_bundle(tmp_path):
    raw_df = _make_separable_crop_fixture()
    std_df, _ = audit_dataset(raw_df)
    cleaned_df, _ = clean_dataset(std_df, CleaningConfig())
    bundle = train_and_evaluate_models(cleaned_df)

    saved_path = save_training_bundle(bundle, output_dir=str(tmp_path))
    loaded_dict = load_saved_bundle(saved_path)

    medians = get_bundle_medians(loaded_dict)
    assert set(medians.keys()) == {"N", "P", "K", "temperature", "humidity", "ph", "rainfall"}

    res = recommend_crop(
        loaded_dict,
        {"N": 86, "P": 44, "K": 41, "temperature": 23.0, "humidity": 83.0, "ph": 6.4, "rainfall": 225.0},
    )
    assert res.is_valid
    assert res.predicted_crop == "rice"
    assert len(res.nutrient_comparison) == 7
    assert plot_user_vs_crop_profile(loaded_dict, res) is not None

    # Verify legacy bundle without feature_stats also predicts cleanly without crashing
    legacy_dict = {k: v for k, v in loaded_dict.items() if k != "feature_stats"}
    res_legacy = recommend_crop(
        legacy_dict,
        {"N": 86, "P": 44, "K": 41, "temperature": 23.0, "humidity": 83.0, "ph": 6.4, "rainfall": 225.0},
    )
    assert res_legacy.is_valid
    assert res_legacy.predicted_crop == "rice"
    assert plot_user_vs_crop_profile(legacy_dict, res_legacy) is None

    # Also verify existing workspace bundle (if present) loads and predicts automatically
    existing_model = Path("models/agroguide_model_bundle.joblib")
    if existing_model.is_file():
        existing_bundle = load_saved_bundle(str(existing_model))
        ex_medians = get_bundle_medians(existing_bundle)
        ex_res = recommend_crop(existing_bundle, ex_medians)
        assert ex_res.is_valid
        assert ex_res.predicted_crop in existing_bundle["class_names"]

        auto_base = recommend_baseline_automatically(existing_bundle)
        assert auto_base.is_valid
        assert len(auto_base.top_suggestions) == 3

        # Automatic batch prediction on unlabeled field DataFrame (row 0 & row 5 have NaN/impossible pH and are skipped cleanly)
        field_df = _make_separable_crop_fixture(n_per_class=4).drop(columns=["label"])
        field_df.loc[0, "ph"] = 99.0  # impossible pH should be skipped, not crash
        batch_res = recommend_batch_automatically(existing_bundle, field_df)
        assert batch_res.is_valid
        assert batch_res.valid_rows == len(field_df) - 2
        assert batch_res.skipped_invalid_rows == 2
        assert "Recommended_Crop_Rank1" in batch_res.predictions_df.columns
        assert not batch_res.summary_df.empty
