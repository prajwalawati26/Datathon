"""Tests for AgroGuide enhancements: Why This Crop, Crop Comparison, Soil Health, Smart PDF Report, and AI Assistant."""

import py_compile
from pathlib import Path

from src.data_cleaning import CleaningConfig, clean_dataset
from src.data_loader import audit_dataset
from src.enhancements import (
    _get_model_importance_table,
    answer_agroguide_question,
    extract_top3_historical_profiles,
)
from src.explainability import compute_feature_importance
from src.ml_pipeline import load_saved_bundle, save_training_bundle, train_and_evaluate_models
from src.pdf_report import generate_smart_pdf_report
from src.recommender import recommend_crop
from tests.test_ml_pipeline import _make_separable_crop_fixture

ROOT = Path(__file__).resolve().parent.parent


def _build_full_test_context(tmp_path):
    raw_df = _make_separable_crop_fixture()
    std_df, audit = audit_dataset(raw_df)
    cleaned_df, cleaning = clean_dataset(std_df, CleaningConfig())
    bundle = train_and_evaluate_models(cleaned_df)
    imp_df = compute_feature_importance(bundle, bundle.best_model_name)
    res = recommend_crop(
        bundle,
        {"N": 86, "P": 44, "K": 41, "temperature": 23.0, "humidity": 83.0, "ph": 6.4, "rainfall": 225.0},
    )
    saved_path = save_training_bundle(bundle, output_dir=str(tmp_path))
    persisted_dict = load_saved_bundle(saved_path)
    return {
        "cleaned_df": cleaned_df,
        "audit_report": audit,
        "cleaning_report": cleaning,
        "training_bundle": bundle,
        "persisted_bundle": persisted_dict,
        "imp_df": imp_df,
        "last_recommendation": res,
        "dataset_name": "synthetic_fixture.csv",
    }


def test_smart_pdf_report_with_full_and_minimal_state(tmp_path):
    ctx = _build_full_test_context(tmp_path)

    full_pdf = generate_smart_pdf_report(
        dataset_name=ctx["dataset_name"],
        metadata={"Source": "Unit Test Fixture", "Region": "Test Region"},
        audit=ctx["audit_report"],
        cleaning=ctx["cleaning_report"],
        bundle=ctx["training_bundle"],
        feature_importance_df=ctx["imp_df"],
        recommendation=ctx["last_recommendation"],
        cleaned_df=ctx["cleaned_df"],
    )
    assert isinstance(full_pdf, bytes)
    assert full_pdf.startswith(b"%PDF-")
    assert len(full_pdf) > 5000

    empty_pdf = generate_smart_pdf_report()
    assert isinstance(empty_pdf, bytes)
    assert empty_pdf.startswith(b"%PDF-")

    persisted_pdf = generate_smart_pdf_report(
        bundle=ctx["persisted_bundle"],
        recommendation=ctx["last_recommendation"],
    )
    assert isinstance(persisted_pdf, bytes)
    assert persisted_pdf.startswith(b"%PDF-")


def test_top3_historical_profiles_live_persisted_and_legacy(tmp_path):
    ctx = _build_full_test_context(tmp_path)
    top3 = [s.crop for s in ctx["last_recommendation"].top_suggestions[:3]]

    summary_live, norm_live = extract_top3_historical_profiles(ctx["training_bundle"], top3)
    assert len(summary_live) == len(top3) * 7
    assert len(norm_live) == len(top3) * 7
    assert {"Crop", "Feature", "Historical Mean", "Historical Median", "Historical IQR (Q1–Q3)"}.issubset(
        summary_live.columns
    )
    assert {"Crop", "Feature", "Normalized Median (%)", "Raw Median", "Unit"}.issubset(norm_live.columns)

    summary_persisted, norm_persisted = extract_top3_historical_profiles(ctx["persisted_bundle"], top3)
    assert len(summary_persisted) == len(top3) * 7
    assert len(norm_persisted) == len(top3) * 7

    legacy_bundle = {k: v for k, v in ctx["persisted_bundle"].items() if k != "feature_stats"}
    summary_legacy, norm_legacy = extract_top3_historical_profiles(legacy_bundle, top3)
    assert summary_legacy.empty
    assert norm_legacy.empty


def test_model_importance_table_ranks_all_features(tmp_path):
    ctx = _build_full_test_context(tmp_path)
    res = ctx["last_recommendation"]

    df_from_cache = _get_model_importance_table(ctx["training_bundle"], res.model_used, ctx["imp_df"])
    assert len(df_from_cache) == 7

    df_from_persisted = _get_model_importance_table(ctx["persisted_bundle"], res.model_used, None)
    assert len(df_from_persisted) == 7
    assert list(df_from_persisted["Rank"]) == list(range(1, 8))
    assert abs(df_from_persisted["Model Importance (%)"].sum() - 100.0) <= 0.5


def test_agroguide_assistant_grounded_responses(tmp_path):
    ctx = _build_full_test_context(tmp_path)

    pred_ans = answer_agroguide_question("Why did the model recommend rice?", ctx)
    assert "Rice" in pred_ans
    assert "does not" in pred_ans.lower() or "not guaranteed" in pred_ans.lower()

    soil_ans = answer_agroguide_question("Explain Nitrogen, Phosphorus, Potassium, and pH", ctx)
    assert "Nitrogen (N)" in soil_ans
    assert "Phosphorus (P)" in soil_ans
    assert "Potassium (K)" in soil_ans
    assert "Soil pH" in soil_ans

    eval_ans = answer_agroguide_question("How did the ML models perform by Macro F1?", ctx)
    assert "Macro F1" in eval_ans
    assert ctx["training_bundle"].best_model_name in eval_ans

    data_ans = answer_agroguide_question("Tell me about dataset quality and limitations", ctx)
    assert "Quality Score" in data_ans
    assert "Important Limitations" in data_ans

    empty_ans = answer_agroguide_question("   ", ctx)
    assert "Please enter a question" in empty_ans


def test_app_py_compiles_and_exposes_smart_pdf_helper():
    app_path = ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    import app

    assert callable(app._build_smart_pdf_bytes)
    pdf_bytes = app._build_smart_pdf_bytes(None, None)
    assert pdf_bytes.startswith(b"%PDF-")
