"""End-to-end tests for ML pipeline training, evaluation, explainability, Joblib persistence, and reporting."""

import numpy as np
import pandas as pd

from src.data_cleaning import CleaningConfig, clean_dataset
from src.data_loader import audit_dataset
from src.eda import (
    plot_correlation_heatmap,
    plot_crop_distribution,
    plot_feature_across_crops,
    plot_npk_distribution,
    plot_outlier_analysis,
    plot_ph_distribution,
    plot_rainfall_distribution,
    plot_temp_humidity_distribution,
)
from src.evaluation import build_comparison_table, generate_model_comparison_explanation
from src.explainability import compute_feature_importance
from src.ml_pipeline import load_saved_bundle, save_training_bundle, train_and_evaluate_models
from src.reporting import generate_analysis_report_markdown


def _make_separable_crop_fixture(n_per_class: int = 25) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    specs = {
        "rice": (85, 45, 40, 23, 82, 6.4, 220),
        "chickpea": (40, 68, 80, 19, 17, 7.3, 80),
        "coffee": (100, 28, 30, 25, 58, 6.8, 160),
    }
    rows = []
    for crop, (n, p, k, t, h, ph, r) in specs.items():
        for _ in range(n_per_class):
            rows.append(
                {
                    "N": float(max(0, n + rng.normal(0, 5))),
                    "P": float(max(0, p + rng.normal(0, 4))),
                    "K": float(max(0, k + rng.normal(0, 4))),
                    "temperature": float(t + rng.normal(0, 1.5)),
                    "humidity": float(np.clip(h + rng.normal(0, 3), 5, 99)),
                    "ph": float(np.clip(ph + rng.normal(0, 0.25), 3.5, 9.0)),
                    "rainfall": float(max(5, r + rng.normal(0, 15))),
                    "label": crop,
                }
            )
    df = pd.DataFrame(rows)
    # Inject 2 NaNs to verify leak-free pipeline imputation
    df.loc[0, "N"] = np.nan
    df.loc[5, "ph"] = np.nan
    return df


def test_ml_pipeline_evaluation_explainability_and_joblib(tmp_path):
    raw_df = _make_separable_crop_fixture()
    std_df, audit = audit_dataset(raw_df)
    assert audit.is_valid
    cleaned_df, clean_rep = clean_dataset(std_df, CleaningConfig())

    bundle = train_and_evaluate_models(cleaned_df)
    assert len(bundle.models) == 3
    assert bundle.best_model_name in ("Random Forest Classifier", "Decision Tree Classifier")
    assert bundle.models[bundle.best_model_name].macro_f1 > 0.85

    comp_df = build_comparison_table(bundle)
    assert len(comp_df) == 3
    assert "Macro F1-Score" in comp_df.columns
    explanation = generate_model_comparison_explanation(bundle)
    assert "Macro F1" in explanation

    imp_df = compute_feature_importance(bundle, bundle.best_model_name)
    assert len(imp_df) == 7
    assert "Permutation Macro-F1 Drop" in imp_df.columns

    # Joblib persistence round-trip
    saved_path = save_training_bundle(bundle, output_dir=str(tmp_path))
    loaded = load_saved_bundle(saved_path)
    assert loaded["best_model_name"] == bundle.best_model_name

    # Report generation without external tabulate dependency
    md = generate_analysis_report_markdown(
        dataset_name="fixture.csv",
        metadata={"source": "Test", "uploader": "pytest", "version": "1", "licence": "MIT", "features": "7", "limitations": "Test"},
        audit=audit,
        cleaning=clean_rep,
        bundle=bundle,
        feature_importance_df=imp_df,
    )
    assert "AgroGuide" in md
    assert "Random Forest" in md

    # Verify all 8 EDA functions succeed cleanly
    assert plot_crop_distribution(cleaned_df)[0] is not None
    assert plot_npk_distribution(cleaned_df)[0] is not None
    assert plot_temp_humidity_distribution(cleaned_df)[0] is not None
    assert plot_ph_distribution(cleaned_df)[0] is not None
    assert plot_rainfall_distribution(cleaned_df)[0] is not None
    assert plot_correlation_heatmap(cleaned_df)[0] is not None
    assert plot_feature_across_crops(cleaned_df, "rainfall")[0] is not None
    assert plot_outlier_analysis(cleaned_df)[0] is not None
