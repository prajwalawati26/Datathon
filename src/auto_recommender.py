"""Automatic (zero-manual-input) crop recommendation using trained pipelines and batch CSV or baseline profiles."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, FEATURE_DOMAIN_RULES, FEATURE_LABELS
from src.data_loader import map_columns
from src.ml_pipeline import TrainingBundle
from src.recommender import (
    RecommendationResult,
    _extract_inference_context,
    get_bundle_medians,
    recommend_crop,
)
from src.ui_helpers import get_logger

logger = get_logger("agroguide.auto_recommender")


@dataclass
class AutoBatchResult:
    """Results from automatic batch crop recommendation over a DataFrame."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    model_used: str = ""
    total_rows: int = 0
    valid_rows: int = 0
    skipped_invalid_rows: int = 0
    predictions_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    supports_scores: bool = False


def recommend_baseline_automatically(
    bundle: Union[TrainingBundle, Dict[str, Any]],
) -> RecommendationResult:
    """
    Automatically run inference using the learned training-median baseline profile
    extracted directly from the trained model bundle (zero manual input).
    """
    medians = get_bundle_medians(bundle)
    return recommend_crop(bundle, medians, model_name=None, top_k=3)


def recommend_batch_automatically(
    bundle: Union[TrainingBundle, Dict[str, Any]],
    raw_df: pd.DataFrame,
) -> AutoBatchResult:
    """
    Automatically validate and predict top-3 crop recommendations for every valid row
    in a field measurements DataFrame (accepts standard aliases; target 'label' is optional).
    """
    ctx = _extract_inference_context(bundle)
    pipelines = ctx["pipelines"]
    model_used = ctx["best_model_name"]
    if model_used not in pipelines:
        return AutoBatchResult(is_valid=False, errors=[f"Model '{model_used}' not found in bundle."])

    if raw_df is None or len(raw_df) == 0:
        return AutoBatchResult(is_valid=False, errors=["Input dataset contains zero rows."])

    mapping, missing_cols, _, ambiguity_errors = map_columns([str(c) for c in raw_df.columns])
    # Target 'label' is optional for unlabeled field prediction CSVs
    missing_features = [c for c in FEATURE_COLUMNS if c in missing_cols]
    if ambiguity_errors:
        return AutoBatchResult(is_valid=False, errors=ambiguity_errors)
    if missing_features:
        return AutoBatchResult(
            is_valid=False,
            errors=[
                "Missing required soil/climate column(s): "
                + ", ".join(missing_features)
                + ". Expected: N, P, K, temperature, humidity, ph, rainfall."
            ],
        )

    df = raw_df.copy()
    df.columns = [str(c) for c in df.columns]
    df = df.rename(columns=mapping)

    work = df[FEATURE_COLUMNS].copy()
    valid_mask = pd.Series(True, index=work.index)
    for col in FEATURE_COLUMNS:
        coerced = pd.to_numeric(work[col], errors="coerce")
        rule = FEATURE_DOMAIN_RULES[col]
        col_ok = coerced.notna() & np.isfinite(coerced) & (coerced >= rule.hard_min) & (coerced <= rule.hard_max)
        valid_mask = valid_mask & col_ok
        work[col] = coerced

    total_rows = len(work)
    valid_work = work.loc[valid_mask].copy()
    skipped = int(total_rows - len(valid_work))

    if len(valid_work) == 0:
        return AutoBatchResult(
            is_valid=False,
            total_rows=total_rows,
            errors=[
                "All rows contain missing, non-numeric, or physically impossible values in the 7 required features."
            ],
        )

    warnings: List[str] = []
    if skipped > 0:
        warnings.append(
            f"Skipped {skipped} row(s) with missing, non-numeric, or physically out-of-bounds feature values."
        )

    feature_names = list(ctx["feature_names"])
    X_in = valid_work[feature_names]
    pipe = pipelines[model_used]
    label_encoder = ctx["label_encoder"]

    preds_enc = pipe.predict(X_in)
    top1_crops = [str(c) for c in label_encoder.inverse_transform(preds_enc)]

    out_df = valid_work.copy()
    out_df["Recommended_Crop_Rank1"] = top1_crops

    supports_scores = hasattr(pipe, "predict_proba")
    if supports_scores:
        try:
            probs = pipe.predict_proba(X_in)
            clf_classes = pipe.named_steps["classifier"].classes_
            top1_scores: List[float] = []
            rank2_crops: List[str] = []
            rank2_scores: List[float] = []
            rank3_crops: List[str] = []
            rank3_scores: List[float] = []

            for row_probs in probs:
                order = np.argsort(row_probs)[::-1]
                c1 = str(label_encoder.inverse_transform([clf_classes[order[0]]])[0])
                top1_scores.append(round(float(row_probs[order[0]]) * 100.0, 1))
                if len(order) > 1:
                    rank2_crops.append(str(label_encoder.inverse_transform([clf_classes[order[1]]])[0]))
                    rank2_scores.append(round(float(row_probs[order[1]]) * 100.0, 1))
                else:
                    rank2_crops.append("—")
                    rank2_scores.append(0.0)
                if len(order) > 2:
                    rank3_crops.append(str(label_encoder.inverse_transform([clf_classes[order[2]]])[0]))
                    rank3_scores.append(round(float(row_probs[order[2]]) * 100.0, 1))
                else:
                    rank3_crops.append("—")
                    rank3_scores.append(0.0)

            out_df["Rank1_Model_Score (%)"] = top1_scores
            out_df["Rank2_Crop"] = rank2_crops
            out_df["Rank2_Model_Score (%)"] = rank2_scores
            out_df["Rank3_Crop"] = rank3_crops
            out_df["Rank3_Model_Score (%)"] = rank3_scores
        except Exception as exc:
            logger.warning("Batch predict_proba failed for '%s': %s", model_used, exc, exc_info=True)
            supports_scores = False

    summary = out_df["Recommended_Crop_Rank1"].value_counts().reset_index()
    summary.columns = ["Recommended Crop", "Field Records"]
    summary["Share (%)"] = (summary["Field Records"] / len(out_df) * 100.0).round(1)

    return AutoBatchResult(
        is_valid=True,
        warnings=warnings,
        model_used=model_used,
        total_rows=total_rows,
        valid_rows=len(out_df),
        skipped_invalid_rows=skipped,
        predictions_df=out_df.reset_index(drop=True),
        summary_df=summary,
        supports_scores=supports_scores,
    )
