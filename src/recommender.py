"""Crop recommendation inference, strict input validation, and empirical nutrient comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import FEATURE_COLUMNS, FEATURE_DOMAIN_RULES, FEATURE_LABELS, FEATURE_UNITS, THEME_COLORS
from src.ml_pipeline import TrainingBundle
from src.ui_helpers import get_logger

logger = get_logger("agroguide.recommender")


@dataclass
class TopCropSuggestion:
    """Single ranked crop suggestion from model scoring."""

    rank: int
    crop: str
    model_score: float  # Relative classifier score (NOT guaranteed probability of farming success)


@dataclass
class NutrientComparisonRow:
    """Empirical comparison of user input against dataset and predicted-crop training distributions."""

    feature: str
    display_name: str
    user_value: float
    unit: str
    dataset_median: float
    dataset_range: str
    crop_q1_q3: str
    crop_median: float
    empirical_status: str


@dataclass
class RecommendationResult:
    """Complete validated output for a crop recommendation request."""

    is_valid: bool
    validation_errors: List[str] = field(default_factory=list)
    validation_warnings: List[str] = field(default_factory=list)
    model_used: str = ""
    predicted_crop: str = ""
    top_suggestions: List[TopCropSuggestion] = field(default_factory=list)
    supports_scores: bool = False
    inputs: Dict[str, float] = field(default_factory=dict)
    nutrient_comparison: List[NutrientComparisonRow] = field(default_factory=list)


def _extract_inference_context(bundle: Union[TrainingBundle, Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize a live TrainingBundle or a persisted Joblib bundle dict into a unified inference context."""
    if isinstance(bundle, TrainingBundle):
        return {
            "pipelines": {name: res.pipeline for name, res in bundle.models.items()},
            "best_model_name": bundle.best_model_name,
            "feature_names": bundle.feature_names,
            "label_encoder": bundle.label_encoder,
            "X_train": bundle.X_train,
            "y_train": bundle.y_train,
            "feature_stats": None,
        }
    return {
        "pipelines": bundle["pipelines"],
        "best_model_name": bundle["best_model_name"],
        "feature_names": bundle["feature_names"],
        "label_encoder": bundle["label_encoder"],
        "X_train": None,
        "y_train": None,
        "feature_stats": bundle.get("feature_stats"),
    }


def get_bundle_medians(bundle: Union[TrainingBundle, Dict[str, Any]]) -> Dict[str, float]:
    """Return training feature medians from a TrainingBundle, saved stats, or pipeline imputer."""
    ctx = _extract_inference_context(bundle)
    if ctx["X_train"] is not None:
        return {col: round(float(ctx["X_train"][col].median()), 2) for col in FEATURE_COLUMNS}
    stats = ctx.get("feature_stats")
    if isinstance(stats, dict) and "overall" in stats:
        return {col: round(float(stats["overall"][col]["median"]), 2) for col in FEATURE_COLUMNS if col in stats["overall"]}
    best_pipe = ctx["pipelines"].get(ctx["best_model_name"])
    if best_pipe is not None and "imputer" in best_pipe.named_steps:
        imputer_stats = getattr(best_pipe.named_steps["imputer"], "statistics_", None)
        if imputer_stats is not None and len(imputer_stats) == len(ctx["feature_names"]):
            return {col: round(float(val), 2) for col, val in zip(ctx["feature_names"], imputer_stats)}
    return {"N": 50.0, "P": 50.0, "K": 40.0, "temperature": 25.0, "humidity": 70.0, "ph": 6.5, "rainfall": 100.0}


def validate_user_inputs(
    inputs: Dict[str, Any],
    X_train: Optional[pd.DataFrame] = None,
    overall_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> Tuple[bool, Dict[str, float], List[str], List[str]]:
    """
    Validate all 7 soil/climate inputs against numeric finiteness, physical domain bounds,
    and training-set observed ranges (extrapolation check).
    """
    errors: List[str] = []
    warnings: List[str] = []
    cleaned_inputs: Dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        raw_val = inputs.get(col)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"{FEATURE_LABELS[col]} is required.")
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            errors.append(f"{FEATURE_LABELS[col]} must be a valid number.")
            continue

        if not np.isfinite(val):
            errors.append(f"{FEATURE_LABELS[col]} must be a finite number.")
            continue

        rule = FEATURE_DOMAIN_RULES[col]
        if val < rule.hard_min or val > rule.hard_max:
            errors.append(
                f"{FEATURE_LABELS[col]} = {val} is physically outside valid bounds "
                f"[{rule.hard_min}, {rule.hard_max}]. {rule.rationale}"
            )
            continue

        if val < rule.suspicious_min or val > rule.suspicious_max:
            warnings.append(
                f"{FEATURE_LABELS[col]} = {val:.2f} is outside typical agricultural bounds "
                f"[{rule.suspicious_min}, {rule.suspicious_max}]."
            )

        if X_train is not None and col in X_train.columns:
            col_min = float(X_train[col].min())
            col_max = float(X_train[col].max())
            if val < col_min or val > col_max:
                warnings.append(
                    f"{FEATURE_LABELS[col]} = {val:.2f} is outside the training dataset's observed range "
                    f"[{col_min:.2f}, {col_max:.2f}]; prediction involves out-of-distribution extrapolation."
                )
        elif overall_stats is not None and col in overall_stats:
            col_min = float(overall_stats[col]["min"])
            col_max = float(overall_stats[col]["max"])
            if val < col_min or val > col_max:
                warnings.append(
                    f"{FEATURE_LABELS[col]} = {val:.2f} is outside the training dataset's observed range "
                    f"[{col_min:.2f}, {col_max:.2f}]; prediction involves out-of-distribution extrapolation."
                )

        cleaned_inputs[col] = val

    return len(errors) == 0, cleaned_inputs, errors, warnings


def recommend_crop(
    bundle: Union[TrainingBundle, Dict[str, Any]],
    inputs: Dict[str, Any],
    model_name: Optional[str] = None,
    top_k: int = 3,
) -> RecommendationResult:
    """Run validated inference using the trained Scikit-learn Pipeline (live or loaded from Joblib)."""
    ctx = _extract_inference_context(bundle)
    pipelines = ctx["pipelines"]
    chosen_model = model_name or ctx["best_model_name"]
    if chosen_model not in pipelines:
        return RecommendationResult(
            is_valid=False,
            validation_errors=[f"Selected model '{chosen_model}' is not available."],
        )

    stats = ctx.get("feature_stats") or {}
    overall_stats = stats.get("overall") if isinstance(stats, dict) else None
    is_ok, clean_vals, errors, warnings = validate_user_inputs(
        inputs,
        X_train=ctx["X_train"],
        overall_stats=overall_stats,
    )
    if not is_ok:
        return RecommendationResult(
            is_valid=False,
            validation_errors=errors,
            validation_warnings=warnings,
        )

    feature_names = list(ctx["feature_names"])
    input_df = pd.DataFrame([clean_vals])[feature_names]
    pipe = pipelines[chosen_model]
    label_encoder = ctx["label_encoder"]

    pred_encoded = pipe.predict(input_df)[0]
    predicted_crop = str(label_encoder.inverse_transform([pred_encoded])[0])

    top_suggestions: List[TopCropSuggestion] = []
    supports_scores = hasattr(pipe, "predict_proba")
    if supports_scores:
        try:
            probs = pipe.predict_proba(input_df)[0]
            clf_classes = pipe.named_steps["classifier"].classes_
            ranked_idx = np.argsort(probs)[::-1][: min(top_k, len(probs))]
            for rank, idx in enumerate(ranked_idx, start=1):
                encoded_label = clf_classes[idx]
                crop_name = str(label_encoder.inverse_transform([encoded_label])[0])
                top_suggestions.append(
                    TopCropSuggestion(rank=rank, crop=crop_name, model_score=float(probs[idx]))
                )
        except Exception as exc:
            logger.warning("predict_proba failed for model '%s': %s", chosen_model, exc, exc_info=True)
            supports_scores = False

    if not top_suggestions:
        top_suggestions = [TopCropSuggestion(rank=1, crop=predicted_crop, model_score=1.0)]

    comparison_rows: List[NutrientComparisonRow] = []
    if ctx["X_train"] is not None and ctx["y_train"] is not None:
        train_with_label = ctx["X_train"].copy()
        train_with_label["_crop"] = label_encoder.inverse_transform(ctx["y_train"])
        crop_rows = train_with_label.loc[train_with_label["_crop"] == predicted_crop]

        for col in FEATURE_COLUMNS:
            u_val = clean_vals[col]
            ds_col = ctx["X_train"][col].dropna()
            c_col = crop_rows[col].dropna() if len(crop_rows) > 0 else ds_col

            q1 = float(c_col.quantile(0.25))
            q3 = float(c_col.quantile(0.75))
            c_med = float(c_col.median())
            c_min = float(c_col.min())
            c_max = float(c_col.max())

            if q1 <= u_val <= q3:
                status = f"Within {predicted_crop} training IQR"
            elif c_min <= u_val <= c_max:
                status = (
                    f"Below {predicted_crop} IQR (within training range)"
                    if u_val < q1
                    else f"Above {predicted_crop} IQR (within training range)"
                )
            else:
                status = (
                    f"Below {predicted_crop} training min ({c_min:.1f})"
                    if u_val < c_min
                    else f"Above {predicted_crop} training max ({c_max:.1f})"
                )

            comparison_rows.append(
                NutrientComparisonRow(
                    feature=col,
                    display_name=FEATURE_LABELS[col],
                    user_value=round(u_val, 2),
                    unit=FEATURE_UNITS[col],
                    dataset_median=round(float(ds_col.median()), 2),
                    dataset_range=f"{ds_col.min():.1f} – {ds_col.max():.1f}",
                    crop_q1_q3=f"{q1:.1f} – {q3:.1f}",
                    crop_median=round(c_med, 2),
                    empirical_status=status,
                )
            )
    elif overall_stats and isinstance(stats.get("per_crop"), dict) and predicted_crop in stats["per_crop"]:
        crop_stats = stats["per_crop"][predicted_crop]
        for col in FEATURE_COLUMNS:
            u_val = clean_vals[col]
            cs = crop_stats[col]
            ds = overall_stats[col]
            q1, q3, c_med, c_min, c_max = cs["q1"], cs["q3"], cs["median"], cs["min"], cs["max"]
            if q1 <= u_val <= q3:
                status = f"Within {predicted_crop} training IQR"
            elif c_min <= u_val <= c_max:
                status = f"Below {predicted_crop} IQR (within training range)" if u_val < q1 else f"Above {predicted_crop} IQR (within training range)"
            else:
                status = f"Below {predicted_crop} training min ({c_min:.1f})" if u_val < c_min else f"Above {predicted_crop} training max ({c_max:.1f})"
            comparison_rows.append(
                NutrientComparisonRow(
                    feature=col,
                    display_name=FEATURE_LABELS[col],
                    user_value=round(u_val, 2),
                    unit=FEATURE_UNITS[col],
                    dataset_median=round(float(ds["median"]), 2),
                    dataset_range=f"{ds['min']:.1f} – {ds['max']:.1f}",
                    crop_q1_q3=f"{q1:.1f} – {q3:.1f}",
                    crop_median=round(float(c_med), 2),
                    empirical_status=status,
                )
            )

    return RecommendationResult(
        is_valid=True,
        validation_errors=[],
        validation_warnings=warnings,
        model_used=chosen_model,
        predicted_crop=predicted_crop,
        top_suggestions=top_suggestions,
        supports_scores=supports_scores,
        inputs=clean_vals,
        nutrient_comparison=comparison_rows,
    )


def plot_top_suggestions(result: RecommendationResult) -> go.Figure:
    """Bar chart of the top-3 model-scored crop categories."""
    crops = [s.crop for s in result.top_suggestions][::-1]
    scores = [s.model_score * 100.0 for s in result.top_suggestions][::-1]
    colors = ["#95D5B2", "#40916C", "#1B4332"][-len(crops) :]

    fig = go.Figure(
        data=go.Bar(
            x=scores,
            y=crops,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in scores],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Top {len(crops)} Model-Scored Crop Categories ({result.model_used})",
            font=dict(size=16, color=THEME_COLORS["dark_green"]),
        ),
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        xaxis=dict(title="Relative Classifier Score (%) — Not a Success Probability", range=[0, 112]),
        yaxis=dict(title="Crop Category"),
        height=310,
        margin=dict(l=60, r=50, t=55, b=50),
    )
    return fig


def plot_user_vs_crop_profile(
    bundle: Union[TrainingBundle, Dict[str, Any]],
    result: RecommendationResult,
) -> Optional[go.Figure]:
    """
    Compare the user's normalized measurements against the predicted crop's
    empirical training IQR (Q1–Q3) and median (normalized by overall training min-max).
    Returns None gracefully if an older persisted bundle lacks training distribution stats.
    """
    ctx = _extract_inference_context(bundle)
    labels: List[str] = []
    user_norm: List[float] = []
    crop_med_norm: List[float] = []
    crop_q1_norm: List[float] = []
    crop_q3_norm: List[float] = []
    hover_user: List[str] = []
    hover_med: List[str] = []

    if ctx["X_train"] is not None and ctx["y_train"] is not None:
        train_df = ctx["X_train"].copy()
        train_df["_crop"] = ctx["label_encoder"].inverse_transform(ctx["y_train"])
        crop_df = train_df.loc[train_df["_crop"] == result.predicted_crop]
        for col in FEATURE_COLUMNS:
            col_min = float(train_df[col].min())
            col_max = float(train_df[col].max())
            span = col_max - col_min if col_max > col_min else 1.0
            u_v = result.inputs[col]
            c_col = crop_df[col].dropna() if len(crop_df) > 0 else train_df[col].dropna()
            c_med = float(c_col.median())
            c_q1 = float(c_col.quantile(0.25))
            c_q3 = float(c_col.quantile(0.75))
            labels.append(FEATURE_LABELS[col])
            user_norm.append((u_v - col_min) / span * 100.0)
            crop_med_norm.append((c_med - col_min) / span * 100.0)
            crop_q1_norm.append((c_q1 - col_min) / span * 100.0)
            crop_q3_norm.append((c_q3 - col_min) / span * 100.0)
            hover_user.append(f"{u_v:.2f} {FEATURE_UNITS[col]}")
            hover_med.append(f"{c_med:.2f} (IQR {c_q1:.1f}–{c_q3:.1f})")
    else:
        stats = ctx.get("feature_stats") or {}
        overall = stats.get("overall", {})
        per_crop = stats.get("per_crop", {})
        if not overall or result.predicted_crop not in per_crop:
            return None
        c_stats = per_crop[result.predicted_crop]
        for col in FEATURE_COLUMNS:
            col_min = float(overall[col]["min"])
            col_max = float(overall[col]["max"])
            span = col_max - col_min if col_max > col_min else 1.0
            u_v = result.inputs[col]
            c_med = float(c_stats[col]["median"])
            c_q1 = float(c_stats[col]["q1"])
            c_q3 = float(c_stats[col]["q3"])
            labels.append(FEATURE_LABELS[col])
            user_norm.append((u_v - col_min) / span * 100.0)
            crop_med_norm.append((c_med - col_min) / span * 100.0)
            crop_q1_norm.append((c_q1 - col_min) / span * 100.0)
            crop_q3_norm.append((c_q3 - col_min) / span * 100.0)
            hover_user.append(f"{u_v:.2f} {FEATURE_UNITS[col]}")
            hover_med.append(f"{c_med:.2f} (IQR {c_q1:.1f}–{c_q3:.1f})")

    fig = go.Figure()
    # IQR band represented via error bars around midpoint or markers
    iqr_mid = [(q1 + q3) / 2.0 for q1, q3 in zip(crop_q1_norm, crop_q3_norm)]
    iqr_half = [(q3 - q1) / 2.0 for q1, q3 in zip(crop_q1_norm, crop_q3_norm)]

    fig.add_trace(
        go.Bar(
            name=f"{result.predicted_crop} Training IQR (Q1–Q3)",
            x=labels,
            y=[q3 - q1 for q1, q3 in zip(crop_q1_norm, crop_q3_norm)],
            base=crop_q1_norm,
            marker_color="rgba(82, 183, 136, 0.35)",
            marker_line=dict(color="#2D6A4F", width=1.5),
            hovertext=hover_med,
            hovertemplate="%{x}<br>Crop Median & IQR: %{hovertext}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name=f"{result.predicted_crop} Training Median",
            x=labels,
            y=crop_med_norm,
            mode="markers",
            marker=dict(color="#1B4332", size=10, symbol="diamond"),
            hovertext=hover_med,
            hovertemplate="%{x}<br>Crop Median: %{hovertext}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Your Input Values",
            x=labels,
            y=user_norm,
            mode="markers+lines",
            marker=dict(color="#D97706", size=11, symbol="circle"),
            line=dict(color="#D97706", width=2, dash="dot"),
            hovertext=hover_user,
            hovertemplate="%{x}<br>Your Input: %{hovertext}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Soil & Climate Profile: Your Input vs. '{result.predicted_crop}' Training Distribution",
            font=dict(size=16, color=THEME_COLORS["dark_green"]),
        ),
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        xaxis=dict(title="Measurement", tickangle=-20),
        yaxis=dict(title="Position Within Overall Training Range (%)", range=[-10, 115]),
        barmode="overlay",
        height=420,
        margin=dict(l=55, r=30, t=65, b=70),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
