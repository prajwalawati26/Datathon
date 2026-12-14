"""Machine learning training pipelines, stratified splitting, cross-validation, and Joblib persistence."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import CV_FOLDS, FEATURE_COLUMNS, MODEL_ARTIFACTS_DIR, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE
from src.ui_helpers import get_logger

logger = get_logger("agroguide.ml_pipeline")


@dataclass
class ModelResult:
    """Evaluation metrics, artifacts, and diagnostics for a single trained pipeline."""

    name: str
    pipeline: Pipeline
    train_accuracy: float
    test_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    cv_macro_f1_mean: Optional[float]
    cv_macro_f1_std: Optional[float]
    train_time_sec: float
    y_test_pred: np.ndarray
    confusion_mat: np.ndarray
    classification_rep_df: pd.DataFrame


@dataclass
class TrainingBundle:
    """Complete ML experiment bundle containing splits, encoder, all models, and best selection."""

    feature_names: List[str]
    class_names: List[str]
    label_encoder: LabelEncoder
    models: Dict[str, ModelResult]
    best_model_name: str
    selection_rationale: str
    split_info: Dict[str, Any]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    warnings: List[str] = field(default_factory=list)


def build_model_pipelines(
    random_state: int = RANDOM_STATE,
    dt_max_depth: Optional[int] = None,
    rf_n_estimators: int = 200,
    rf_max_depth: Optional[int] = None,
) -> Dict[str, Pipeline]:
    """Create leak-free Scikit-learn Pipelines for the 3 required classifiers."""
    return {
        "Dummy Classifier (Baseline)": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", DummyClassifier(strategy="most_frequent", random_state=random_state)),
            ]
        ),
        "Decision Tree Classifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=dt_max_depth,
                        min_samples_leaf=2,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest Classifier": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=rf_n_estimators,
                        max_depth=rf_max_depth,
                        min_samples_leaf=1,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate_models(
    cleaned_df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    dt_max_depth: Optional[int] = None,
    rf_n_estimators: int = 200,
    rf_max_depth: Optional[int] = None,
) -> TrainingBundle:
    """
    Split cleaned data, fit preprocessing & models strictly on training data,
    and evaluate on held-out test data.
    """
    warnings: List[str] = []

    if len(cleaned_df) < 15:
        raise ValueError(
            f"At least 15 cleaned records are required for train/test splitting and evaluation (got {len(cleaned_df)})."
        )

    X = cleaned_df[FEATURE_COLUMNS].copy()
    y_raw = cleaned_df[TARGET_COLUMN].astype(str).str.strip().to_numpy(dtype=object)

    unique_classes, class_counts = np.unique(y_raw, return_counts=True)
    if len(unique_classes) < 2:
        raise ValueError(
            f"At least 2 distinct crop classes are required for classification (found {len(unique_classes)})."
        )

    min_class_count = int(class_counts.min())
    use_stratify = min_class_count >= 2
    if not use_stratify:
        warnings.append(
            f"At least one crop class has fewer than 2 samples (min count = {min_class_count}). "
            "Falling back to non-stratified train/test split."
        )

    # Ensure test set has enough rows to cover classes when stratified
    effective_test_size = test_size
    if use_stratify and int(np.floor(len(cleaned_df) * test_size)) < len(unique_classes):
        effective_test_size = max(test_size, min(0.4, (len(unique_classes) + 1) / len(cleaned_df)))
        warnings.append(
            f"Adjusted test split ratio to {effective_test_size:.2f} so every crop class can appear in the test set."
        )

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X,
        y_raw,
        test_size=effective_test_size,
        random_state=random_state,
        stratify=y_raw if use_stratify else None,
    )

    # Fit LabelEncoder strictly on training labels (handle rare unseen test label safely if non-stratified)
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train_raw)

    unseen_test = set(y_test_raw) - set(label_encoder.classes_)
    if unseen_test:
        # Filter unseen test rows so evaluation reflects classes present in training
        keep_mask = np.isin(y_test_raw, label_encoder.classes_)
        X_test_raw = X_test_raw.loc[keep_mask].copy()
        y_test_raw = y_test_raw[keep_mask]
        warnings.append(
            f"Excluded {int((~keep_mask).sum())} test record(s) whose crop labels ({sorted(unseen_test)}) "
            "did not appear in the training split."
        )

    y_train = label_encoder.transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)
    class_names = [str(c) for c in label_encoder.classes_]
    all_label_ids = np.arange(len(class_names))

    # Determine safe number of CV folds based on smallest class count in training split
    _, train_counts = np.unique(y_train, return_counts=True)
    max_possible_folds = int(train_counts.min())
    cv_folds = min(CV_FOLDS, max_possible_folds) if max_possible_folds >= 2 else 0
    if cv_folds < CV_FOLDS:
        warnings.append(
            f"Using {cv_folds}-fold Stratified CV (instead of {CV_FOLDS}) due to minimum training class size ({max_possible_folds})."
            if cv_folds >= 2
            else "Skipped K-fold cross-validation because at least one class has <2 training samples."
        )

    pipelines = build_model_pipelines(
        random_state=random_state,
        dt_max_depth=dt_max_depth,
        rf_n_estimators=rf_n_estimators,
        rf_max_depth=rf_max_depth,
    )

    results: Dict[str, ModelResult] = {}
    for model_name, pipe in pipelines.items():
        t0 = time.perf_counter()
        pipe.fit(X_train_raw, y_train)
        train_time = time.perf_counter() - t0

        y_train_pred = pipe.predict(X_train_raw)
        y_test_pred = pipe.predict(X_test_raw)

        train_acc = float(accuracy_score(y_train, y_train_pred))
        test_acc = float(accuracy_score(y_test, y_test_pred))
        macro_prec = float(precision_score(y_test, y_test_pred, average="macro", zero_division=0))
        macro_rec = float(recall_score(y_test, y_test_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0))

        cv_mean: Optional[float] = None
        cv_std: Optional[float] = None
        if cv_folds >= 2:
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            cv_scores = cross_val_score(pipe, X_train_raw, y_train, cv=skf, scoring="f1_macro", n_jobs=1)
            cv_mean = float(np.mean(cv_scores))
            cv_std = float(np.std(cv_scores))

        cm = confusion_matrix(y_test, y_test_pred, labels=all_label_ids)

        rep_dict = classification_report(
            y_test,
            y_test_pred,
            labels=all_label_ids,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        rep_df = pd.DataFrame(rep_dict).T.reset_index().rename(columns={"index": "Crop / Metric"})
        for col in ("precision", "recall", "f1-score"):
            if col in rep_df.columns:
                rep_df[col] = rep_df[col].round(4)
        if "support" in rep_df.columns:
            rep_df["support"] = rep_df["support"].astype(int)

        results[model_name] = ModelResult(
            name=model_name,
            pipeline=pipe,
            train_accuracy=round(train_acc, 4),
            test_accuracy=round(test_acc, 4),
            macro_precision=round(macro_prec, 4),
            macro_recall=round(macro_rec, 4),
            macro_f1=round(macro_f1, 4),
            weighted_f1=round(weighted_f1, 4),
            cv_macro_f1_mean=round(cv_mean, 4) if cv_mean is not None else None,
            cv_macro_f1_std=round(cv_std, 4) if cv_std is not None else None,
            train_time_sec=round(train_time, 4),
            y_test_pred=y_test_pred,
            confusion_mat=cm,
            classification_rep_df=rep_df,
        )

    # Select best model primarily by held-out Macro F1-score (NOT accuracy alone),
    # breaking ties with CV Macro F1-score and Macro Recall.
    best_name = max(
        results.keys(),
        key=lambda m: (
            results[m].macro_f1,
            results[m].cv_macro_f1_mean if results[m].cv_macro_f1_mean is not None else -1.0,
            results[m].macro_recall,
        ),
    )

    best_res = results[best_name]
    dummy_res = results["Dummy Classifier (Baseline)"]
    f1_gain = best_res.macro_f1 - dummy_res.macro_f1

    rationale = (
        f"**{best_name}** was selected based on **Macro F1-score ({best_res.macro_f1:.4f})**, "
        f"rather than raw accuracy alone. Macro F1 weights every crop category equally, ensuring strong "
        f"precision ({best_res.macro_precision:.4f}) and recall ({best_res.macro_recall:.4f}) across all "
        f"{len(class_names)} crops instead of favoring frequent classes. Compared to the Dummy Classifier "
        f"baseline (Macro F1 = {dummy_res.macro_f1:.4f}), {best_name} achieves a +{f1_gain:.4f} Macro F1 gain."
    )

    split_info = {
        "total_cleaned_rows": int(len(cleaned_df)),
        "train_rows": int(len(X_train_raw)),
        "test_rows": int(len(X_test_raw)),
        "test_size_ratio": round(len(X_test_raw) / max(1, len(cleaned_df)), 3),
        "stratified": use_stratify,
        "cv_folds": cv_folds,
        "num_classes": len(class_names),
        "random_state": random_state,
    }

    return TrainingBundle(
        feature_names=list(FEATURE_COLUMNS),
        class_names=class_names,
        label_encoder=label_encoder,
        models=results,
        best_model_name=best_name,
        selection_rationale=rationale,
        split_info=split_info,
        X_train=X_train_raw,
        X_test=X_test_raw,
        y_train=y_train,
        y_test=y_test,
        warnings=warnings,
    )


def _compute_feature_stats(bundle: TrainingBundle) -> Dict[str, Any]:
    """Compute train-only feature medians/ranges and per-crop IQRs for persisted inference context."""
    overall: Dict[str, Dict[str, float]] = {}
    for col in bundle.feature_names:
        s = bundle.X_train[col].dropna()
        overall[col] = {
            "median": float(s.median()),
            "min": float(s.min()),
            "max": float(s.max()),
        }

    train_with_label = bundle.X_train.copy()
    train_with_label["_crop"] = bundle.label_encoder.inverse_transform(bundle.y_train)
    per_crop: Dict[str, Dict[str, Dict[str, float]]] = {}
    for crop, grp in train_with_label.groupby("_crop"):
        crop_stats: Dict[str, Dict[str, float]] = {}
        for col in bundle.feature_names:
            cs = grp[col].dropna()
            if len(cs) == 0:
                cs = bundle.X_train[col].dropna()
            crop_stats[col] = {
                "q1": float(cs.quantile(0.25)),
                "median": float(cs.median()),
                "q3": float(cs.quantile(0.75)),
                "min": float(cs.min()),
                "max": float(cs.max()),
            }
        per_crop[str(crop)] = crop_stats
    return {"overall": overall, "per_crop": per_crop}


def save_training_bundle(bundle: TrainingBundle, output_dir: str = MODEL_ARTIFACTS_DIR) -> str:
    """Persist the trained pipelines, label encoder, and train-only summary stats using Joblib."""
    os.makedirs(output_dir, exist_ok=True)
    bundle_path = os.path.join(output_dir, "agroguide_model_bundle.joblib")
    payload = {
        "feature_names": bundle.feature_names,
        "class_names": bundle.class_names,
        "label_encoder": bundle.label_encoder,
        "best_model_name": bundle.best_model_name,
        "pipelines": {name: res.pipeline for name, res in bundle.models.items()},
        "split_info": bundle.split_info,
        "feature_stats": _compute_feature_stats(bundle),
    }
    joblib.dump(payload, bundle_path)
    logger.info("Saved AgroGuide Joblib model bundle to %s", bundle_path)
    return bundle_path


def load_saved_bundle(bundle_path: str) -> Dict[str, Any]:
    """Load and validate a previously saved Joblib model bundle."""
    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(f"Model bundle file not found: '{bundle_path}'")
    payload = joblib.load(bundle_path)
    if not isinstance(payload, dict):
        raise ValueError("Invalid model bundle format: expected dictionary payload.")
    required_keys = {"feature_names", "label_encoder", "best_model_name", "pipelines"}
    missing = required_keys - set(payload.keys())
    if missing:
        raise ValueError(f"Model bundle is missing required keys: {sorted(missing)}")
    logger.info("Loaded AgroGuide Joblib model bundle from %s", bundle_path)
    return payload
