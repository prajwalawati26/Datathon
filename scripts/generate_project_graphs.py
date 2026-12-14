"""Generate high-resolution PNG project graphs for presentations and documentation.

Usage:
    .venv\\Scripts\\python.exe scripts\\generate_project_graphs.py
    .venv\\Scripts\\python.exe scripts\\generate_project_graphs.py --csv path\\to\\your_dataset.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.config import DATA_DIR, FEATURE_COLUMNS, GRAPHS_DIR
from src.data_cleaning import CleaningConfig, clean_dataset
from src.data_loader import audit_dataset, read_csv_safely
from src.evaluation import build_comparison_table
from src.explainability import compute_feature_importance
from src.ml_pipeline import train_and_evaluate_models
from src.project_graphs import export_architecture_diagram_png


def _discover_local_csvs(data_dir: str = DATA_DIR) -> List[str]:
    """Return sorted paths to any CSV files present inside the local data directory."""
    if not os.path.isdir(data_dir):
        return []
    return sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.lower().endswith(".csv") and os.path.isfile(os.path.join(data_dir, f))
    )


def export_dataset_and_model_graphs(csv_path: str, out_dir: str = GRAPHS_DIR) -> None:
    """Run cleaning + ML training on a real CSV and export high-res Matplotlib/Seaborn PNGs."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV file not found: '{csv_path}'")

    os.makedirs(out_dir, exist_ok=True)
    raw_df, err = read_csv_safely(csv_path)
    if err or raw_df is None:
        raise RuntimeError(f"Could not load CSV '{csv_path}': {err}")

    std_df, audit = audit_dataset(raw_df)
    if not audit.is_valid or std_df is None:
        raise RuntimeError(f"CSV validation failed: {audit.errors}")

    cleaned_df, _ = clean_dataset(std_df, CleaningConfig())
    bundle = train_and_evaluate_models(cleaned_df)

    # 1. Crop Distribution PNG
    fig, ax = plt.subplots(figsize=(9, 6), dpi=160)
    counts = cleaned_df["label"].value_counts().sort_values(ascending=True)
    counts.plot(kind="barh", color="#2D6A4F", ax=ax)
    ax.set_title("Crop Class Distribution (Cleaned Dataset)", fontsize=13, fontweight="bold", color="#1B4332")
    ax.set_xlabel("Record Count")
    ax.set_ylabel("Crop Label")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "crop_distribution.png"), dpi=160)
    plt.close(fig)

    # 2. Correlation Heatmap PNG
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=160)
    corr = cleaned_df[FEATURE_COLUMNS].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Soil & Climate Feature Correlation Matrix (Pearson r)", fontsize=12.5, fontweight="bold", color="#1B4332")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "feature_correlation_heatmap.png"), dpi=160)
    plt.close(fig)

    # 3. Model Comparison PNG
    comp_df = build_comparison_table(bundle)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"]
    x = np.arange(len(comp_df))
    width = 0.19
    colors = ["#95D5B2", "#52B788", "#2D6A4F", "#1B4332"]
    for i, (m, col) in enumerate(zip(metrics, colors)):
        ax.bar(x + (i - 1.5) * width, comp_df[m], width, label=m, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Model"], fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Evaluation Comparison (Held-Out Test Set)", fontsize=13, fontweight="bold", color="#1B4332")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "model_comparison.png"), dpi=160)
    plt.close(fig)

    # 4. Feature Importance PNG (Best Model)
    imp_df = compute_feature_importance(bundle, bundle.best_model_name)
    imp_sorted = imp_df.sort_values("Model Importance (%)", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    ax.barh(imp_sorted["Display Name"], imp_sorted["Model Importance (%)"], color="#2D6A4F")
    ax.set_xlabel("Relative Feature Importance (%)")
    ax.set_title(f"Feature Importance – {bundle.best_model_name}", fontsize=12.5, fontweight="bold", color="#1B4332")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=160)
    plt.close(fig)

    # 5. Confusion Matrix PNG (Best Model)
    best_res = bundle.models[bundle.best_model_name]
    fig, ax = plt.subplots(figsize=(10, 8), dpi=160)
    sns.heatmap(
        best_res.confusion_mat,
        annot=len(bundle.class_names) <= 25,
        fmt="d",
        cmap="Greens",
        xticklabels=bundle.class_names,
        yticklabels=bundle.class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("Actual Crop")
    ax.set_title(f"Confusion Matrix – {bundle.best_model_name}", fontsize=13, fontweight="bold", color="#1B4332")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix_best_model.png"), dpi=160)
    plt.close(fig)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export AgroGuide project graphs.")
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional path to a Crop Recommendation CSV (auto-detects a CSV in data/ if omitted).",
    )
    parser.add_argument("--out", type=str, default=GRAPHS_DIR, help="Output directory for PNG graphs.")
    args = parser.parse_args(argv)

    arch_path = export_architecture_diagram_png(os.path.join(args.out, "agroguide_architecture_pipeline.png"))
    print(f"Exported project architecture graph: {arch_path}")

    target_csv = args.csv
    local_csvs = _discover_local_csvs(DATA_DIR)

    if target_csv is None:
        if len(local_csvs) == 1:
            target_csv = local_csvs[0]
            print(f"Auto-detected local dataset: {target_csv}")
        elif len(local_csvs) > 1:
            print(
                f"Multiple CSV files found in '{DATA_DIR}/': {', '.join(local_csvs)}. "
                "Pass --csv <file_path> to export dataset and model graphs."
            )
            return 0
        else:
            print(
                f"No CSV file provided or found in '{DATA_DIR}/'. "
                "Place a Crop Recommendation CSV in 'data/' or pass --csv <path\\to\\your_file.csv> "
                "to also generate EDA, model comparison, confusion matrix, and feature importance PNGs."
            )
            return 0

    if not os.path.isfile(target_csv):
        available_hint = (
            f"Available CSV file(s) in '{DATA_DIR}/': {', '.join(local_csvs)}"
            if local_csvs
            else f"The '{DATA_DIR}/' folder does not currently contain any CSV files."
        )
        print(
            f"[ERROR] Could not find CSV file: '{target_csv}'.\n"
            f"{available_hint}\n"
            "Action: Place your Crop Recommendation CSV (with columns N, P, K, temperature, humidity, ph, rainfall, label) "
            "at that path, or run without --csv to generate only the architecture diagram.",
            file=sys.stderr,
        )
        return 1

    try:
        export_dataset_and_model_graphs(target_csv, out_dir=args.out)
        print(f"Exported dataset & model evaluation graphs to: {args.out}")
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"[ERROR] Failed to generate dataset & model graphs: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
