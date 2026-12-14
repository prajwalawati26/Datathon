"""Model evaluation tables, comparison charts, confusion matrices, and performance diagnostics."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import THEME_COLORS
from src.ml_pipeline import ModelResult, TrainingBundle


def build_comparison_table(bundle: TrainingBundle) -> pd.DataFrame:
    """Create a clean comparison table across all evaluated models."""
    rows = []
    for name, res in bundle.models.items():
        cv_str = (
            f"{res.cv_macro_f1_mean:.4f} ± {res.cv_macro_f1_std:.4f}"
            if res.cv_macro_f1_mean is not None and res.cv_macro_f1_std is not None
            else "N/A"
        )
        rows.append(
            {
                "Model": name,
                "Accuracy": res.test_accuracy,
                "Macro Precision": res.macro_precision,
                "Macro Recall": res.macro_recall,
                "Macro F1-Score": res.macro_f1,
                "Weighted F1-Score": res.weighted_f1,
                "Train Accuracy": res.train_accuracy,
                "Overfit Gap (Train - Test)": round(res.train_accuracy - res.test_accuracy, 4),
                "CV Macro F1 (Train)": cv_str,
                "Fit Time (s)": res.train_time_sec,
                "Selected": "Best (Macro F1)" if name == bundle.best_model_name else "",
            }
        )
    df = pd.DataFrame(rows).sort_values("Macro F1-Score", ascending=False).reset_index(drop=True)
    return df


def plot_model_comparison_bar(bundle: TrainingBundle) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, and Macro F1 on held-out test set."""
    records = []
    for name, res in bundle.models.items():
        for metric_label, val in [
            ("Accuracy", res.test_accuracy),
            ("Macro Precision", res.macro_precision),
            ("Macro Recall", res.macro_recall),
            ("Macro F1-Score", res.macro_f1),
        ]:
            records.append({"Model": name, "Metric": metric_label, "Score": val})

    comp_df = pd.DataFrame(records)
    fig = px.bar(
        comp_df,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".3f",
        color_discrete_sequence=["#95D5B2", "#52B788", "#2D6A4F", "#1B4332"],
    )
    fig.update_layout(
        title=dict(
            text="Held-Out Test Set Model Performance Comparison",
            font=dict(size=17, color=THEME_COLORS["dark_green"]),
        ),
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        yaxis=dict(range=[0, 1.12], title="Score (0.0 – 1.0)"),
        xaxis=dict(title="Classifier Pipeline"),
        legend_title_text="Evaluation Metric",
        height=440,
        margin=dict(l=55, r=30, t=65, b=55),
    )
    fig.update_traces(textposition="outside")
    return fig


def plot_generalization_gap(bundle: TrainingBundle) -> go.Figure:
    """Compare training accuracy vs held-out test accuracy to inspect overfitting."""
    rows = []
    for name, res in bundle.models.items():
        rows.append({"Model": name, "Split": "Train Accuracy", "Accuracy": res.train_accuracy})
        rows.append({"Model": name, "Split": "Test Accuracy", "Accuracy": res.test_accuracy})
    df_gap = pd.DataFrame(rows)

    fig = px.bar(
        df_gap,
        x="Model",
        y="Accuracy",
        color="Split",
        barmode="group",
        text_auto=".3f",
        color_discrete_map={"Train Accuracy": "#74C69D", "Test Accuracy": "#1B4332"},
    )
    fig.update_layout(
        title=dict(
            text="Train vs. Test Accuracy (Generalization & Overfitting Check)",
            font=dict(size=17, color=THEME_COLORS["dark_green"]),
        ),
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        yaxis=dict(range=[0, 1.12], title="Accuracy"),
        xaxis=dict(title="Model"),
        height=400,
        margin=dict(l=55, r=30, t=60, b=55),
    )
    fig.update_traces(textposition="outside")
    return fig


def plot_confusion_matrix(
    model_result: ModelResult,
    class_names: List[str],
    normalize: bool = False,
) -> go.Figure:
    """Render an interactive confusion matrix heatmap for the chosen model."""
    cm = model_result.confusion_mat.astype(float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        z = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0) * 100.0
        text_fmt = ".1f"
        colorbar_title = "Row %"
        title_suffix = " (Row-Normalized %)"
    else:
        z = cm
        text_fmt = ".0f"
        colorbar_title = "Count"
        title_suffix = " (Counts)"

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=class_names,
            y=class_names,
            colorscale="Greens",
            text=z,
            texttemplate=f"%{{text:{text_fmt}}}",
            colorbar=dict(title=colorbar_title),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Value: %{z" + f":{text_fmt}" + "}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Confusion Matrix – {model_result.name}{title_suffix}",
            font=dict(size=16, color=THEME_COLORS["dark_green"]),
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(title="Predicted Crop", tickangle=-40),
        yaxis=dict(title="Actual Crop", autorange="reversed"),
        height=max(480, min(860, 26 * len(class_names) + 180)),
        margin=dict(l=110, r=40, t=65, b=110),
    )
    return fig


def generate_model_comparison_explanation(bundle: TrainingBundle) -> str:
    """Produce a grounded, data-backed explanation of why the selected model performs better or worse."""
    dummy = bundle.models["Dummy Classifier (Baseline)"]
    dt = bundle.models["Decision Tree Classifier"]
    rf = bundle.models["Random Forest Classifier"]
    best = bundle.models[bundle.best_model_name]

    dt_gap = dt.train_accuracy - dt.test_accuracy
    rf_gap = rf.train_accuracy - rf.test_accuracy

    lines = [
        f"### Why **{bundle.best_model_name}** Was Selected",
        bundle.selection_rationale,
        "",
        "### Comparative Diagnostic Analysis (Observed Test Metrics)",
        (
            f"- **Dummy Classifier (Baseline):** Always predicts the most frequent training crop, "
            f"achieving Accuracy = **{dummy.test_accuracy:.4f}** and Macro F1 = **{dummy.macro_f1:.4f}**. "
            "This confirms that random/majority guessing fails across multi-crop classification."
        ),
        (
            f"- **Decision Tree Classifier:** Captures non-linear soil and climate thresholds directly, "
            f"achieving Accuracy = **{dt.test_accuracy:.4f}** and Macro F1 = **{dt.macro_f1:.4f}** "
            f"(Train–Test accuracy gap: **{dt_gap:+.4f}**). Single trees are easy to interpret but can have "
            "higher variance on boundary samples."
        ),
        (
            f"- **Random Forest Classifier:** Aggregates multiple bootstrapped decision trees with feature subsampling, "
            f"achieving Accuracy = **{rf.test_accuracy:.4f}** and Macro F1 = **{rf.macro_f1:.4f}** "
            f"(Train–Test accuracy gap: **{rf_gap:+.4f}**). Averaging across trees typically reduces variance "
            "and improves generalization on overlapping crop niches."
        ),
    ]
    if best.name == "Random Forest Classifier" and rf.macro_f1 >= dt.macro_f1:
        lines.append(
            "- **Takeaway:** Random Forest outperforms or matches the single Decision Tree on Macro F1 "
            "because ensemble averaging smooths axis-aligned split boundaries across N, P, K, pH, temperature, humidity, and rainfall."
        )
    elif best.name == "Decision Tree Classifier":
        lines.append(
            "- **Takeaway:** On this dataset split, the single Decision Tree achieved the highest Macro F1, "
            "suggesting clean axis-aligned thresholds separate these crop classes effectively."
        )
    return "\n".join(lines)
