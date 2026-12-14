"""Feature importance, permutation importance, and model explainability."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.inspection import permutation_importance

from src.config import FEATURE_LABELS, THEME_COLORS
from src.ml_pipeline import TrainingBundle


def compute_feature_importance(bundle: TrainingBundle, model_name: str | None = None) -> pd.DataFrame:
    """
    Compute both tree impurity importance (when available) and held-out test
    permutation importance (Macro F1 drop) for the selected model pipeline.
    """
    target_model = model_name or bundle.best_model_name
    if target_model not in bundle.models:
        raise ValueError(f"Unknown model '{target_model}'.")

    res = bundle.models[target_model]
    pipe = res.pipeline
    clf = pipe.named_steps["classifier"]

    feature_names = bundle.feature_names
    if hasattr(clf, "feature_importances_"):
        impurity_imp = np.asarray(clf.feature_importances_, dtype=float)
    else:
        impurity_imp = np.zeros(len(feature_names), dtype=float)

    # Permutation importance on held-out test split (measures actual Macro F1 drop)
    perm = permutation_importance(
        pipe,
        bundle.X_test,
        bundle.y_test,
        n_repeats=10,
        random_state=42,
        scoring="f1_macro",
        n_jobs=1,
    )

    df_imp = pd.DataFrame(
        {
            "Feature": feature_names,
            "Display Name": [FEATURE_LABELS.get(f, f) for f in feature_names],
            "Model Impurity Importance": np.round(impurity_imp, 4),
            "Model Importance (%)": np.round(impurity_imp * 100.0, 2),
            "Permutation Macro-F1 Drop": np.round(perm.importances_mean, 4),
            "Permutation Std": np.round(perm.importances_std, 4),
        }
    )

    sort_col = (
        "Model Impurity Importance"
        if impurity_imp.sum() > 0
        else "Permutation Macro-F1 Drop"
    )
    df_imp = df_imp.sort_values(sort_col, ascending=False).reset_index(drop=True)
    df_imp.insert(0, "Rank", np.arange(1, len(df_imp) + 1))
    return df_imp


def plot_feature_importance(df_imp: pd.DataFrame, model_name: str) -> go.Figure:
    """Horizontal bar chart of feature importance with permutation comparison."""
    df_plot = df_imp.sort_values("Model Importance (%)", ascending=True)
    has_impurity = df_plot["Model Importance (%)"].sum() > 0

    if has_impurity:
        fig = px.bar(
            df_plot,
            x="Model Importance (%)",
            y="Display Name",
            orientation="h",
            text="Model Importance (%)",
            color="Model Importance (%)",
            color_continuous_scale=["#95D5B2", "#2D6A4F", "#1B4332"],
            hover_data=["Permutation Macro-F1 Drop", "Permutation Std"],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        x_title = "Relative Feature Importance (%)"
    else:
        df_plot = df_imp.sort_values("Permutation Macro-F1 Drop", ascending=True)
        fig = px.bar(
            df_plot,
            x="Permutation Macro-F1 Drop",
            y="Display Name",
            orientation="h",
            text="Permutation Macro-F1 Drop",
            color="Permutation Macro-F1 Drop",
            color_continuous_scale=["#95D5B2", "#2D6A4F", "#1B4332"],
        )
        fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        x_title = "Permutation Macro-F1 Drop on Test Set"

    fig.update_layout(
        title=dict(
            text=f"Feature Importance Ranking – {model_name}",
            font=dict(size=17, color=THEME_COLORS["dark_green"]),
        ),
        coloraxis_showscale=False,
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        xaxis=dict(title=x_title, rangemode="tozero"),
        yaxis=dict(title="Soil / Climate Measurement"),
        height=430,
        margin=dict(l=60, r=55, t=60, b=55),
    )
    return fig


def plot_permutation_importance(df_imp: pd.DataFrame, model_name: str) -> go.Figure:
    """Bar chart of held-out test Macro-F1 drop under feature permutation."""
    df_plot = df_imp.sort_values("Permutation Macro-F1 Drop", ascending=True)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df_plot["Permutation Macro-F1 Drop"],
            y=df_plot["Display Name"],
            orientation="h",
            error_x=dict(type="data", array=df_plot["Permutation Std"], visible=True),
            marker_color="#2D6A4F",
            text=[f"{v:.4f}" for v in df_plot["Permutation Macro-F1 Drop"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"Held-Out Permutation Importance (Macro-F1 Drop) – {model_name}",
            font=dict(size=16, color=THEME_COLORS["dark_green"]),
        ),
        paper_bgcolor="white",
        plot_bgcolor="#F9FCFA",
        xaxis=dict(title="Mean Macro-F1 Decrease When Feature Is Shuffled"),
        yaxis=dict(title="Soil / Climate Measurement"),
        height=420,
        margin=dict(l=60, r=60, t=60, b=55),
    )
    return fig


def explain_feature_importance_behavior(df_imp: pd.DataFrame, model_name: str) -> str:
    """Generate a plain-language explanation of how the model uses features and non-causation limits."""
    top_3 = df_imp.head(3)["Display Name"].tolist()
    bottom_2 = df_imp.tail(2)["Display Name"].tolist()

    top_str = ", ".join(f"**{f}**" for f in top_3)
    bot_str = ", ".join(f"**{f}**" for f in bottom_2)

    return (
        f"### How **{model_name}** Uses Soil & Climate Measurements\n"
        f"- **Strongest Predictive Drivers:** {top_str} contributed the largest share of split purity "
        "and/or test-set Macro F1 sensitivity when separating crop categories.\n"
        f"- **Lower-Weight Signals:** {bot_str} showed smaller average importance across all crops globally, "
        "though they can still play a decisive role for specific crops (for example, acid-sensitive crops and soil pH).\n"
        "- **How Tree Ensembles Decide:** Decision Trees and Random Forests partition the 7-dimensional soil/climate "
        "space using threshold rules (e.g., high humidity + high rainfall vs. low rainfall + moderate pH).\n\n"
        "> **Causation Disclaimer:** Feature importance only measures **statistical association and predictive utility** "
        "inside the trained model on this specific dataset. A high importance score does **not** prove biological causation, "
        "nor does it mean altering one soil parameter alone will guarantee higher crop yield."
    )
