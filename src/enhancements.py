"""Modular AgroGuide enhancements: Why This Crop, Top-3 Crop Comparison, Soil Health Insights, and AI Assistant."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import CHART_PALETTE, FEATURE_COLUMNS, FEATURE_LABELS, FEATURE_UNITS, THEME_COLORS
from src.data_cleaning import CleaningReport
from src.data_loader import DatasetAuditReport
from src.evaluation import build_comparison_table
from src.farmer_visuals import get_crop_visual
from src.ml_pipeline import TrainingBundle
from src.recommender import RecommendationResult, _extract_inference_context
from src.ui_helpers import render_clean_html

SOIL_NUTRIENT_EXPLANATIONS: Dict[str, Tuple[str, str]] = {
    "N": (
        "Nitrogen (N)",
        "Primary macronutrient associated with leafy vegetative growth, chlorophyll production, and stem vigor.",
    ),
    "P": (
        "Phosphorus (P)",
        "Essential macronutrient supporting root development, energy transfer, flowering, and seed formation.",
    ),
    "K": (
        "Potassium (K)",
        "Key macronutrient involved in water regulation, stomatal control, enzyme activation, and stress resilience.",
    ),
    "ph": (
        "Soil pH",
        "Measures soil acidity or alkalinity on a 0–14 scale (7.0 is neutral), which strongly affects nutrient availability.",
    ),
}


# ---------------------------------------------------------------------------
# 1. WHY THIS CROP?
# ---------------------------------------------------------------------------
def _get_model_importance_table(
    bundle: Union[TrainingBundle, Dict[str, Any]],
    model_name: str,
    feature_importance_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Extract global feature importance percentages from a live or persisted pipeline."""
    if feature_importance_df is not None and not feature_importance_df.empty:
        return feature_importance_df.copy()

    ctx = _extract_inference_context(bundle)
    pipe = ctx["pipelines"].get(model_name)
    clf = pipe.named_steps.get("classifier") if pipe is not None else None
    feature_names = list(ctx["feature_names"])

    if clf is not None and hasattr(clf, "feature_importances_"):
        imps = np.asarray(clf.feature_importances_, dtype=float)
    else:
        imps = np.zeros(len(feature_names), dtype=float)

    df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Display Name": [FEATURE_LABELS.get(f, f) for f in feature_names],
            "Model Impurity Importance": np.round(imps, 4),
            "Model Importance (%)": np.round(imps * 100.0, 2),
        }
    ).sort_values("Model Importance (%)", ascending=False)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df.reset_index(drop=True)


def render_why_this_crop(
    bundle: Union[TrainingBundle, Dict[str, Any]],
    result: RecommendationResult,
    feature_importance_df: Optional[pd.DataFrame] = None,
) -> None:
    """Feature 1: Explain why the model predicted the recommended crop without claiming biological causation."""
    imp_df = _get_model_importance_table(bundle, result.model_used, feature_importance_df)
    top_3 = imp_df.head(3)["Display Name"].tolist()
    aligned = [r.display_name for r in result.nutrient_comparison if r.empirical_status.startswith("Within")]
    deviated = [
        f"{r.display_name} ({r.empirical_status})"
        for r in result.nutrient_comparison
        if not r.empirical_status.startswith("Within")
    ]

    score_note = (
        f"with a relative classifier score of <strong>{result.top_suggestions[0].model_score * 100:.1f}%</strong>"
        if result.supports_scores and result.top_suggestions
        else ""
    )
    align_text = (
        f"Your values for <strong>{html.escape(', '.join(aligned))}</strong> fall within the historical interquartile range (Q1–Q3) observed for <strong>{html.escape(result.predicted_crop.title())}</strong>."
        if aligned
        else (
            "Per-crop historical range data is not stored in this legacy bundle, so only global model feature weights are shown below."
            if not result.nutrient_comparison
            else f"None of the 7 inputs fall strictly inside the Q1–Q3 band for <strong>{html.escape(result.predicted_crop.title())}</strong>; the model selected the closest multi-feature decision region."
        )
    )
    dev_text = (
        f"<li><strong>Measurements Outside Typical Crop IQR:</strong> {html.escape(', '.join(deviated))}</li>"
        if deviated
        else ""
    )

    render_clean_html(
        f"""
        <div class="agro-card">
            <h4 style="margin-top:0; color:#1B4332;">🔍 Why Did {html.escape(result.model_used)} Predict {html.escape(result.predicted_crop.title())}?</h4>
            <ul>
                <li><strong>Pattern Match:</strong> The classifier matched your 7-feature profile to <strong>{html.escape(result.predicted_crop.title())}</strong> {score_note} based on split rules learned from historical training samples.</li>
                <li><strong>Most Influential Model Measurements:</strong> Across this model's decision trees, <strong>{html.escape(', '.join(top_3))}</strong> carry the highest predictive weight.</li>
                <li><strong>Empirical Alignment:</strong> {align_text}</li>
                {dev_text}
            </ul>
            <div style="background:#FFFBEB; border-left:4px solid #D97706; padding:0.6rem 0.85rem; border-radius:8px; font-size:0.85rem; color:#78350F; margin-top:0.5rem;">
                <strong>Non-Causation Notice:</strong> Feature importance reflects <em>statistical predictive contribution</em> within the ML model—it does <strong>not</strong> establish biological or agronomic causation.
            </div>
        </div>
        """
    )

    if imp_df["Model Importance (%)"].sum() > 0:
        df_plot = imp_df.sort_values("Model Importance (%)", ascending=True)
        fig = px.bar(
            df_plot,
            x="Model Importance (%)",
            y="Display Name",
            orientation="h",
            text="Model Importance (%)",
            color="Model Importance (%)",
            color_continuous_scale=["#A7F3D0", "#065F46"],
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(
            title=dict(
                text=f"Feature Importance Driving Predictions ({result.model_used})",
                font=dict(size=15, color=THEME_COLORS["dark_green"]),
            ),
            coloraxis_showscale=False,
            paper_bgcolor="white",
            plot_bgcolor="#F9FCFA",
            xaxis=dict(title="Relative Model Importance (%)", rangemode="tozero"),
            yaxis=dict(title=""),
            height=340,
            margin=dict(l=40, r=45, t=50, b=40),
        )
        st.plotly_chart(fig, use_container_width=True, key="why_crop_imp_chart")
    else:
        st.info("The selected baseline estimator does not compute feature split importances.")


# ---------------------------------------------------------------------------
# 2. CROP COMPARISON (TOP 3 PREDICTED CROPS)
# ---------------------------------------------------------------------------
def extract_top3_historical_profiles(
    bundle: Union[TrainingBundle, Dict[str, Any]],
    crop_names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build historical profile tables (raw medians/means/IQR and min-max normalized medians)
    for up to 3 predicted crops from training data or persisted feature_stats.
    Returns (summary_table_df, normalized_long_df).
    """
    ctx = _extract_inference_context(bundle)
    raw_rows: List[Dict[str, Any]] = []
    norm_rows: List[Dict[str, Any]] = []

    if ctx["X_train"] is not None and ctx["y_train"] is not None:
        train_df = ctx["X_train"].copy()
        train_df["_crop"] = ctx["label_encoder"].inverse_transform(ctx["y_train"])

        for crop in crop_names[:3]:
            sub = train_df.loc[train_df["_crop"] == crop]
            if len(sub) == 0:
                continue
            for col in FEATURE_COLUMNS:
                s = sub[col].dropna()
                all_s = train_df[col].dropna()
                span = float(all_s.max() - all_s.min()) or 1.0
                med = float(s.median())
                mean = float(s.mean())
                q1 = float(s.quantile(0.25))
                q3 = float(s.quantile(0.75))
                raw_rows.append(
                    {
                        "Crop": crop.title(),
                        "Feature": FEATURE_LABELS[col],
                        "Unit": FEATURE_UNITS[col],
                        "Historical Mean": round(mean, 2),
                        "Historical Median": round(med, 2),
                        "Historical IQR (Q1–Q3)": f"{q1:.1f} – {q3:.1f}",
                        "Sample Count": int(len(s)),
                    }
                )
                norm_rows.append(
                    {
                        "Crop": crop.title(),
                        "Feature": FEATURE_LABELS[col],
                        "Normalized Median (%)": round((med - float(all_s.min())) / span * 100.0, 1),
                        "Raw Median": round(med, 2),
                        "Unit": FEATURE_UNITS[col],
                    }
                )
    else:
        stats = ctx.get("feature_stats") or {}
        overall = stats.get("overall", {})
        per_crop = stats.get("per_crop", {})
        if overall and per_crop:
            for crop in crop_names[:3]:
                if crop not in per_crop:
                    continue
                c_stats = per_crop[crop]
                for col in FEATURE_COLUMNS:
                    cs = c_stats[col]
                    ds = overall[col]
                    span = float(ds["max"] - ds["min"]) or 1.0
                    med = float(cs["median"])
                    raw_rows.append(
                        {
                            "Crop": crop.title(),
                            "Feature": FEATURE_LABELS[col],
                            "Unit": FEATURE_UNITS[col],
                            "Historical Mean": "N/A (persisted summary)",
                            "Historical Median": round(med, 2),
                            "Historical IQR (Q1–Q3)": f"{cs['q1']:.1f} – {cs['q3']:.1f}",
                            "Sample Count": "Train Split",
                        }
                    )
                    norm_rows.append(
                        {
                            "Crop": crop.title(),
                            "Feature": FEATURE_LABELS[col],
                            "Normalized Median (%)": round((med - float(ds["min"])) / span * 100.0, 1),
                            "Raw Median": round(med, 2),
                            "Unit": FEATURE_UNITS[col],
                        }
                    )

    return pd.DataFrame(raw_rows), pd.DataFrame(norm_rows)


def render_crop_comparison(
    bundle: Union[TrainingBundle, Dict[str, Any]],
    result: RecommendationResult,
) -> None:
    """Feature 2: Interactive Top-3 crop profile comparison charts and historical summary table."""
    top_crops = [s.crop for s in result.top_suggestions[:3]]
    summary_df, norm_df = extract_top3_historical_profiles(bundle, top_crops)

    render_clean_html(
        """
        <div class="agro-card">
            <strong>⚖️ Historical Dataset Averages vs. Recommended Growing Conditions:</strong><br>
            <span style="font-size:0.88rem; color:#3F5A4D;">
                The comparison below shows <strong>historical medians, averages, and interquartile ranges (Q1–Q3)</strong>
                observed in the training dataset for the top three predicted crops. These are empirical dataset summaries,
                <em>not</em> universal agronomic growing prescriptions—always consult local extension guidelines.
            </span>
        </div>
        """
    )

    if summary_df.empty or norm_df.empty:
        st.info(
            "Historical per-crop profiles are unavailable for this older persisted Joblib bundle. "
            "Upload a CSV dataset in Section 2 and train in Section 5 to inspect full NPK, temperature, humidity, pH, and rainfall comparisons."
        )
        return

    c_bar, c_radar = st.columns(2)
    with c_bar:
        fig_bar = px.bar(
            norm_df,
            x="Feature",
            y="Normalized Median (%)",
            color="Crop",
            barmode="group",
            hover_data=["Raw Median", "Unit"],
            color_discrete_sequence=["#1B4332", "#10B981", "#D97706"],
        )
        fig_bar.update_layout(
            title=dict(text="Top-3 Crops: Normalized Historical Profile", font=dict(size=15, color=THEME_COLORS["dark_green"])),
            paper_bgcolor="white",
            plot_bgcolor="#F9FCFA",
            xaxis=dict(title="", tickangle=-25),
            yaxis=dict(title="Position in Training Range (%)", range=[0, 108]),
            height=390,
            margin=dict(l=40, r=20, t=55, b=75),
        )
        st.plotly_chart(fig_bar, use_container_width=True, key="cmp_top3_bar")

    with c_radar:
        fig_radar = go.Figure()
        colors = ["#1B4332", "#059669", "#D97706"]
        for idx, crop_title in enumerate(norm_df["Crop"].unique()):
            sub = norm_df.loc[norm_df["Crop"] == crop_title]
            vals = sub["Normalized Median (%)"].tolist()
            cats = sub["Feature"].tolist()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=cats + [cats[0]],
                    fill="toself",
                    name=crop_title,
                    line=dict(color=colors[idx % len(colors)], width=2),
                    opacity=0.65,
                )
            )
        fig_radar.update_layout(
            title=dict(text="Multi-Feature Radar Comparison", font=dict(size=15, color=THEME_COLORS["dark_green"])),
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            paper_bgcolor="white",
            height=390,
            margin=dict(l=45, r=45, t=55, b=45),
        )
        st.plotly_chart(fig_radar, use_container_width=True, key="cmp_top3_radar")

    st.markdown("#### Historical Soil & Climate Profiles (Top 3 Predicted Crops)")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# 3. SOIL HEALTH INSIGHTS
# ---------------------------------------------------------------------------
def render_soil_health_insights(
    result: Optional[RecommendationResult] = None,
    audit_report: Optional[DatasetAuditReport] = None,
    cleaning_report: Optional[CleaningReport] = None,
) -> None:
    """Feature 3: Soil nutrient insights (N, P, K, pH), plain-language explanations, and invalid/missing highlights."""
    soil_keys = ("N", "P", "K", "ph")

    if result is not None and result.is_valid:
        comp_map = {r.feature: r for r in result.nutrient_comparison}
        cards = []
        for k in soil_keys:
            title, desc = SOIL_NUTRIENT_EXPLANATIONS[k]
            val = result.inputs.get(k)
            unit = FEATURE_UNITS[k]
            emp = comp_map[k].empirical_status if k in comp_map else "Submitted valid measurement"
            is_flag = any(k in w or title.split(" ")[0] in w for w in result.validation_warnings)
            border_col = "#D97706" if is_flag else "#059669"
            badge_html = (
                '<span style="background:#FEF3C7; color:#92400E; padding:0.15rem 0.5rem; border-radius:999px; font-size:0.72rem; font-weight:700;">Out-of-Range Warning</span>'
                if is_flag
                else '<span style="background:#D1FAE5; color:#065F46; padding:0.15rem 0.5rem; border-radius:999px; font-size:0.72rem; font-weight:700;">Valid Range</span>'
            )
            cards.append(
                f'<div class="agro-spec-card" style="border-top:4px solid {border_col};">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem;">'
                f'<span class="agro-spec-code">{html.escape(k)}</span>{badge_html}'
                f'</div>'
                f'<div class="agro-spec-name" style="margin-top:0.3rem;">{html.escape(title)}: {val:.2f} {html.escape(unit)}</div>'
                f'<div class="agro-spec-meta" style="margin-top:0.35rem;">{html.escape(desc)}</div>'
                f'<div class="agro-spec-meta" style="color:#065F46; font-weight:600; margin-top:0.3rem;">{html.escape(emp)}</div>'
                f'</div>'
            )
        render_clean_html(f'<div class="agro-spec-grid">{"".join(cards)}</div>')
    else:
        cards = []
        for k in soil_keys:
            title, desc = SOIL_NUTRIENT_EXPLANATIONS[k]
            cards.append(
                f'<div class="agro-spec-card" style="border-top:4px solid #059669;">'
                f'<span class="agro-spec-code">{html.escape(k)}</span>'
                f'<div class="agro-spec-name" style="margin-top:0.3rem;">{html.escape(title)}</div>'
                f'<div class="agro-spec-meta" style="margin-top:0.35rem;">{html.escape(desc)}</div>'
                f'</div>'
            )
        render_clean_html(f'<div class="agro-spec-grid">{"".join(cards)}</div>')

    # Highlight missing or invalid soil measurements from uploaded dataset audit
    if audit_report is not None:
        issue_rows = []
        for k in soil_keys:
            miss = audit_report.missing_by_column.get(k, 0)
            non_num = audit_report.non_numeric_by_column.get(k, 0)
            imp = audit_report.impossible_values_by_column.get(k, 0)
            susp = audit_report.suspicious_values_by_column.get(k, 0)
            if miss or non_num or imp or susp:
                issue_rows.append(
                    {
                        "Soil Measurement": SOIL_NUTRIENT_EXPLANATIONS[k][0],
                        "Missing Values": miss,
                        "Non-Numeric": non_num,
                        "Physically Impossible": imp,
                        "Suspicious Outliers": susp,
                    }
                )
        if issue_rows:
            st.warning("Dataset Soil Measurement Issues Detected (Missing / Invalid / Suspicious):")
            st.dataframe(pd.DataFrame(issue_rows), use_container_width=True, hide_index=True)
        else:
            st.success("Dataset Soil Audit: Zero missing, non-numeric, or physically impossible values in N, P, K, and Soil pH.")


# ---------------------------------------------------------------------------
# 5. AGROGUIDE AI ASSISTANT (Grounded, Non-Hallucinating Q&A)
# ---------------------------------------------------------------------------
def answer_agroguide_question(question: str, context: Dict[str, Any]) -> str:
    """
    Answer user questions strictly from observed AgroGuide project state, dataset stats,
    model metrics, prediction results, and documented feature/limitation definitions.
    Never invents agricultural facts or guarantees crop success.
    """
    q = (question or "").strip().lower()
    if not q:
        return "Please enter a question about your soil inputs, crop predictions, dataset quality, or model evaluation results."

    rec: Optional[RecommendationResult] = context.get("last_recommendation")
    audit: Optional[DatasetAuditReport] = context.get("audit_report")
    cleaning: Optional[CleaningReport] = context.get("cleaning_report")
    bundle = context.get("training_bundle")
    persisted = context.get("persisted_bundle")
    dataset_name = context.get("dataset_name")

    # 1. Questions about why a crop was recommended or current prediction
    if any(w in q for w in ("why", "predict", "recommend", "crop", "top 3", "top three", "score")):
        if rec is not None and rec.is_valid:
            top3 = ", ".join(
                f"#{s.rank} {s.crop.title()} ({s.model_score * 100:.1f}%)" if rec.supports_scores else f"#{s.rank} {s.crop.title()}"
                for s in rec.top_suggestions[:3]
            )
            aligned = [r.display_name for r in rec.nutrient_comparison if r.empirical_status.startswith("Within")]
            align_msg = (
                f"Measurements inside the historical Q1–Q3 range for {rec.predicted_crop.title()}: {', '.join(aligned)}."
                if aligned
                else "Compare your inputs against the Crop Comparison and Why This Crop tabs for detailed feature alignment."
            )
            return (
                f"**Current Prediction ({rec.model_used}):** **{rec.predicted_crop.title()}**.\n\n"
                f"- **Top 3 Model-Scored Categories:** {top3}\n"
                f"- **Empirical Alignment:** {align_msg}\n\n"
                "Remember: Model scores reflect pattern similarity in the training dataset—not guaranteed crop yield or biological causation. "
                "Local soil laboratory testing and expert agronomic advice are required before planting."
            )
        active = bundle or persisted
        if active is not None:
            b_name = active.best_model_name if isinstance(active, TrainingBundle) else active["best_model_name"]
            return (
                f"The active trained model (**{b_name}**) is loaded and ready, but no prediction has been run in the current session yet. "
                "Open **7. Crop Recommendation** or **⚡ Auto Crop Recommendation** to generate predictions."
            )
        return "No model or prediction is available yet. Upload a CSV in Section 2 and train models in Section 5."

    # 2. Questions about soil parameters (N, P, K, pH) or climate features
    if any(w in q for w in ("nitrogen", "phosphorus", "phosphorous", "potassium", "npk", "ph", "soil", "rainfall", "humidity", "temperature")):
        lines = [
            "Here is what the 7 measured AgroGuide inputs represent (no invented thresholds):",
            "- **Nitrogen (N):** Macronutrient supporting leafy vegetative growth and chlorophyll.",
            "- **Phosphorus (P):** Macronutrient supporting root growth, flowering, and seed development.",
            "- **Potassium (K):** Macronutrient involved in water regulation and plant stress resilience.",
            "- **Soil pH (0–14):** Acidity/alkalinity index influencing nutrient availability (7.0 is neutral).",
            "- **Temperature (°C), Humidity (%), Rainfall (mm):** Local climatic conditions learned alongside soil nutrients.",
        ]
        if rec is not None and rec.is_valid:
            vals = ", ".join(f"{FEATURE_LABELS[k]}={v:.2f} {FEATURE_UNITS[k]}" for k, v in rec.inputs.items())
            lines.append(f"\n**Your Latest Submitted Values:** {vals}")
        return "\n".join(lines)

    # 3. Questions about model performance / evaluation / accuracy / F1
    if any(w in q for w in ("model", "accuracy", "f1", "precision", "recall", "random forest", "decision tree", "dummy", "evaluate", "performance")):
        if isinstance(bundle, TrainingBundle):
            comp_df = build_comparison_table(bundle)
            rows_txt = "\n".join(
                f"- **{r['Model']}**: Accuracy = {r['Accuracy']:.4f}, Macro Precision = {r['Macro Precision']:.4f}, "
                f"Macro Recall = {r['Macro Recall']:.4f}, Macro F1 = {r['Macro F1-Score']:.4f}"
                for _, r in comp_df.iterrows()
            )
            return (
                f"**Model Evaluation Summary (Selected Best: {bundle.best_model_name} by Macro F1):**\n{rows_txt}\n\n"
                "Macro F1 weights every crop category equally instead of relying on accuracy alone."
            )
        if persisted is not None:
            return (
                f"A persisted Joblib bundle is active (**{persisted['best_model_name']}**, "
                f"{len(persisted.get('class_names', []))} crop classes). To view full held-out test metrics and confusion matrices, "
                "upload your dataset in Section 2 and train in Section 5."
            )
        return "Models have not been trained yet in this session. Upload a CSV in Section 2 and train in Section 5."

    # 4. Questions about dataset, missing values, quality score, or limitations
    if any(w in q for w in ("dataset", "missing", "duplicate", "quality", "clean", "limit", "limitation", "safe", "causation")):
        parts: List[str] = []
        if audit is not None:
            parts.append(
                f"**Dataset (`{dataset_name}`):** {audit.total_rows:,} raw records, {len(audit.crop_distribution)} crop classes, "
                f"Quality Score = **{audit.quality_score:.1f}/100 ({audit.quality_grade})**, "
                f"{audit.total_missing_cells:,} missing cells, {audit.exact_duplicate_rows:,} exact duplicates."
            )
        if cleaning is not None:
            parts.append(
                f"**Cleaning Pipeline:** {cleaning.cleaned_rows:,} cleaned rows retained "
                f"({cleaning.missing_target_rows_removed} missing labels excluded, {cleaning.duplicates_removed} duplicates removed, "
                f"{cleaning.total_feature_nans_for_imputation} feature NaNs imputed inside the train-only pipeline)."
            )
        parts.append(
            "**Important Limitations:** Historical records do not capture soil texture, micronutrients, irrigation, seed genetics, pests, or market prices, "
            "and predictions do not guarantee crop success. Always verify with local laboratory soil testing and an agronomist."
        )
        return "\n\n".join(parts)

    # Fallback grounded summary
    return (
        "I can help explain your **AgroGuide** soil & climate measurements (`N, P, K, pH, temperature, humidity, rainfall`), "
        "why a crop was predicted, how the **Dummy / Decision Tree / Random Forest** models performed, "
        "your dataset quality/cleaning summary, and dataset limitations. Try asking: *'Why did the model recommend this crop?'* or *'How did the ML models perform?'*"
    )


def render_agroguide_assistant(context: Dict[str, Any]) -> None:
    """Feature 5: Render the interactive grounded AgroGuide AI Assistant."""
    if "assistant_history" not in st.session_state:
        st.session_state["assistant_history"] = [
            {
                "role": "assistant",
                "text": (
                    "Hello! I am the **AgroGuide Assistant**. Ask me about your soil parameters (`N, P, K, pH`), "
                    "why a crop was predicted, model evaluation metrics, or dataset limitations. "
                    "*(I report only observed project data and never guarantee crop success.)*"
                ),
            }
        ]

    st.caption("Quick questions:")
    q_cols = st.columns(4)
    starter_qs = [
        "Why did the model recommend this crop?",
        "Explain N, P, K and Soil pH",
        "How did the ML models perform?",
        "What are the dataset limitations?",
    ]
    for idx, (col, sq) in enumerate(zip(q_cols, starter_qs)):
        with col:
            if st.button(sq, key=f"assistant_quick_q_{idx}", use_container_width=True):
                reply = answer_agroguide_question(sq, context)
                st.session_state["assistant_history"].append({"role": "user", "text": sq})
                st.session_state["assistant_history"].append({"role": "assistant", "text": reply})

    for msg in st.session_state["assistant_history"][-8:]:
        if msg["role"] == "user":
            st.markdown(f"**🧑 You:** {msg['text']}")
        else:
            st.info(f"🤖 **AgroGuide Assistant:**\n\n{msg['text']}")

    col_inp, col_btn, col_clr = st.columns([3.5, 1, 0.8])
    with col_inp:
        user_q = st.text_input(
            "Ask AgroGuide Assistant",
            key="assistant_text_input",
            placeholder="Ask about your crop prediction, soil nutrients, model accuracy, or limitations...",
            label_visibility="collapsed",
        )
    with col_btn:
        ask_clicked = st.button("Ask Assistant", type="primary", use_container_width=True, key="assistant_ask_btn")
    with col_clr:
        if st.button("Clear Chat", use_container_width=True, key="assistant_clear_btn"):
            st.session_state["assistant_history"] = st.session_state["assistant_history"][:1]
            st.rerun()

    if ask_clicked and user_q.strip():
        reply = answer_agroguide_question(user_q, context)
        st.session_state["assistant_history"].append({"role": "user", "text": user_q.strip()})
        st.session_state["assistant_history"].append({"role": "assistant", "text": reply})
        st.rerun()
