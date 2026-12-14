"""AgroGuide – Smart Crop Recommendation System (Streamlit Application)."""

from __future__ import annotations

import html
import os
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    APP_SUBTITLE,
    APP_TITLE,
    DATA_DIR,
    DEFAULT_DATASET_METADATA,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    FEATURE_UNITS,
    MODEL_ARTIFACTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.auto_recommender import recommend_baseline_automatically, recommend_batch_automatically
from src.data_cleaning import CleaningConfig, clean_dataset
from src.data_loader import (
    DatasetAuditReport,
    audit_dataset,
    get_csv_template_bytes,
    read_csv_safely,
)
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
from src.evaluation import (
    build_comparison_table,
    generate_model_comparison_explanation,
    plot_confusion_matrix,
    plot_generalization_gap,
    plot_model_comparison_bar,
)
from src.explainability import (
    compute_feature_importance,
    explain_feature_importance_behavior,
    plot_feature_importance,
    plot_permutation_importance,
)
from src.farmer_visuals import (
    build_farmer_field_svg,
    get_crop_visual,
    render_crop_showcase_grid,
    render_sidebar_farmer_card,
)
from src.ml_pipeline import TrainingBundle, load_saved_bundle, save_training_bundle, train_and_evaluate_models
from src.project_graphs import (
    build_architecture_html_svg,
    build_architecture_plotly_graph,
    build_cleaning_flow_sankey,
)
from src.recommender import (
    get_bundle_medians,
    plot_top_suggestions,
    plot_user_vs_crop_profile,
    recommend_crop,
)
from src.reporting import (
    generate_analysis_report_markdown,
    generate_prediction_csv,
    generate_prediction_markdown,
)
from src.enhancements import (
    render_agroguide_assistant,
    render_crop_comparison,
    render_soil_health_insights,
    render_why_this_crop,
)
from src.pdf_report import generate_smart_pdf_report
from src.ui_components import (
    inject_custom_css,
    plot_quality_breakdown_bars,
    plot_quality_gauge,
    render_agronomic_disclaimer,
    render_auto_rank_cards,
    render_clean_html,
    render_core_feature_cards,
    render_feature_spec_grid,
    render_hero_banner,
    render_kpi_card,
    render_pipeline_stepper,
    render_section_header,
    render_top3_podium,
)
from src.i18n import (
    SECTION_KEYS,
    SUPPORTED_LANGUAGES,
    format_crop_name,
    get_feature_label,
    get_section_title,
    get_top_nav_label,
    t,
)
from src.ui_helpers import get_logger

logger = get_logger("agroguide.app")
DEFAULT_BUNDLE_PATH = os.path.join(MODEL_ARTIFACTS_DIR, "agroguide_model_bundle.joblib")

SECTIONS = SECTION_KEYS


@st.cache_resource(show_spinner=False)
def _load_cached_joblib_bundle(bundle_path: str, mtime: float) -> Dict[str, Any]:
    """Load persisted Joblib model bundle once per file modification time to avoid unnecessary reloads."""
    _ = mtime
    return load_saved_bundle(bundle_path)


def _get_persisted_bundle() -> Optional[Dict[str, Any]]:
    """Return cached persisted Joblib bundle from models/ if present and valid."""
    if not os.path.isfile(DEFAULT_BUNDLE_PATH):
        return None
    try:
        mtime = os.path.getmtime(DEFAULT_BUNDLE_PATH)
        return _load_cached_joblib_bundle(DEFAULT_BUNDLE_PATH, mtime)
    except Exception as exc:
        logger.warning("Failed to auto-load persisted model bundle '%s': %s", DEFAULT_BUNDLE_PATH, exc, exc_info=True)
        return None


def _get_active_inference_bundle() -> Any:
    """Return the live TrainingBundle if available, otherwise the cached persisted Joblib bundle."""
    if st.session_state.get("training_bundle") is not None:
        return st.session_state["training_bundle"]
    return _get_persisted_bundle()


def _build_smart_pdf_bytes(active_bundle: Any, recommendation: Any = None) -> bytes:
    """Assemble downloadable Smart PDF report bytes from current AgroGuide session state."""
    imp_df = None
    imp_cache = st.session_state.get("feature_importance_cache") or {}
    if recommendation is not None and getattr(recommendation, "model_used", None) in imp_cache:
        imp_df = imp_cache[recommendation.model_used]
    elif isinstance(active_bundle, TrainingBundle):
        imp_df = imp_cache.get(active_bundle.best_model_name)
    return generate_smart_pdf_report(
        dataset_name=st.session_state.get("dataset_name"),
        metadata=st.session_state.get("dataset_metadata"),
        audit=st.session_state.get("audit_report"),
        cleaning=st.session_state.get("cleaning_report"),
        bundle=active_bundle,
        feature_importance_df=imp_df,
        recommendation=recommendation,
        cleaned_df=st.session_state.get("cleaned_df"),
    )


def _init_session_state() -> None:
    """Initialize all persistent Streamlit session state keys."""
    defaults: Dict[str, Any] = {
        "ui_lang": "en",
        "nav_section": SECTIONS[0],
        "dataset_name": None,
        "uploaded_file_sig": None,
        "raw_df": None,
        "standardized_df": None,
        "audit_report": None,
        "dataset_metadata": dict(DEFAULT_DATASET_METADATA),
        "cleaning_config": CleaningConfig(),
        "cleaned_df": None,
        "cleaning_report": None,
        "training_bundle": None,
        "saved_bundle_path": DEFAULT_BUNDLE_PATH if os.path.isfile(DEFAULT_BUNDLE_PATH) else None,
        "feature_importance_cache": {},
        "last_recommendation": None,
        "farmer_name": "",
        "plot_name": "",
        "rec_inputs_initialized": False,
        "rec_n": None,
        "rec_p": None,
        "rec_k": None,
        "rec_temp": None,
        "rec_hum": None,
        "rec_ph": None,
        "rec_rain": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _navigate_to(section_name: str) -> None:
    """Callback to switch dashboard section cleanly before next rerun."""
    st.session_state["nav_section"] = section_name


def _render_next_step_cta(label: str, target_section: str, key: str) -> None:
    """Render an aligned Next-Step navigation button."""
    st.divider()
    _, col_btn = st.columns([2.5, 1])
    with col_btn:
        st.button(
            label,
            key=key,
            type="primary",
            use_container_width=True,
            on_click=_navigate_to,
            args=(target_section,),
        )


def _load_and_audit_source(source: Any, filename: str) -> None:
    """Read, validate, audit, and run initial cleaning on a dataset source."""
    raw_df, read_err = read_csv_safely(source)
    if read_err is not None or raw_df is None:
        st.error(f"Dataset Load Failed: {read_err}")
        return

    std_df, audit = audit_dataset(raw_df)
    if not audit.is_valid or std_df is None:
        st.error("Dataset Validation Failed. Please fix the following schema issues:")
        for err in audit.errors:
            st.markdown(f"- {err}")
        return

    st.session_state["dataset_name"] = filename
    st.session_state["raw_df"] = raw_df
    st.session_state["standardized_df"] = std_df
    st.session_state["audit_report"] = audit

    cfg: CleaningConfig = st.session_state["cleaning_config"]
    cleaned_df, clean_rep = clean_dataset(std_df, cfg)
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["cleaning_report"] = clean_rep

    st.session_state["training_bundle"] = None
    st.session_state["saved_bundle_path"] = None
    st.session_state["feature_importance_cache"] = {}
    st.session_state["last_recommendation"] = None


def _require_dataset() -> bool:
    """Check whether a valid dataset is loaded; display guidance if not."""
    if st.session_state["standardized_df"] is None or st.session_state["audit_report"] is None:
        st.info(
            "No valid dataset is loaded yet. Please go to **2. Dataset Upload** to upload a CSV file "
            "with columns `N, P, K, temperature, humidity, ph, rainfall, label`."
        )
        return False
    return True


def _require_models() -> bool:
    """Check whether ML models have been trained; display guidance if not."""
    if not _require_dataset():
        return False
    if st.session_state["training_bundle"] is None:
        st.info(
            "Machine learning models have not been trained on the current cleaned dataset yet. "
            "Please go to **5. Machine Learning Models** and click **Train & Compare All 3 Models**."
        )
        return False
    return True


def _render_architecture_panel(key_prefix: str) -> None:
    """Render the interactive 5-Tier Vector SVG architecture diagram with Plotly fallback tab."""
    tab_svg, tab_plotly = st.tabs(["5-Tier System Blueprint (Vector SVG)", "Interactive Pipeline Flow (Plotly)"])
    with tab_svg:
        components.html(build_architecture_html_svg(), height=705, scrolling=True)
    with tab_plotly:
        st.plotly_chart(build_architecture_plotly_graph(), use_container_width=True, key=f"{key_prefix}_plotly_arch")


def _render_top_navbar(current_section: str, lang: str = "en") -> None:
    """Render a clean 2-row horizontal navigation bar synchronized with sidebar navigation."""
    nav_order = [
        SECTIONS[0],  # Home
        SECTIONS[9],  # Auto Crop Recommendation
        SECTIONS[1],  # Dataset Upload
        SECTIONS[2],  # Data Cleaning
        SECTIONS[3],  # Analytics
        SECTIONS[4],  # ML Models
        SECTIONS[5],  # Model Evaluation
        SECTIONS[6],  # Crop Recommendation
        SECTIONS[7],  # Feature Importance
        SECTIONS[8],  # About
    ]
    for row_idx, chunk in enumerate((nav_order[:5], nav_order[5:])):
        cols = st.columns(len(chunk))
        for col_idx, (col, target) in enumerate(zip(cols, chunk)):
            with col:
                st.button(
                    get_top_nav_label(target, lang),
                    key=f"top_nav_{row_idx}_{col_idx}",
                    type="primary" if current_section == target else "secondary",
                    use_container_width=True,
                    on_click=_navigate_to,
                    args=(target,),
                )


def render_home(lang: str = "en") -> None:
    """Section 1: Landing dashboard with primary/secondary CTAs, 4 feature cards, farmer visuals, and architecture."""
    cta1, cta2, _ = st.columns([1.2, 1.1, 1.7])
    with cta1:
        st.button(
            t("cta_recommend", lang),
            key="hero_cta_recommend",
            type="primary",
            use_container_width=True,
            on_click=_navigate_to,
            args=(SECTIONS[6],),
        )
    with cta2:
        st.button(
            t("cta_explore", lang),
            key="hero_cta_explore",
            type="secondary",
            use_container_width=True,
            on_click=_navigate_to,
            args=(SECTIONS[3],),
        )

    st.markdown(f"### {t('platform_capabilities', lang)}")
    render_core_feature_cards(lang=lang)

    render_section_header(
        t("home_header", lang),
        t("home_sub", lang),
    )

    # Farmer & Crop Hero Showcase
    col_story, col_art = st.columns([1.1, 1])
    with col_story:
        render_clean_html(
            f"""
            <div class="agro-card" style="height:100%;">
                <h3 style="margin-top:0;">{html.escape(t("farmer_box_title", lang))}</h3>
                <p style="color:#4F6358; font-size:0.95rem; line-height:1.5;">
                    {html.escape(t("farmer_box_body", lang))}
                </p>
                <ol style="color:#1B2A22; font-size:0.92rem; line-height:1.55;">
                    <li>{html.escape(t("farmer_step_1", lang))}</li>
                    <li>{html.escape(t("farmer_step_2", lang))}</li>
                    <li>{html.escape(t("farmer_step_3", lang))}</li>
                </ol>
            </div>
            """
        )
    with col_art:
        components.html(build_farmer_field_svg(), height=330, scrolling=False)

    audit: Optional[DatasetAuditReport] = st.session_state["audit_report"]
    clean_rep: Optional[CleaningReport] = st.session_state["cleaning_report"]
    bundle: Optional[TrainingBundle] = st.session_state["training_bundle"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            t("kpi_dataset", lang),
            t("loaded_label", lang) if audit else t("awaiting_csv", lang),
            st.session_state["dataset_name"] or "Section 2",
            icon="📂",
        )
    with c2:
        render_kpi_card(
            t("kpi_quality", lang),
            f"{audit.quality_score:.1f}/100" if audit else "—",
            audit.quality_grade if audit else "0–100",
            icon="🛡️",
        )
    with c3:
        render_kpi_card(
            t("kpi_cleaned", lang),
            f"{clean_rep.cleaned_rows:,}" if clean_rep else "—",
            f"{len(audit.crop_distribution)} crops" if audit else "0 crops",
            icon="🌾",
        )
    with c4:
        if bundle:
            best = bundle.models[bundle.best_model_name]
            render_kpi_card(
                t("kpi_best_model", lang),
                f"{best.macro_f1:.4f}",
                bundle.best_model_name,
                icon="🏆",
            )
        else:
            render_kpi_card(t("kpi_best_model", lang), t("not_trained", lang), "Section 5", icon="🤖")

    st.markdown(f"### {t('crops_heading', lang)}")
    if st.session_state["cleaned_df"] is not None:
        st.caption(t("crops_caption_loaded", lang))
    else:
        st.caption(t("crops_caption_empty", lang))
    render_crop_showcase_grid(st.session_state["cleaned_df"], lang=lang)

    st.markdown(f"### {t('inputs_heading', lang)}")
    render_feature_spec_grid(lang=lang)

    col_a, col_b = st.columns([1.15, 1])
    with col_a:
        render_clean_html(
            """
            <div class="agro-card">
                <strong>Problem Statement &amp; Scientific Rigor</strong><br><br>
                Farmers need clear, transparent insights on which crops align with measured soil nutrient levels
                and local climatic regimes. <strong>AgroGuide</strong> enforces strict anti-leakage ML governance:
                <ul>
                    <li>Never silently fabricates missing training records or crop labels.</li>
                    <li>Splits data <em>before</em> fitting imputation, scaling, or target label encoders.</li>
                    <li>Compares Dummy, Decision Tree, and Random Forest via <strong>Macro F1-score</strong>—not accuracy alone.</li>
                    <li>Exposes empirical crop IQRs and permutation importance without inventing unverified thresholds.</li>
                </ul>
            </div>
            """
        )
    with col_b:
        render_clean_html(
            """
            <div class="agro-card">
                <strong>Innovation &amp; Evaluator Highlights</strong>
                <ul>
                    <li><strong>0–100 Quality Gauge:</strong> Transparent 5-check audit with criterion sub-scores.</li>
                    <li><strong>Sankey Cleaning Audit:</strong> Full traceability from raw CSV to cleaned training data.</li>
                    <li><strong>8+ EDA Charts:</strong> Interactive Plotly &amp; Seaborn diagnostics with statistical notes.</li>
                    <li><strong>Top-3 Podium &amp; IQR Profile:</strong> Compares farmer inputs directly to crop distributions.</li>
                    <li><strong>One-Click Exports:</strong> Markdown analysis report, prediction CSV, and Joblib bundle.</li>
                </ul>
            </div>
            """
        )

    st.markdown(f"### {t('arch_heading', lang)}")
    _render_architecture_panel("home")
    render_agronomic_disclaimer(lang=lang)
    _render_next_step_cta("Start: Dataset Upload →", SECTIONS[1], key="home_next_btn")


def render_dataset_upload(lang: str = "en") -> None:
    """Section 2: CSV upload, schema validation, quality gauge, and metadata documentation."""
    render_section_header(
        t("upload_header", lang),
        "Expected columns: N, P, K, temperature, humidity, ph, rainfall, label (common column-name variations are mapped automatically).",
    )

    col_up, col_tpl = st.columns([2.2, 1])
    with col_up:
        uploaded = st.file_uploader(
            "Upload Crop Recommendation CSV Dataset",
            type=["csv"],
            help="Upload a CSV file containing N, P, K, temperature, humidity, ph, rainfall, and label columns.",
        )
    with col_tpl:
        st.markdown("#### Need the CSV Schema?")
        st.download_button(
            label="Download Blank CSV Template",
            data=get_csv_template_bytes(),
            file_name="crop_recommendation_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if os.path.isdir(DATA_DIR):
        local_csvs = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv")]
        if local_csvs:
            with st.expander("Or Load CSV Found in Local `data/` Directory", expanded=True):
                chosen_local = st.selectbox("Select local CSV file", local_csvs)
                if st.button("Load Selected Local CSV", type="primary"):
                    _load_and_audit_source(os.path.join(DATA_DIR, chosen_local), chosen_local)

    if uploaded is not None:
        sig = (uploaded.name, getattr(uploaded, "size", None))
        if st.session_state.get("uploaded_file_sig") != sig or st.session_state["raw_df"] is None:
            st.session_state["uploaded_file_sig"] = sig
            _load_and_audit_source(uploaded, uploaded.name)

    if not _require_dataset():
        return

    audit: DatasetAuditReport = st.session_state["audit_report"]
    std_df: pd.DataFrame = st.session_state["standardized_df"]

    for w in audit.warnings:
        st.warning(w)

    st.markdown("### Dataset Summary & Quality Score")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Records", f"{audit.total_rows:,}", icon="📄")
    with k2:
        render_kpi_card("Total Columns", f"{audit.total_columns}", icon="🧱")
    with k3:
        render_kpi_card("Crop Classes", f"{len(audit.crop_distribution)}", icon="🌱")
    with k4:
        render_kpi_card("Missing Cells", f"{audit.total_missing_cells:,}", icon="🔍")
    with k5:
        render_kpi_card("Exact Duplicates", f"{audit.exact_duplicate_rows:,}", icon="♻️")

    # Visual Gauge + Criterion Sub-Score Bars
    g_col1, g_col2 = st.columns([1, 1.45])
    with g_col1:
        st.plotly_chart(plot_quality_gauge(audit.quality_score, audit.quality_grade), use_container_width=True)
    with g_col2:
        st.plotly_chart(plot_quality_breakdown_bars(audit.quality_breakdown), use_container_width=True)

    with st.expander("Transparent Dataset Quality Score Breakdown Table", expanded=False):
        q_df = pd.DataFrame(
            [
                {
                    "Criterion": b.criterion,
                    "Weight": f"{b.weight:.0%}",
                    "Criterion Score (/100)": b.score,
                    "Weighted Points": b.weighted_points,
                    "Observed Evidence": b.detail,
                }
                for b in audit.quality_breakdown
            ]
        )
        st.dataframe(q_df, use_container_width=True, hide_index=True)

    col_m1, col_m2 = st.columns([1, 1.4])
    with col_m1:
        st.markdown("#### Column Mapping Applied")
        map_df = pd.DataFrame(
            [{"Raw Column": k, "Canonical Schema Column": v} for k, v in audit.column_mapping.items()]
        )
        st.dataframe(map_df, use_container_width=True, hide_index=True)
    with col_m2:
        st.markdown("#### Column Data Types & Integrity Check")
        st.dataframe(audit.dtype_summary, use_container_width=True, hide_index=True)

    tab_prev, tab_dist, tab_meta = st.tabs(
        ["Dataset Preview", "Crop Class Distribution", "Dataset Documentation & Provenance"]
    )
    with tab_prev:
        n_preview = st.slider("Preview rows", min_value=5, max_value=min(100, len(std_df)), value=min(15, len(std_df)))
        st.dataframe(std_df.head(n_preview), use_container_width=True)

    with tab_dist:
        d1, d2 = st.columns([1, 1.35])
        with d1:
            st.dataframe(audit.crop_distribution, use_container_width=True, hide_index=True)
        with d2:
            fig_cd = px.bar(
                audit.crop_distribution.sort_values("Count", ascending=True),
                x="Count",
                y="Crop",
                orientation="h",
                color="Count",
                color_continuous_scale=["#95D5B2", "#1B4332"],
                title="Raw Crop Label Counts",
            )
            fig_cd.update_layout(coloraxis_showscale=False, paper_bgcolor="white", plot_bgcolor="#F9FCFA", height=420)
            st.plotly_chart(fig_cd, use_container_width=True)

    with tab_meta:
        st.markdown("Document dataset provenance, licence, and scope for auditability and report exports:")
        meta = st.session_state["dataset_metadata"]
        with st.form("dataset_metadata_form"):
            m_src = st.text_input("Dataset Source", value=meta.get("source", ""))
            m_up = st.text_input("Uploader / Custodian", value=meta.get("uploader", ""))
            m_ver = st.text_input("Dataset Version", value=meta.get("version", ""))
            m_lic = st.text_input("Licence", value=meta.get("licence", ""))
            m_feat = st.text_area("Features Description", value=meta.get("features", ""), height=80)
            m_lim = st.text_area("Known Limitations", value=meta.get("limitations", ""), height=100)
            if st.form_submit_button("Save Dataset Documentation"):
                st.session_state["dataset_metadata"] = {
                    "source": m_src,
                    "uploader": m_up,
                    "version": m_ver,
                    "licence": m_lic,
                    "features": m_feat,
                    "limitations": m_lim,
                }
                st.success("Dataset documentation updated.")

    _render_next_step_cta("Next: Data Cleaning →", SECTIONS[2], key="upload_next_btn")


def render_data_cleaning(lang: str = "en") -> None:
    """Section 3: Data cleaning controls, Sankey flow, outlier review, and final report."""
    render_section_header(
        t("clean_header", lang),
        "Inspect missing values, duplicates, non-numeric entries, impossible physical values, and IQR outliers with full transparency.",
    )
    if not _require_dataset():
        return

    std_df: pd.DataFrame = st.session_state["standardized_df"]
    curr_cfg: CleaningConfig = st.session_state["cleaning_config"]

    with st.expander("Configure Cleaning Rules", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            rm_dups = st.checkbox(
                "Remove exact duplicate rows",
                value=curr_cfg.remove_exact_duplicates,
                help="Prevents duplicate rows from leaking across train and test splits.",
            )
        with c2:
            imp_action = st.selectbox(
                "Handling of physically impossible values",
                options=["coerce_to_nan", "drop_row"],
                index=0 if curr_cfg.impossible_value_action == "coerce_to_nan" else 1,
                format_func=lambda x: (
                    "Convert impossible cells to NaN (train-only median impute)"
                    if x == "coerce_to_nan"
                    else "Drop entire row with impossible values"
                ),
            )
        with c3:
            drop_all_na = st.checkbox(
                "Drop rows where all 7 features are missing",
                value=curr_cfg.drop_all_missing_feature_rows,
            )

        if st.button("Apply Cleaning Configuration", type="primary"):
            new_cfg = CleaningConfig(
                remove_exact_duplicates=rm_dups,
                impossible_value_action=imp_action,
                drop_all_missing_feature_rows=drop_all_na,
                preserve_statistical_outliers=True,
            )
            cleaned_df, clean_rep = clean_dataset(std_df, new_cfg)
            st.session_state["cleaning_config"] = new_cfg
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["cleaning_report"] = clean_rep
            st.session_state["training_bundle"] = None
            st.session_state["feature_importance_cache"] = {}
            st.success("Cleaning pipeline re-executed. Please re-train ML models in Section 5 if parameters changed.")

    rep: CleaningReport = st.session_state["cleaning_report"]
    cleaned_df: pd.DataFrame = st.session_state["cleaned_df"]

    st.markdown("### Final Cleaning Report")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Original Rows", f"{rep.original_rows:,}", icon="📥")
    with k2:
        render_kpi_card("Cleaned Rows", f"{rep.cleaned_rows:,}", f"Removed: {rep.rows_removed_total:,}", icon="✨")
    with k3:
        render_kpi_card("Missing Labels Excluded", f"{rep.missing_target_rows_removed:,}", icon="🏷️")
    with k4:
        render_kpi_card("Duplicates Removed", f"{rep.duplicates_removed:,}", f"Detected: {rep.duplicates_detected:,}", icon="♻️")
    with k5:
        total_invalid = sum(rep.non_numeric_cells_detected.values()) + sum(rep.impossible_cells_detected.values())
        render_kpi_card(
            "Invalid Cells Flagged",
            f"{total_invalid:,}",
            f"Impute in pipeline: {rep.total_feature_nans_for_imputation}",
            icon="⚠️",
        )

    st.plotly_chart(build_cleaning_flow_sankey(rep), use_container_width=True)

    tab_dec, tab_col, tab_out, tab_inv = st.tabs(
        [
            "Cleaning Decisions Explained",
            "Per-Column Missing & Invalid Audit",
            "IQR & Domain Outlier Summary",
            "Sample Flagged Invalid Records",
        ]
    )

    with tab_dec:
        st.dataframe(pd.DataFrame(rep.cleaning_decisions), use_container_width=True, hide_index=True)

    with tab_col:
        col_rows = []
        for col in FEATURE_COLUMNS + ["label"]:
            col_rows.append(
                {
                    "Column": col,
                    "Missing Before": rep.missing_values_per_column_before.get(col, 0),
                    "Non-Numeric Detected": rep.non_numeric_cells_detected.get(col, 0),
                    "Physically Impossible": rep.impossible_cells_detected.get(col, 0),
                    "Suspicious Outliers": rep.suspicious_cells_flagged.get(col, 0),
                    "NaNs Deferred to Train Imputer": rep.feature_nans_deferred_to_pipeline_imputer.get(col, 0),
                }
            )
        st.dataframe(pd.DataFrame(col_rows), use_container_width=True, hide_index=True)

    with tab_out:
        out_df = pd.DataFrame([vars(r) for r in rep.outlier_summary])
        st.dataframe(out_df, use_container_width=True, hide_index=True)
        st.info(
            "Note: Statistical outliers (1.5×IQR) are **not** automatically removed because different crops "
            "naturally require very different nutrient or rainfall regimes."
        )

    with tab_inv:
        if rep.invalid_sample_records.empty:
            st.success("No missing target labels, non-numeric feature values, or physically impossible entries were detected.")
        else:
            st.dataframe(rep.invalid_sample_records, use_container_width=True, hide_index=True)

    st.download_button(
        label="Download Cleaned Dataset (CSV)",
        data=cleaned_df.to_csv(index=False).encode("utf-8"),
        file_name="agroguide_cleaned_dataset.csv",
        mime="text/csv",
    )
    _render_next_step_cta("Next: Exploratory Data Analysis →", SECTIONS[3], key="clean_next_btn")


def render_eda(lang: str = "en") -> None:
    """Section 4: 8 required EDA visualizations with grounded observations."""
    render_section_header(
        t("eda_header", lang),
        "Eight interactive visualizations inspecting crop balance, soil nutrients, climate variables, correlations, and outliers.",
    )
    if not _require_dataset():
        return

    df: pd.DataFrame = st.session_state["cleaned_df"]
    if len(df) < 3:
        st.warning("At least 3 cleaned rows are needed to render meaningful EDA visualizations.")
        return

    tab_all, tab_dist, tab_corr, tab_crops = st.tabs(
        [
            "All 8 Visualizations (Full Scroll)",
            "Distributions (Crops, NPK, Temp, pH, Rain)",
            "Correlations & Outliers",
            "Feature Comparison Across Crops",
        ]
    )

    with tab_all:
        fig1, obs1 = plot_crop_distribution(df)
        st.plotly_chart(fig1, use_container_width=True, key="eda_all_1")
        st.markdown(obs1)
        st.divider()

        fig2, obs2 = plot_npk_distribution(df)
        st.plotly_chart(fig2, use_container_width=True, key="eda_all_2")
        st.markdown(obs2)
        st.divider()

        fig3, obs3 = plot_temp_humidity_distribution(df)
        st.plotly_chart(fig3, use_container_width=True, key="eda_all_3")
        st.markdown(obs3)
        st.divider()

        col_ph, col_rain = st.columns(2)
        with col_ph:
            fig4, obs4 = plot_ph_distribution(df)
            st.plotly_chart(fig4, use_container_width=True, key="eda_all_4")
            st.markdown(obs4)
        with col_rain:
            fig5, obs5 = plot_rainfall_distribution(df)
            st.plotly_chart(fig5, use_container_width=True, key="eda_all_5")
            st.markdown(obs5)
        st.divider()

        fig6_plotly, fig6_mpl, obs6 = plot_correlation_heatmap(df)
        corr_view = st.radio(
            "Correlation Heatmap Renderer",
            ["Interactive Plotly Heatmap", "Seaborn / Matplotlib Matrix"],
            horizontal=True,
            key="eda_corr_radio",
        )
        if corr_view == "Interactive Plotly Heatmap":
            st.plotly_chart(fig6_plotly, use_container_width=True, key="eda_all_6")
        else:
            st.pyplot(fig6_mpl)
        st.markdown(obs6)
        st.divider()

        selected_feat = st.selectbox(
            "Select Feature to Compare Across Crop Categories",
            options=FEATURE_COLUMNS,
            index=FEATURE_COLUMNS.index("rainfall"),
            format_func=lambda f: FEATURE_LABELS[f],
            key="eda_all_feat_select",
        )
        fig7, obs7 = plot_feature_across_crops(df, feature=selected_feat)
        st.plotly_chart(fig7, use_container_width=True, key="eda_all_7")
        st.markdown(obs7)
        st.divider()

        fig8, obs8 = plot_outlier_analysis(df)
        st.plotly_chart(fig8, use_container_width=True, key="eda_all_8")
        st.markdown(obs8)

    with tab_dist:
        f1, o1 = plot_crop_distribution(df)
        st.plotly_chart(f1, use_container_width=True, key="eda_t_1")
        st.markdown(o1)
        f2, o2 = plot_npk_distribution(df)
        st.plotly_chart(f2, use_container_width=True, key="eda_t_2")
        st.markdown(o2)
        f3, o3 = plot_temp_humidity_distribution(df)
        st.plotly_chart(f3, use_container_width=True, key="eda_t_3")
        st.markdown(o3)
        f4, o4 = plot_ph_distribution(df)
        st.plotly_chart(f4, use_container_width=True, key="eda_t_4")
        st.markdown(o4)
        f5, o5 = plot_rainfall_distribution(df)
        st.plotly_chart(f5, use_container_width=True, key="eda_t_5")
        st.markdown(o5)

    with tab_corr:
        fp, _, o6 = plot_correlation_heatmap(df)
        st.plotly_chart(fp, use_container_width=True, key="eda_t_6")
        st.markdown(o6)
        f8, o8 = plot_outlier_analysis(df)
        st.plotly_chart(f8, use_container_width=True, key="eda_t_8")
        st.markdown(o8)

    with tab_crops:
        tab_feat = st.selectbox(
            "Measurement to Compare",
            options=FEATURE_COLUMNS,
            index=FEATURE_COLUMNS.index("N"),
            format_func=lambda f: FEATURE_LABELS[f],
            key="eda_tab_feat_select",
        )
        f7, o7 = plot_feature_across_crops(df, feature=tab_feat)
        st.plotly_chart(f7, use_container_width=True, key="eda_t_7")
        st.markdown(o7)

    _render_next_step_cta("Next: Train ML Models →", SECTIONS[4], key="eda_next_btn")


def render_ml_models(lang: str = "en") -> None:
    """Section 5: Configure and train Dummy, Decision Tree, and Random Forest pipelines."""
    render_section_header(
        t("ml_header", lang),
        "Trains three Scikit-learn Pipelines (Dummy Baseline, Decision Tree, Random Forest) using stratified splitting and train-only preprocessing.",
    )
    if not _require_dataset():
        return

    cleaned_df: pd.DataFrame = st.session_state["cleaned_df"]
    render_clean_html(
        """
        <div class="agro-card">
            <strong>Leak-Free Pipeline Architecture:</strong>
            <ol>
                <li><strong>Target &amp; Features:</strong> Predict crop label from 7 soil &amp; climate measurements (Nitrogen, Phosphorus, Potassium, Temperature, Humidity, Soil pH, Rainfall).</li>
                <li><strong>Stratified Split:</strong> Preserves crop class proportions across Training and Held-Out Test sets.</li>
                <li><strong>Train-Only Fit:</strong> Label encoding, median imputation, and feature scaling are fitted strictly on training data.</li>
                <li><strong>Models:</strong> Dummy Classifier (baseline) &bull; Decision Tree Classifier &bull; Random Forest Classifier.</li>
            </ol>
        </div>
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        test_ratio = st.slider("Held-Out Test Size", min_value=0.15, max_value=0.35, value=TEST_SIZE, step=0.05)
    with c2:
        dt_depth_opt = st.selectbox("Decision Tree Max Depth", ["None (Unbounded)", 5, 8, 12, 16, 20], index=0)
        dt_max_depth = None if dt_depth_opt == "None (Unbounded)" else int(dt_depth_opt)
    with c3:
        rf_n_est = st.slider("Random Forest Trees", min_value=50, max_value=400, value=200, step=50)
    with c4:
        rf_depth_opt = st.selectbox("Random Forest Max Depth", ["None (Unbounded)", 8, 12, 16, 20], index=0)
        rf_max_depth = None if rf_depth_opt == "None (Unbounded)" else int(rf_depth_opt)

    if st.button("Train & Compare All 3 Models", type="primary", use_container_width=True):
        with st.spinner("Training Scikit-learn pipelines and running Stratified Cross-Validation..."):
            try:
                bundle = train_and_evaluate_models(
                    cleaned_df=cleaned_df,
                    test_size=test_ratio,
                    random_state=RANDOM_STATE,
                    dt_max_depth=dt_max_depth,
                    rf_n_estimators=rf_n_est,
                    rf_max_depth=rf_max_depth,
                )
                saved_path = save_training_bundle(bundle, output_dir=MODEL_ARTIFACTS_DIR)
                _load_cached_joblib_bundle.clear()
                st.session_state["training_bundle"] = bundle
                st.session_state["saved_bundle_path"] = saved_path
                st.session_state["feature_importance_cache"] = {}
                st.session_state["last_recommendation"] = None
                st.session_state["rec_inputs_initialized"] = False
                st.success(f"All 3 models trained and persisted via Joblib to `{saved_path}`!")
            except Exception as exc:
                logger.error("Model training failed: %s", exc, exc_info=True)
                st.error(f"Model training failed: {exc}")

    bundle: Optional[TrainingBundle] = st.session_state["training_bundle"]
    if bundle is not None:
        for w in bundle.warnings:
            st.warning(w)

        s = bundle.split_info
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Training Rows", f"{s['train_rows']:,}", f"Stratified: {s['stratified']}", icon="🧪")
        with k2:
            render_kpi_card("Held-Out Test Rows", f"{s['test_rows']:,}", f"Ratio: {s['test_size_ratio']:.1%}", icon="🎯")
        with k3:
            render_kpi_card("Crop Classes", f"{s['num_classes']}", f"CV Folds: {s['cv_folds']}", icon="🌾")
        with k4:
            best = bundle.models[bundle.best_model_name]
            render_kpi_card("Selected Best Model", bundle.best_model_name.replace(" Classifier", ""), f"Macro F1: {best.macro_f1:.4f}", icon="🏆")

        st.markdown("### Quick Summary of Trained Models")
        st.dataframe(build_comparison_table(bundle), use_container_width=True, hide_index=True)

        saved_path = st.session_state.get("saved_bundle_path")
        if saved_path and os.path.exists(saved_path):
            with open(saved_path, "rb") as f:
                st.download_button(
                    label="Download Trained Joblib Model Bundle (.joblib)",
                    data=f.read(),
                    file_name="agroguide_model_bundle.joblib",
                    mime="application/octet-stream",
                )
        _render_next_step_cta("Next: Model Evaluation →", SECTIONS[5], key="ml_next_btn")


def render_model_evaluation(lang: str = "en") -> None:
    """Section 6: Evaluation metrics, comparison charts, confusion matrices, and downloadable report."""
    render_section_header(
        t("eval_header", lang),
        "Compares Dummy, Decision Tree, and Random Forest on held-out test data using Macro F1-score as the primary selection criterion.",
    )
    if not _require_models():
        return

    bundle: TrainingBundle = st.session_state["training_bundle"]
    best = bundle.models[bundle.best_model_name]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Selected Best Model", bundle.best_model_name.replace(" Classifier", ""), "Selected by Macro F1", icon="🏆")
    with k2:
        render_kpi_card("Macro F1-Score", f"{best.macro_f1:.4f}", "Primary selection metric", icon="⚖️")
    with k3:
        render_kpi_card("Held-Out Accuracy", f"{best.test_accuracy:.4f}", f"Train Acc: {best.train_accuracy:.4f}", icon="🎯")
    with k4:
        render_kpi_card("Macro Precision / Recall", f"{best.macro_precision:.3f} / {best.macro_recall:.3f}", icon="📐")

    st.markdown("### Model Comparison Table")
    st.dataframe(build_comparison_table(bundle), use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(plot_model_comparison_bar(bundle), use_container_width=True)
    with c_right:
        st.plotly_chart(plot_generalization_gap(bundle), use_container_width=True)

    st.markdown(generate_model_comparison_explanation(bundle))
    st.divider()

    st.markdown("### Detailed Confusion Matrix & Classification Report")
    col_sel, col_norm = st.columns([2, 1])
    with col_sel:
        inspect_model = st.selectbox(
            "Select Model to Inspect",
            options=list(bundle.models.keys()),
            index=list(bundle.models.keys()).index(bundle.best_model_name),
        )
    with col_norm:
        norm_cm = st.checkbox("Normalize Confusion Matrix (%)", value=False)

    mod_res = bundle.models[inspect_model]
    st.plotly_chart(
        plot_confusion_matrix(mod_res, bundle.class_names, normalize=norm_cm),
        use_container_width=True,
    )

    with st.expander(f"Full Per-Crop Classification Report – {inspect_model}", expanded=True):
        st.dataframe(mod_res.classification_rep_df, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Download Complete Analysis Report")
    imp_cache = st.session_state["feature_importance_cache"]
    imp_df = imp_cache.get(bundle.best_model_name)
    if imp_df is None:
        imp_df = compute_feature_importance(bundle, bundle.best_model_name)
        imp_cache[bundle.best_model_name] = imp_df

    report_md = generate_analysis_report_markdown(
        dataset_name=st.session_state["dataset_name"] or "Uploaded CSV",
        metadata=st.session_state["dataset_metadata"],
        audit=st.session_state["audit_report"],
        cleaning=st.session_state["cleaning_report"],
        bundle=bundle,
        feature_importance_df=imp_df,
    )
    dl_md, dl_pdf = st.columns(2)
    with dl_md:
        st.download_button(
            label="Download Full Analysis Report (Markdown .md)",
            data=report_md.encode("utf-8"),
            file_name="agroguide_analysis_report.md",
            mime="text/markdown",
            type="primary",
            use_container_width=True,
        )
    with dl_pdf:
        st.download_button(
            label="Download Smart PDF Report (.pdf)",
            data=_build_smart_pdf_bytes(bundle, st.session_state.get("last_recommendation")),
            file_name="agroguide_smart_report.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="eval_smart_pdf_dl",
        )
    _render_next_step_cta("Next: Crop Recommendation →", SECTIONS[6], key="eval_next_btn")


def _clear_recommendation_inputs() -> None:
    """Callback to clear all 7 crop recommendation inputs and previous result."""
    for key in ("rec_n", "rec_p", "rec_k", "rec_temp", "rec_hum", "rec_ph", "rec_rain"):
        st.session_state[key] = None
    st.session_state["farmer_name"] = ""
    st.session_state["plot_name"] = ""
    st.session_state["last_recommendation"] = None


def _fill_median_recommendation_inputs(medians: Dict[str, float]) -> None:
    """Callback to populate the 7 input fields with training medians."""
    mapping = {
        "rec_n": "N",
        "rec_p": "P",
        "rec_k": "K",
        "rec_temp": "temperature",
        "rec_hum": "humidity",
        "rec_ph": "ph",
        "rec_rain": "rainfall",
    }
    for state_key, col in mapping.items():
        st.session_state[state_key] = medians.get(col)
    st.session_state["rec_inputs_initialized"] = True


def render_crop_recommendation(lang: str = "en") -> None:
    """Section 7: Precision agritech input form, validation, Clear/Reset, top-3 podium, and nutrient profile."""
    render_section_header(
        t("rec_header", lang),
        t("rec_sub", lang),
    )
    active_bundle = _get_active_inference_bundle()
    if active_bundle is None:
        _require_models()
        return

    is_live_bundle = isinstance(active_bundle, TrainingBundle)
    if is_live_bundle:
        model_options = list(active_bundle.models.keys())
        best_model_name = active_bundle.best_model_name
    else:
        model_options = list(active_bundle["pipelines"].keys())
        best_model_name = active_bundle["best_model_name"]
        num_cls = len(active_bundle.get("class_names", []))
        st.info(
            f"Using persisted Joblib model bundle (**{best_model_name}**, **{num_cls}** crop classes) "
            "automatically restored from disk. Upload a CSV in Section 2 if you wish to retrain or view full EDA."
        )

    medians = get_bundle_medians(active_bundle)
    if not st.session_state.get("rec_inputs_initialized", False):
        _fill_median_recommendation_inputs(medians)

    f_meta1, f_meta2 = st.columns(2)
    with f_meta1:
        farmer_name = st.text_input(
            t("farmer_name_label", lang),
            key="farmer_name",
            placeholder=t("farmer_name_ph", lang),
        )
    with f_meta2:
        plot_name = st.text_input(
            t("plot_name_label", lang),
            key="plot_name",
            placeholder=t("plot_name_ph", lang),
        )

    col_soil, col_clim = st.columns(2)
    with col_soil:
        st.markdown(f"#### {t('soil_header', lang)}")
        s1, s2 = st.columns(2)
        with s1:
            n_val = st.number_input(get_feature_label("N", lang), min_value=-100.0, max_value=600.0, step=1.0, key="rec_n", placeholder="0 – 500")
            k_val = st.number_input(get_feature_label("K", lang), min_value=-100.0, max_value=600.0, step=1.0, key="rec_k", placeholder="0 – 500")
        with s2:
            p_val = st.number_input(get_feature_label("P", lang), min_value=-100.0, max_value=600.0, step=1.0, key="rec_p", placeholder="0 – 500")
            ph_val = st.number_input(get_feature_label("ph", lang), min_value=-1.0, max_value=15.0, step=0.1, key="rec_ph", placeholder="0.0 – 14.0")

    with col_clim:
        st.markdown(f"#### {t('climate_header', lang)}")
        m1, m2 = st.columns(2)
        with m1:
            temp_val = st.number_input(get_feature_label("temperature", lang), min_value=-60.0, max_value=70.0, step=0.5, key="rec_temp", placeholder="-50 – 65")
            rain_val = st.number_input(get_feature_label("rainfall", lang), min_value=-50.0, max_value=6000.0, step=5.0, key="rec_rain", placeholder="0 – 5000")
        with m2:
            hum_val = st.number_input(get_feature_label("humidity", lang), min_value=-10.0, max_value=110.0, step=1.0, key="rec_hum", placeholder="0 – 100")
            model_choice = st.selectbox(
                t("model_select_label", lang),
                options=model_options,
                index=model_options.index(best_model_name) if best_model_name in model_options else 0,
                key="rec_model_choice",
            )

    btn_pred, btn_fill, btn_clear = st.columns([2, 1, 1])
    with btn_pred:
        submitted = st.button(t("btn_predict", lang), type="primary", use_container_width=True, key="rec_submit_btn")
    with btn_fill:
        st.button(
            t("btn_fill", lang),
            use_container_width=True,
            key="rec_fill_btn",
            on_click=_fill_median_recommendation_inputs,
            args=(medians,),
        )
    with btn_clear:
        st.button(
            t("btn_clear", lang),
            use_container_width=True,
            key="rec_clear_btn",
            on_click=_clear_recommendation_inputs,
        )

    if submitted:
        user_inputs = {
            "N": n_val,
            "P": p_val,
            "K": k_val,
            "temperature": temp_val,
            "humidity": hum_val,
            "ph": ph_val,
            "rainfall": rain_val,
        }
        with st.spinner(t("spinner_predict", lang)):
            res = recommend_crop(active_bundle, user_inputs, model_name=model_choice, top_k=3)
            st.session_state["last_recommendation"] = res

    res = st.session_state.get("last_recommendation")
    if res is None:
        return

    if not res.is_valid:
        st.error("Prediction Blocked — Please provide valid values for all 7 required measurements:")
        for err in res.validation_errors:
            st.markdown(f"- {err}")
        return

    for warn in res.validation_warnings:
        st.warning(warn)

    status_badge = t("status_ok", lang) if not res.validation_warnings else t("status_warn", lang)
    top_score_text = (
        f"{t('rel_score', lang)}: {res.top_suggestions[0].model_score * 100:.1f}%"
        if res.supports_scores
        else "Class Score Not Supported by Estimator"
    )
    crop_icon, crop_family = get_crop_visual(res.predicted_crop)
    crop_display = format_crop_name(res.predicted_crop, lang)
    saved_farmer = str(farmer_name or "").strip()
    saved_plot = str(plot_name or "").strip()
    advisory_for = ""
    if saved_farmer or saved_plot:
        who = html.escape(" • ".join(p for p in [saved_farmer, saved_plot] if p))
        advisory_for = f'<div style="font-size:0.86rem; font-weight:700; color:#1B4332; margin-top:0.3rem;">👨‍🌾 Field Advisory for: {who}</div>'

    render_clean_html(
        f"""
        <div class="agro-prediction-banner">
            <span class="agro-badge-ok">{html.escape(status_badge)}</span>
            <span class="agro-badge" style="margin-left:0.35rem;">Model: {html.escape(res.model_used)}</span>
            <span class="agro-badge" style="background:#2D6A4F; margin-left:0.35rem;">{html.escape(crop_family)}</span>
            {advisory_for}
            <div style="margin-top:0.45rem; color:#2D6A4F; font-weight:700;">{html.escape(t("primary_crop_label", lang))}</div>
            <div class="agro-prediction-crop">{crop_icon} {html.escape(crop_display)}</div>
            <div style="color:#1B4332; font-size:0.95rem;">{html.escape(top_score_text)} &bull; <em>{html.escape(t("score_disclaimer", lang))}</em></div>
        </div>
        """
    )

    if res.nutrient_comparison:
        in_iqr = [r.display_name for r in res.nutrient_comparison if r.empirical_status.startswith("Within")]
        out_iqr = [f"{r.display_name} ({r.empirical_status})" for r in res.nutrient_comparison if not r.empirical_status.startswith("Within")]
        render_clean_html(
            f"""
            <div class="agro-card">
                <strong>🌾 Farmer-Friendly Field Check ({html.escape(crop_display)}):</strong>
                <ul>
                    <li><strong>Measurements Inside Typical Crop Range (Q1–Q3):</strong> {html.escape(', '.join(in_iqr)) if in_iqr else 'None — review deviations below'}</li>
                    <li><strong>Measurements Outside Typical Crop IQR:</strong> {html.escape(', '.join(out_iqr)) if out_iqr else 'All 7 inputs fall comfortably within the crop training IQR.'}</li>
                </ul>
            </div>
            """
        )

    st.markdown(f"### {t('top3_heading', lang)}")
    render_top3_podium(res.top_suggestions, res.supports_scores, lang=lang)

    c_top, c_inp = st.columns([1.25, 1])
    with c_top:
        if res.supports_scores:
            st.plotly_chart(plot_top_suggestions(res), use_container_width=True)
        else:
            st.info("The selected model does not expose probability/score estimates for top-3 ranking.")
    with c_inp:
        st.markdown(f"#### {t('submitted_inputs', lang)}")
        inp_df = pd.DataFrame(
            [
                {
                    "Measurement": get_feature_label(k, lang),
                    "Your Value": f"{v:.2f} {FEATURE_UNITS[k]}",
                }
                for k, v in res.inputs.items()
            ]
        )
        st.dataframe(inp_df, use_container_width=True, hide_index=True)

    st.markdown(f"### {t('empirical_heading', lang)}")
    profile_fig = plot_user_vs_crop_profile(active_bundle, res)
    if profile_fig is not None and res.nutrient_comparison:
        st.caption(
            "Compares your inputs directly against the observed training distribution for the predicted crop "
            "(no invented soil-health scores or unverified thresholds)."
        )
        st.plotly_chart(profile_fig, use_container_width=True)
        comp_rows = [
            {
                "Measurement": row.display_name,
                "Your Input": row.user_value,
                "Unit": row.unit,
                "Dataset Median": row.dataset_median,
                f"{res.predicted_crop} Median": row.crop_median,
                f"{res.predicted_crop} IQR (Q1–Q3)": row.crop_q1_q3,
                "Empirical Observation": row.empirical_status,
            }
            for row in res.nutrient_comparison
        ]
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
    else:
        st.info(
            "Per-crop IQR comparison charts are available after uploading or training on a dataset in Sections 2 & 5 "
            "(the loaded legacy Joblib bundle contains trained pipelines for direct prediction)."
        )

    if is_live_bundle:
        imp_cache = st.session_state["feature_importance_cache"]
        if res.model_used not in imp_cache:
            imp_cache[res.model_used] = compute_feature_importance(active_bundle, res.model_used)
        imp_df = imp_cache[res.model_used]
        top_feats = ", ".join(f"**{r['Display Name']}**" for _, r in imp_df.head(3).iterrows())
        st.info(
            f"**Model Feature Context:** Globally, `{res.model_used}` relies most strongly on {top_feats} "
            "when distinguishing crop categories in this dataset."
        )
    else:
        pipe = active_bundle["pipelines"].get(res.model_used)
        clf = pipe.named_steps.get("classifier") if pipe is not None else None
        if clf is not None and hasattr(clf, "feature_importances_"):
            imp_pairs = sorted(
                zip(active_bundle["feature_names"], clf.feature_importances_),
                key=lambda x: x[1],
                reverse=True,
            )[:3]
            top_feats = ", ".join(f"**{FEATURE_LABELS.get(f, f)}**" for f, _ in imp_pairs)
            st.info(
                f"**Model Feature Context:** `{res.model_used}` weights {top_feats} most strongly across tree splits."
            )

    st.divider()
    st.markdown("### Additional Crop Intelligence & Insights")
    tab_why, tab_cmp, tab_soil = st.tabs(
        ["🔍 Why This Crop?", "⚖️ Crop Comparison (Top 3)", "🌱 Soil Health Insights"]
    )
    with tab_why:
        render_why_this_crop(
            active_bundle,
            res,
            feature_importance_df=imp_df if is_live_bundle else None,
        )
    with tab_cmp:
        render_crop_comparison(active_bundle, res)
    with tab_soil:
        render_soil_health_insights(
            result=res,
            audit_report=st.session_state.get("audit_report"),
            cleaning_report=st.session_state.get("cleaning_report"),
        )

    render_agronomic_disclaimer(lang=lang)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Download Prediction Result (CSV)",
            data=generate_prediction_csv(res),
            file_name="agroguide_prediction_result.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Download Prediction Summary (Markdown)",
            data=generate_prediction_markdown(
                res,
                farmer_name=st.session_state.get("farmer_name", ""),
                plot_name=st.session_state.get("plot_name", ""),
            ).encode("utf-8"),
            file_name="agroguide_prediction_summary.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="Download Smart PDF Report (.pdf)",
            data=_build_smart_pdf_bytes(active_bundle, res),
            file_name="agroguide_smart_report.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="rec_smart_pdf_dl",
        )


def render_feature_importance(lang: str = "en") -> None:
    """Section 8: Feature importance ranking, permutation importance, and non-causation explanation."""
    render_section_header(
        t("xai_header", lang),
        "Understand which soil and climate measurements carry the highest predictive weight in the trained classifier.",
    )
    if not _require_models():
        return

    bundle: TrainingBundle = st.session_state["training_bundle"]
    model_names = list(bundle.models.keys())
    default_idx = model_names.index(bundle.best_model_name)
    chosen_model = st.selectbox("Select Trained Model to Explain", options=model_names, index=default_idx)

    imp_cache = st.session_state["feature_importance_cache"]
    if chosen_model not in imp_cache:
        with st.spinner("Computing feature & permutation importance on held-out test set..."):
            imp_cache[chosen_model] = compute_feature_importance(bundle, chosen_model)

    df_imp: pd.DataFrame = imp_cache[chosen_model]

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_feature_importance(df_imp, chosen_model), use_container_width=True)
    with c2:
        st.plotly_chart(plot_permutation_importance(df_imp, chosen_model), use_container_width=True)

    st.markdown("### Ranked Feature Importance Table")
    st.dataframe(df_imp, use_container_width=True, hide_index=True)

    st.markdown(explain_feature_importance_behavior(df_imp, chosen_model))


def render_about_limitations(lang: str = "en") -> None:
    """Section 9: Responsible AI, dataset limitations, metadata, and 5-tier architecture."""
    render_section_header(
        t("about_header", lang),
        "Responsible Machine Learning communication for DATATHON 2026 Agriculture.",
    )

    render_clean_html(
        """
        <div class="agro-card">
            <h3>Mandatory Dataset Limitations &amp; Responsible Use</h3>
            <ul>
                <li><strong>Geographic Representativeness:</strong> The dataset may not represent every agro-climatic zone, altitude, or regional soil taxonomy.</li>
                <li><strong>Unmeasured Agronomic Factors:</strong> Critical determinants such as soil texture (sand/silt/clay), organic carbon, micronutrients (Zn, Fe, B), drainage, irrigation availability, sowing season, seed varieties/hybrids, pest/disease pressure, and local market prices are <strong>not</strong> captured.</li>
                <li><strong>Historical Patterns &ne; Future Yield:</strong> ML classifiers learn statistical associations from historical labelled samples; they cannot guarantee germination, yield volume, or profitability under changing weather.</li>
                <li><strong>Suggestions, Not Prescriptions:</strong> Model outputs are exploratory decision-support suggestions, <strong>not</strong> verified agronomic advice.</li>
                <li><strong>Local Validation Essential:</strong> Always perform accredited local soil laboratory testing and consult qualified agronomists or agricultural extension officers before committing field resources.</li>
            </ul>
        </div>
        """
    )

    meta = st.session_state["dataset_metadata"]
    st.markdown("### Documented Dataset Metadata")
    meta_df = pd.DataFrame(
        [
            {"Field": "Source", "Details": meta.get("source", "")},
            {"Field": "Uploader / Custodian", "Details": meta.get("uploader", "")},
            {"Field": "Version", "Details": meta.get("version", "")},
            {"Field": "Licence", "Details": meta.get("licence", "")},
            {"Field": "Features", "Details": meta.get("features", "")},
            {"Field": "Limitations", "Details": meta.get("limitations", "")},
        ]
    )
    st.dataframe(meta_df, use_container_width=True, hide_index=True)

    st.markdown("### 5-Tier System Architecture Blueprint")
    _render_architecture_panel("about")


def render_auto_crop_recommendation(lang: str = "en") -> None:
    """Zero-manual-input automatic crop recommendation from trained model baseline, active dataset, or field CSV."""
    render_section_header(
        t("auto_header", lang),
        t("auto_sub", lang),
    )

    active_bundle = _get_active_inference_bundle()
    if active_bundle is None:
        st.error(t("auto_no_model", lang))
        return

    is_live = isinstance(active_bundle, TrainingBundle)
    best_model_name = active_bundle.best_model_name if is_live else active_bundle["best_model_name"]
    num_classes = len(active_bundle.class_names if is_live else active_bundle.get("class_names", []))

    render_clean_html(
        f"""
        <div class="agro-card">
            <span class="agro-badge-ok">⚡ Automatic ML Inference Active</span>
            <span class="agro-badge" style="margin-left:0.35rem;">Model: {html.escape(best_model_name)}</span>
            <span class="agro-badge" style="background:#2D6A4F; margin-left:0.35rem;">{num_classes} Crops</span>
            <div style="margin-top:0.5rem; font-size:0.88rem; color:#3F5A4D;">
                {html.escape(t("auto_pattern_note", lang))}
            </div>
        </div>
        """
    )

    # 1. Automatic Baseline Profile Recommendation (always ready with zero manual typing)
    st.markdown(f"### {t('auto_baseline_heading', lang)}")
    base_res = recommend_baseline_automatically(active_bundle)
    if base_res.is_valid:
        render_auto_rank_cards(base_res.top_suggestions, base_res.supports_scores, lang=lang)
        with st.expander("Learned Training Median Parameters Used Automatically", expanded=False):
            base_df = pd.DataFrame(
                [
                    {"Parameter": get_feature_label(k, lang), "Learned Median": f"{v:.2f} {FEATURE_UNITS[k]}"}
                    for k, v in base_res.inputs.items()
                ]
            )
            st.dataframe(base_df, use_container_width=True, hide_index=True)

        st.markdown("### Additional Crop Intelligence & Insights")
        auto_why, auto_cmp, auto_soil = st.tabs(
            ["🔍 Why This Crop?", "⚖️ Crop Comparison (Top 3)", "🌱 Soil Health Insights"]
        )
        with auto_why:
            render_why_this_crop(active_bundle, base_res)
        with auto_cmp:
            render_crop_comparison(active_bundle, base_res)
        with auto_soil:
            render_soil_health_insights(
                result=base_res,
                audit_report=st.session_state.get("audit_report"),
                cleaning_report=st.session_state.get("cleaning_report"),
            )

    st.divider()

    # 2. Automatic Batch Field Recommendations (auto-runs on uploaded Field CSV or active dataset split)
    st.markdown(f"### {t('auto_batch_heading', lang)}")
    field_csv = st.file_uploader(
        "Upload Field Measurements CSV for Automatic Batch Recommendation (N, P, K, temperature, humidity, ph, rainfall — label optional)",
        type=["csv"],
        key="auto_field_csv_uploader",
    )

    source_df: Optional[pd.DataFrame] = None
    source_desc = ""
    if field_csv is not None:
        raw_field_df, read_err = read_csv_safely(field_csv)
        if read_err is not None or raw_field_df is None:
            st.error(f"Could not read uploaded Field CSV: {read_err}")
        else:
            source_df = raw_field_df
            source_desc = f"Uploaded Field CSV (`{field_csv.name}`)"
    elif is_live:
        source_df = active_bundle.X_test
        source_desc = "Held-Out Test Split from Active Dataset"
    elif st.session_state.get("cleaned_df") is not None:
        source_df = st.session_state["cleaned_df"]
        source_desc = f"Cleaned Dataset (`{st.session_state.get('dataset_name')}`)"

    if source_df is not None:
        batch_res = recommend_batch_automatically(active_bundle, source_df)
        if not batch_res.is_valid:
            for err in batch_res.errors:
                st.error(err)
        else:
            st.caption(f"Automatically scored **{batch_res.valid_rows:,}** valid field record(s) from {source_desc}.")
            for w in batch_res.warnings:
                st.warning(w)

            c_sum, c_chart = st.columns([1, 1.35])
            with c_sum:
                st.dataframe(batch_res.summary_df, use_container_width=True, hide_index=True)
            with c_chart:
                fig_auto = px.bar(
                    batch_res.summary_df.sort_values("Field Records", ascending=True),
                    x="Field Records",
                    y="Recommended Crop",
                    orientation="h",
                    color="Field Records",
                    color_continuous_scale=["#A7F3D0", "#065F46"],
                    title="Automatic Recommended Crop Distribution",
                )
                fig_auto.update_layout(coloraxis_showscale=False, paper_bgcolor="white", plot_bgcolor="#F9FCFA", height=360)
                st.plotly_chart(fig_auto, use_container_width=True)

            with st.expander("Per-Record Automatic Recommendations (Top-3 Crops & Scores)", expanded=True):
                st.dataframe(batch_res.predictions_df.head(100), use_container_width=True, hide_index=True)

            st.download_button(
                label="Download Automatic Crop Recommendations (CSV)",
                data=batch_res.predictions_df.to_csv(index=False).encode("utf-8"),
                file_name="agroguide_auto_recommendations.csv",
                mime="text/csv",
                type="primary",
            )
    else:
        st.info(
            "Upload a Field Measurements CSV above (or load a dataset in Section 2) to automatically score multiple field plots at once."
        )

    render_agronomic_disclaimer(lang=lang)
    st.download_button(
        label="Download Smart PDF Report (.pdf)",
        data=_build_smart_pdf_bytes(active_bundle, base_res if base_res.is_valid else st.session_state.get("last_recommendation")),
        file_name="agroguide_smart_report.pdf",
        mime="application/pdf",
        key="auto_smart_pdf_dl",
    )


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    _init_session_state()

    with st.sidebar:
        lang = st.session_state.get("ui_lang", "en")
        render_sidebar_farmer_card(lang=lang)
        lang = st.selectbox(
            t("lang_label", lang),
            options=list(SUPPORTED_LANGUAGES.keys()),
            format_func=lambda code: SUPPORTED_LANGUAGES[code],
            key="ui_lang",
        )
        selected_section = st.radio(
            "Navigation",
            options=SECTIONS,
            format_func=lambda s: get_section_title(s, lang),
            key="nav_section",
            label_visibility="collapsed",
        )
        st.divider()
        if st.session_state["dataset_name"]:
            st.success(f"Dataset: `{st.session_state['dataset_name']}`")
            if st.session_state["cleaning_report"]:
                st.caption(f"Cleaned rows: **{st.session_state['cleaning_report'].cleaned_rows:,}**")
        else:
            st.warning("No dataset loaded yet.")

        active_b = _get_active_inference_bundle()
        if st.session_state["training_bundle"]:
            b: TrainingBundle = st.session_state["training_bundle"]
            st.info(
                f"Best Model: **{b.best_model_name.replace(' Classifier', '')}**\n\n"
                f"Macro F1: **{b.models[b.best_model_name].macro_f1:.4f}**"
            )
        elif active_b is not None:
            st.info(
                f"Saved Model Ready: **{active_b['best_model_name'].replace(' Classifier', '')}**\n\n"
                f"Classes: **{len(active_b.get('class_names', []))}**"
            )
        st.divider()
        st.caption(t("sidebar_disclaimer", lang))

    render_hero_banner(
        title=t("hero_title", lang),
        subtitle=t("hero_subtitle", lang),
        status_pill=t("hero_pill_1", lang),
        lang=lang,
    )
    _render_top_navbar(selected_section, lang=lang)
    render_pipeline_stepper(
        has_dataset=st.session_state["audit_report"] is not None,
        has_clean=st.session_state["cleaned_df"] is not None,
        has_models=active_b is not None,
        has_recommendation=st.session_state["last_recommendation"] is not None,
        current_section=selected_section,
        lang=lang,
    )

    if selected_section == SECTIONS[0]:
        render_home(lang=lang)
    elif selected_section == SECTIONS[1]:
        render_dataset_upload(lang=lang)
    elif selected_section == SECTIONS[2]:
        render_data_cleaning(lang=lang)
    elif selected_section == SECTIONS[3]:
        render_eda(lang=lang)
    elif selected_section == SECTIONS[4]:
        render_ml_models(lang=lang)
    elif selected_section == SECTIONS[5]:
        render_model_evaluation(lang=lang)
    elif selected_section == SECTIONS[6]:
        render_crop_recommendation(lang=lang)
    elif selected_section == SECTIONS[7]:
        render_feature_importance(lang=lang)
    elif selected_section == SECTIONS[8]:
        render_about_limitations(lang=lang)
    elif selected_section == SECTIONS[9]:
        render_auto_crop_recommendation(lang=lang)

    st.divider()
    with st.expander("🤖 AgroGuide AI Assistant — Ask About Soil, Crops & Model Results", expanded=False):
        render_agroguide_assistant(
            {
                "dataset_name": st.session_state.get("dataset_name"),
                "audit_report": st.session_state.get("audit_report"),
                "cleaning_report": st.session_state.get("cleaning_report"),
                "training_bundle": st.session_state.get("training_bundle"),
                "persisted_bundle": _get_persisted_bundle(),
                "last_recommendation": st.session_state.get("last_recommendation"),
            }
        )


if __name__ == "__main__":
    main()
