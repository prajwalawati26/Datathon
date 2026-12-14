"""Smoke tests verifying app.py compilation, imports, section wiring, and PNG graph generation."""

import py_compile
from pathlib import Path

from scripts.generate_project_graphs import export_dataset_and_model_graphs, main as graphs_main
from src.farmer_visuals import build_farmer_field_svg, get_crop_visual
from src.i18n import (
    SECTION_KEYS,
    SUPPORTED_LANGUAGES,
    TRANSLATIONS,
    format_crop_name,
    get_feature_label,
    get_section_title,
    get_top_nav_label,
    t,
)
from src.project_graphs import build_architecture_plotly_graph, export_architecture_diagram_png
from tests.test_ml_pipeline import _make_separable_crop_fixture

ROOT = Path(__file__).resolve().parent.parent


def test_app_compiles_and_exposes_auto_recommendation_section():
    app_path = ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)

    import app

    assert len(app.SECTIONS) == 10
    assert "⚡ Auto Crop Recommendation" in app.SECTIONS
    assert not hasattr(app, "render_quick_crop_recommendation")
    assert callable(app.render_auto_crop_recommendation)
    assert callable(app.main)


def test_generate_project_graphs_handles_missing_csv_gracefully(tmp_path):
    missing_csv = tmp_path / "does_not_exist.csv"
    exit_code = graphs_main(["--csv", str(missing_csv), "--out", str(tmp_path)])
    assert exit_code == 1
    assert (tmp_path / "agroguide_architecture_pipeline.png").exists()


def test_project_graphs_plotly_and_png_exports(tmp_path):
    fig = build_architecture_plotly_graph()
    assert fig is not None

    arch_png = export_architecture_diagram_png(str(tmp_path / "arch.png"))
    assert Path(arch_png).exists() and Path(arch_png).stat().st_size > 1000

    # Export dataset + model graphs from fixture CSV
    csv_path = tmp_path / "fixture.csv"
    _make_separable_crop_fixture(n_per_class=20).to_csv(csv_path, index=False)
    export_dataset_and_model_graphs(str(csv_path), out_dir=str(tmp_path))

    for fname in [
        "crop_distribution.png",
        "feature_correlation_heatmap.png",
        "model_comparison.png",
        "feature_importance.png",
        "confusion_matrix_best_model.png",
    ]:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 1000


def test_farmer_visuals_svg_and_crop_catalog():
    svg_html = build_farmer_field_svg()
    assert "<svg" in svg_html and "SOIL NUTRIENTS" in svg_html
    icon, cat = get_crop_visual("rice")
    assert icon == "🌾" and "Cereal" in cat
    icon_unknown, cat_unknown = get_crop_visual("custom_millet")
    assert icon_unknown == "🌱" and cat_unknown == "Agricultural Crop"


def test_i18n_translations_cover_english_kannada_and_hindi():
    assert set(SUPPORTED_LANGUAGES.keys()) == {"en", "kn", "hi"}
    en_keys = set(TRANSLATIONS["en"].keys())
    for lang in ("kn", "hi"):
        assert set(TRANSLATIONS[lang].keys()) == en_keys
        for sec in SECTION_KEYS:
            assert get_section_title(sec, lang)
            assert get_top_nav_label(sec, lang)
        for feat in ("N", "P", "K", "temperature", "humidity", "ph", "rainfall"):
            assert get_feature_label(feat, lang)

    assert "ಭತ್ತ" in format_crop_name("rice", "kn")
    assert "धान" in format_crop_name("rice", "hi")
    assert format_crop_name("rice", "en") == "Rice"
    assert t("hero_title", "kn") == "ಸ್ಮಾರ್ಟ್ ಬೆಳೆ ಶಿಫಾರಸು ವ್ಯವಸ್ಥೆ"
    assert t("hero_title", "hi") == "स्मार्ट फसल अनुशंसा प्रणाली"
