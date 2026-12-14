"""Configuration constants, schema definitions, column aliases, and validation ranges."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

APP_TITLE = "AgroGuide – Smart Crop Recommendation System"
APP_SUBTITLE = "DATATHON 2026 | Explainable Machine Learning Prototype for Soil & Climate Crop Suitability"

FEATURE_COLUMNS: List[str] = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]

TARGET_COLUMN: str = "label"

EXPECTED_COLUMNS: List[str] = FEATURE_COLUMNS + [TARGET_COLUMN]

# Reasonable column-name variations normalized via lowercase + stripped/collapsed underscores
COLUMN_ALIASES: Dict[str, List[str]] = {
    "N": ["n", "nitrogen", "n_content", "soil_n", "nitrogen_ratio", "n_ppm", "n_kg_ha"],
    "P": ["p", "phosphorus", "phosphorous", "p_content", "soil_p", "phosphorus_ratio", "p_ppm", "p_kg_ha"],
    "K": ["k", "potassium", "k_content", "soil_k", "potassium_ratio", "k_ppm", "k_kg_ha"],
    "temperature": ["temperature", "temp", "temp_c", "temperature_c", "avg_temp", "mean_temperature"],
    "humidity": ["humidity", "humid", "rel_humidity", "relative_humidity", "humidity_pct", "rh"],
    "ph": ["ph", "soil_ph", "ph_value", "ph_level", "acidity"],
    "rainfall": ["rainfall", "rain", "rainfall_mm", "precipitation", "annual_rainfall"],
    "label": ["label", "crop", "crop_label", "crop_name", "target", "class", "crop_type"],
}

FEATURE_LABELS: Dict[str, str] = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature (°C)",
    "humidity": "Relative Humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}

FEATURE_UNITS: Dict[str, str] = {
    "N": "ratio / index",
    "P": "ratio / index",
    "K": "ratio / index",
    "temperature": "°C",
    "humidity": "%",
    "ph": "pH units",
    "rainfall": "mm",
}


@dataclass(frozen=True)
class FeatureDomainRule:
    """Physical/logical domain boundaries for detecting impossible vs suspicious measurements."""

    hard_min: float
    hard_max: float
    suspicious_min: float
    suspicious_max: float
    rationale: str


# Physical impossibility vs suspicious range boundaries.
# Note: Hard bounds catch physically impossible entries (e.g., negative rainfall, >100% humidity, pH outside 0-14).
# Suspicious bounds flag extreme measurements for inspection without automatically deleting valid extreme crops.
FEATURE_DOMAIN_RULES: Dict[str, FeatureDomainRule] = {
    "N": FeatureDomainRule(
        hard_min=0.0,
        hard_max=500.0,
        suspicious_min=0.0,
        suspicious_max=200.0,
        rationale="Nitrogen content cannot be negative; values above 200 are unusual in standard crop recommendation datasets.",
    ),
    "P": FeatureDomainRule(
        hard_min=0.0,
        hard_max=500.0,
        suspicious_min=0.0,
        suspicious_max=200.0,
        rationale="Phosphorus content cannot be negative; values above 200 are unusual in standard crop recommendation datasets.",
    ),
    "K": FeatureDomainRule(
        hard_min=0.0,
        hard_max=500.0,
        suspicious_min=0.0,
        suspicious_max=250.0,
        rationale="Potassium content cannot be negative; values above 250 warrant review (some crops like grapes/apples reach ~205).",
    ),
    "temperature": FeatureDomainRule(
        hard_min=-50.0,
        hard_max=65.0,
        suspicious_min=5.0,
        suspicious_max=48.0,
        rationale="Ambient agricultural temperature is physically bounded; <5°C or >48°C is extreme for most field crops.",
    ),
    "humidity": FeatureDomainRule(
        hard_min=0.0,
        hard_max=100.0,
        suspicious_min=10.0,
        suspicious_max=100.0,
        rationale="Relative humidity must lie within 0%–100%; values below 10% are rare in rain-fed/irrigated cropping.",
    ),
    "ph": FeatureDomainRule(
        hard_min=0.0,
        hard_max=14.0,
        suspicious_min=3.5,
        suspicious_max=9.5,
        rationale="Chemical pH scale spans 0–14; agricultural soils outside 3.5–9.5 are strongly acidic or alkaline extremes.",
    ),
    "rainfall": FeatureDomainRule(
        hard_min=0.0,
        hard_max=5000.0,
        suspicious_min=10.0,
        suspicious_max=500.0,
        rationale="Rainfall cannot be negative; values >500 mm in a growing-season index warrant inspection.",
    ),
}

DEFAULT_DATASET_METADATA: Dict[str, str] = {
    "source": "User-Uploaded CSV (Standard Crop Recommendation Schema)",
    "uploader": "DATATHON 2026 Participant / Agronomic Analyst",
    "version": "1.0",
    "licence": "Verify source dataset licence (e.g., CC0 / Open Data for standard Kaggle Crop Recommendation dataset)",
    "features": (
        "7 numerical soil & climate features (N, P, K, temperature, humidity, ph, rainfall) "
        "and 1 categorical target (label)."
    ),
    "limitations": (
        "Does not capture soil texture, drainage, irrigation schedule, cultivar/seed genetics, "
        "pest pressure, micronutrients, seasonal timing, or market economics. "
        "Geographic coverage depends entirely on where the uploaded records were collected."
    ),
}

THEME_COLORS: Dict[str, str] = {
    "dark_green": "#1B4332",
    "forest_green": "#2D6A4F",
    "medium_green": "#40916C",
    "sage_green": "#52B788",
    "mint_green": "#95D5B2",
    "light_green": "#D8F3DC",
    "surface": "#F4F9F6",
    "white": "#FFFFFF",
    "text_dark": "#1B2A22",
    "text_muted": "#4F6358",
    "warning": "#B45309",
    "warning_bg": "#FEF3C7",
    "danger": "#B91C1C",
    "danger_bg": "#FEE2E2",
    "info": "#0F766E",
    "info_bg": "#CCFBF1",
}

CHART_PALETTE: List[str] = [
    "#1B4332",
    "#2D6A4F",
    "#40916C",
    "#52B788",
    "#74C69D",
    "#0F766E",
    "#D97706",
    "#65A30D",
    "#0284C7",
    "#059669",
]

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2
CV_FOLDS: int = 5
MODEL_ARTIFACTS_DIR: str = "models"
DATA_DIR: str = "data"
GRAPHS_DIR: str = "assets/graphs"
