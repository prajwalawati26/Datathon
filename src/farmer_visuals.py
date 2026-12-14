"""Farmer & crop visual illustrations (crisp Vector SVG scenes and crop category cards)."""

from __future__ import annotations

import html
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

from src.config import TARGET_COLUMN
from src.i18n import format_crop_name, t
from src.ui_helpers import render_clean_html

# Visual mapping for common crops (icon + agronomic family)
CROP_VISUAL_CATALOG: Dict[str, Tuple[str, str]] = {
    "rice": ("🌾", "Cereal / Paddy"),
    "maize": ("🌽", "Cereal / Grain"),
    "wheat": ("🌾", "Cereal / Grain"),
    "chickpea": ("🫘", "Pulse / Legume"),
    "kidneybeans": ("🫘", "Pulse / Legume"),
    "pigeonpeas": ("🫛", "Pulse / Legume"),
    "mothbeans": ("🫘", "Pulse / Legume"),
    "mungbean": ("🫛", "Pulse / Legume"),
    "blackgram": ("🫘", "Pulse / Legume"),
    "lentil": ("🫘", "Pulse / Legume"),
    "pomegranate": ("🍎", "Fruit / Orchard"),
    "banana": ("🍌", "Fruit / Tropical"),
    "mango": ("🥭", "Fruit / Orchard"),
    "grapes": ("🍇", "Fruit / Vineyard"),
    "watermelon": ("🍉", "Fruit / Vine"),
    "muskmelon": ("🍈", "Fruit / Vine"),
    "apple": ("🍏", "Fruit / Temperate"),
    "orange": ("🍊", "Fruit / Citrus"),
    "papaya": ("🥭", "Fruit / Tropical"),
    "coconut": ("🥥", "Plantation / Coastal"),
    "cotton": ("☁️", "Fiber / Cash Crop"),
    "jute": ("🌿", "Fiber / Cash Crop"),
    "coffee": ("☕", "Plantation / Beverage"),
}


def get_crop_visual(crop_name: str) -> Tuple[str, str]:
    """Return (emoji_icon, category_label) for any crop name."""
    key = str(crop_name).strip().lower().replace(" ", "")
    if key in CROP_VISUAL_CATALOG:
        return CROP_VISUAL_CATALOG[key]
    return ("🌱", "Agricultural Crop")


def build_farmer_field_svg() -> str:
    """
    Create a crisp, modern Vector SVG illustration of a farmer inspecting healthy
    crops in a sunlit green field with soil & weather measurement callouts.
    """
    return """
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; font-family: 'Segoe UI', system-ui, sans-serif; }
  body { margin: 0; padding: 0; background: transparent; }
  .scene-card {
    border-radius: 16px;
    overflow: hidden;
    border: 1.5px solid #CBE7D4;
    box-shadow: 0 8px 24px rgba(27, 67, 50, 0.10);
    background: #FFFFFF;
  }
  svg { width: 100%; height: auto; display: block; }
</style>
</head>
<body>
<div class="scene-card">
  <svg viewBox="0 0 640 360" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <linearGradient id="sky" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#E6F6EC"/>
        <stop offset="65%" stop-color="#F7FCF9"/>
        <stop offset="100%" stop-color="#FFFFFF"/>
      </linearGradient>
      <linearGradient id="hillBack" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#74C69D"/><stop offset="100%" stop-color="#52B788"/>
      </linearGradient>
      <linearGradient id="hillMid" x1="0%" y1="0%" x2="100%" y2="0%">
        <stop offset="0%" stop-color="#40916C"/><stop offset="100%" stop-color="#2D6A4F"/>
      </linearGradient>
      <linearGradient id="soilFront" x1="0%" y1="0%" x2="0%" y2="100%">
        <stop offset="0%" stop-color="#1B4332"/><stop offset="100%" stop-color="#123023"/>
      </linearGradient>
      <radialGradient id="sunGlow" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#FDE68A" stop-opacity="0.95"/>
        <stop offset="60%" stop-color="#FBBF24" stop-opacity="0.35"/>
        <stop offset="100%" stop-color="#FBBF24" stop-opacity="0"/>
      </radialGradient>
    </defs>

    <!-- Sky & Sun -->
    <rect width="640" height="360" fill="url(#sky)"/>
    <circle cx="525" cy="74" r="68" fill="url(#sunGlow)"/>
    <circle cx="525" cy="74" r="28" fill="#FBBF24"/>

    <!-- Soft Clouds & Rain Accent -->
    <g fill="#FFFFFF" opacity="0.92">
      <ellipse cx="115" cy="64" rx="40" ry="16"/>
      <ellipse cx="142" cy="58" rx="28" ry="18"/>
      <ellipse cx="92" cy="66" rx="22" ry="13"/>
    </g>
    <g fill="#38BDF8" opacity="0.75">
      <ellipse cx="102" cy="92" rx="2.5" ry="5.5"/>
      <ellipse cx="122" cy="98" rx="2.5" ry="5.5"/>
      <ellipse cx="142" cy="91" rx="2.5" ry="5.5"/>
    </g>

    <!-- Rolling Green Hills -->
    <path d="M0,210 Q160,155 340,195 T640,180 L640,360 L0,360 Z" fill="url(#hillBack)"/>
    <path d="M0,235 Q190,195 385,232 T640,215 L640,360 L0,360 Z" fill="url(#hillMid)"/>

    <!-- Crop Furrows & Lush Plant Rows -->
    <path d="M0,272 Q220,248 440,268 T640,255 L640,360 L0,360 Z" fill="url(#soilFront)"/>
    <path d="M0,295 Q250,275 640,292" fill="none" stroke="#2D6A4F" stroke-width="2" opacity="0.45"/>
    <path d="M0,322 Q280,305 640,322" fill="none" stroke="#2D6A4F" stroke-width="2" opacity="0.45"/>

    <!-- Crop Stalks Left (Rice / Grain) -->
    <g stroke="#74C69D" stroke-width="3" fill="none" stroke-linecap="round">
      <path d="M62,285 Q58,245 48,215"/>
      <path d="M78,285 Q78,240 82,208"/>
      <path d="M94,285 Q100,245 110,216"/>
      <path d="M142,278 Q138,242 130,218"/>
      <path d="M158,278 Q160,238 164,212"/>
      <path d="M174,278 Q182,244 190,220"/>
    </g>
    <g fill="#FBBF24">
      <ellipse cx="47" cy="214" rx="4" ry="8" transform="rotate(-18 47 214)"/>
      <ellipse cx="82" cy="207" rx="4" ry="8"/>
      <ellipse cx="111" cy="215" rx="4" ry="8" transform="rotate(18 111 215)"/>
      <ellipse cx="129" cy="217" rx="3.8" ry="7.5" transform="rotate(-15 129 217)"/>
      <ellipse cx="164" cy="211" rx="3.8" ry="7.5"/>
      <ellipse cx="191" cy="219" rx="3.8" ry="7.5" transform="rotate(15 191 219)"/>
    </g>

    <!-- Crop Plants Right (Broadleaf / Maize & Orchard Leaves) -->
    <g>
      <path d="M465,274 L465,212" stroke="#95D5B2" stroke-width="4" stroke-linecap="round"/>
      <ellipse cx="448" cy="236" rx="18" ry="8" fill="#74C69D" transform="rotate(-24 448 236)"/>
      <ellipse cx="482" cy="228" rx="18" ry="8" fill="#52B788" transform="rotate(24 482 228)"/>
      <ellipse cx="450" cy="214" rx="15" ry="7" fill="#95D5B2" transform="rotate(-18 450 214)"/>
      <ellipse cx="479" cy="208" rx="15" ry="7" fill="#74C69D" transform="rotate(18 479 208)"/>
      <rect x="461" y="218" width="9" height="18" rx="4" fill="#F59E0B"/>

      <path d="M540,270 L540,218" stroke="#95D5B2" stroke-width="3.5" stroke-linecap="round"/>
      <ellipse cx="525" cy="240" rx="15" ry="7" fill="#74C69D" transform="rotate(-22 525 240)"/>
      <ellipse cx="555" cy="234" rx="15" ry="7" fill="#52B788" transform="rotate(22 555 234)"/>
      <circle cx="534" cy="222" r="6" fill="#EF4444"/>
      <circle cx="547" cy="224" r="5.5" fill="#F97316"/>
    </g>

    <!-- Friendly Farmer Character (Center-Left) -->
    <g transform="translate(245, 118)">
      <!-- Shadow -->
      <ellipse cx="58" cy="188" rx="42" ry="9" fill="#0B2218" opacity="0.35"/>
      <!-- Legs / Trousers -->
      <rect x="38" y="130" width="16" height="54" rx="7" fill="#1E3A5F"/>
      <rect x="62" y="130" width="16" height="54" rx="7" fill="#1E3A5F"/>
      <!-- Boots -->
      <rect x="34" y="176" width="22" height="12" rx="5" fill="#78350F"/>
      <rect x="60" y="176" width="22" height="12" rx="5" fill="#78350F"/>
      <!-- Torso / Shirt -->
      <rect x="28" y="68" width="60" height="70" rx="16" fill="#FFFFFF"/>
      <!-- Overalls / Apron in AgroGuide Green -->
      <rect x="34" y="84" width="48" height="54" rx="10" fill="#2D6A4F"/>
      <rect x="38" y="68" width="10" height="22" rx="3" fill="#2D6A4F"/>
      <rect x="68" y="68" width="10" height="22" rx="3" fill="#2D6A4F"/>
      <circle cx="43" cy="88" r="2.5" fill="#D8F3DC"/>
      <circle cx="73" cy="88" r="2.5" fill="#D8F3DC"/>
      <!-- Left Arm holding Seedling / Soil Sample -->
      <path d="M30,82 Q10,104 20,122" fill="none" stroke="#D97706" stroke-width="11" stroke-linecap="round"/>
      <circle cx="20" cy="122" r="7" fill="#D97706"/>
      <!-- Sprout in Farmer's Hand -->
      <path d="M20,118 L20,98" stroke="#52B788" stroke-width="2.5" stroke-linecap="round"/>
      <ellipse cx="14" cy="102" rx="7" ry="4" fill="#74C69D" transform="rotate(-25 14 102)"/>
      <ellipse cx="26" cy="100" rx="7" ry="4" fill="#52B788" transform="rotate(25 26 100)"/>
      <!-- Right Arm holding Smart Field Tablet -->
      <path d="M86,82 Q108,100 98,118" fill="none" stroke="#D97706" stroke-width="11" stroke-linecap="round"/>
      <rect x="86" y="102" width="32" height="24" rx="4" fill="#1B4332" stroke="#95D5B2" stroke-width="1.5"/>
      <rect x="90" y="106" width="24" height="16" rx="2" fill="#D8F3DC"/>
      <line x1="93" y1="111" x2="108" y2="111" stroke="#1B4332" stroke-width="2"/>
      <line x1="93" y1="116" x2="103" y2="116" stroke="#40916C" stroke-width="2"/>
      <!-- Neck & Head -->
      <rect x="50" y="54" width="16" height="16" rx="6" fill="#C68642"/>
      <circle cx="58" cy="40" r="21" fill="#D49456"/>
      <!-- Eyes & Warm Smile -->
      <circle cx="51" cy="38" r="2.3" fill="#1B2A22"/>
      <circle cx="65" cy="38" r="2.3" fill="#1B2A22"/>
      <path d="M50,47 Q58,53 66,47" fill="none" stroke="#1B2A22" stroke-width="2.2" stroke-linecap="round"/>
      <!-- Straw Sun Hat -->
      <ellipse cx="58" cy="23" rx="34" ry="7.5" fill="#F59E0B"/>
      <path d="M38,22 Q40,2 58,2 Q76,2 78,22 Z" fill="#FBBF24"/>
      <rect x="39" y="18" width="38" height="4" rx="2" fill="#1B4332"/>
    </g>

    <!-- Floating Soil & Climate Sensor Cards -->
    <g transform="translate(22, 128)">
      <rect width="144" height="54" rx="10" fill="#FFFFFF" stroke="#B7E4C7" stroke-width="1.5"/>
      <text x="12" y="21" font-size="10" font-weight="800" fill="#2D6A4F">SOIL NUTRIENTS</text>
      <text x="12" y="39" font-size="12" font-weight="800" fill="#1B4332">N • P • K + pH</text>
    </g>

    <g transform="translate(466, 124)">
      <rect width="152" height="54" rx="10" fill="#FFFFFF" stroke="#B7E4C7" stroke-width="1.5"/>
      <text x="12" y="21" font-size="10" font-weight="800" fill="#0F766E">LOCAL CLIMATE</text>
      <text x="12" y="39" font-size="12" font-weight="800" fill="#1B4332">Temp • Hum • Rain</text>
    </g>

    <!-- Caption Strip -->
    <rect x="16" y="324" width="608" height="26" rx="8" fill="rgba(255,255,255,0.92)"/>
    <text x="320" y="341" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1B4332">
      Connecting Soil Health &amp; Weather Patterns to Smarter Crop Choices for Farmers
    </text>
  </svg>
</div>
</body>
</html>
"""


def render_sidebar_farmer_card(lang: str = "en") -> None:
    """Render a compact farmer & crop emblem card at the top of the sidebar."""
    subtitle = html.escape(t("sidebar_subtitle", lang))
    render_clean_html(
        f"""
        <div style="background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%); color: #FFFFFF; border-radius: 14px; padding: 0.9rem 1rem; margin-bottom: 0.8rem; box-shadow: 0 4px 14px rgba(27, 67, 50, 0.16);">
            <div style="display:flex; align-items:center; gap:0.65rem;">
                <div style="width:42px; height:42px; border-radius:12px; background:#D8F3DC; display:flex; align-items:center; justify-content:center; font-size:1.45rem; flex-shrink:0;">👨‍🌾</div>
                <div>
                    <div style="font-size:1.05rem; font-weight:800; line-height:1.15;">AgroGuide</div>
                    <div style="font-size:0.74rem; color:#D8F3DC;">{subtitle}</div>
                </div>
            </div>
        </div>
        """
    )


def render_crop_showcase_grid(df: pd.DataFrame | None = None, lang: str = "en") -> None:
    """
    Render a visual crop showcase grid.
    - When a dataset is loaded, renders every actual crop present in the dataset with its icon,
      localized name, agronomic category, and observed record count.
    - Before a dataset is loaded, renders the 4 major crop families supported by the standard schema.
    """
    if df is not None and TARGET_COLUMN in df.columns and len(df) > 0:
        counts = df[TARGET_COLUMN].astype(str).str.strip().value_counts()
        cards: List[str] = []
        for crop, cnt in counts.items():
            icon, family = get_crop_visual(crop)
            crop_disp = format_crop_name(crop, lang)
            cards.append(
                f'<div style="background:#FFFFFF; border:1px solid #CBE7D4; border-radius:12px; padding:0.75rem 0.85rem; display:flex; align-items:center; gap:0.65rem; box-shadow:0 2px 8px rgba(27,67,50,0.04);">'
                f'<div style="width:38px; height:38px; border-radius:10px; background:#EDF8F0; display:flex; align-items:center; justify-content:center; font-size:1.35rem; flex-shrink:0;">{icon}</div>'
                f'<div style="min-width:0;">'
                f'<div style="font-size:0.92rem; font-weight:800; color:#1B4332;">{html.escape(crop_disp)}</div>'
                f'<div style="font-size:0.74rem; color:#4F6358;">{html.escape(family)} &bull; <strong>{int(cnt)}</strong></div>'
                f'</div>'
                f'</div>'
            )
        render_clean_html(
            f'<div style="display:grid; grid-template-columns:repeat(auto-fill, minmax(195px, 1fr)); gap:0.65rem; margin:0.5rem 0 1.1rem 0;">{"".join(cards)}</div>'
        )
        return

    families_by_lang = {
        "en": [
            ("🌾", "Cereals & Grains", "e.g., Rice, Maize — sensitive to rainfall, nitrogen, and humidity regimes."),
            ("🫘", "Pulses & Legumes", "e.g., Chickpea, Lentil, Mungbean, Kidneybeans — distinct N-fixation & moderate moisture profiles."),
            ("🥭", "Fruits & Orchards", "e.g., Mango, Banana, Grapes, Apple, Pomegranate — varied potassium and temperature bands."),
            ("☕", "Cash & Plantation Crops", "e.g., Cotton, Jute, Coffee, Coconut — specialized humidity, pH, and rainfall needs."),
        ],
        "kn": [
            ("🌾", "ಧಾನ್ಯ ಬೆಳೆಗಳು", "ಉದಾ: ಭತ್ತ (Rice), ಮೆಕ್ಕೆಜೋಳ (Maize) — ಮಳೆ, ಸಾರಜನಕ ಮತ್ತು ಆರ್ದ್ರತೆಗೆ ಸಂವೇದನಾಶೀಲ."),
            ("🫘", "ದ್ವಿದಳ ಧಾನ್ಯಗಳು", "ಉದಾ: ಕಡಲೆ, ತೊಗರಿ, ಹೆಸರು, ಉದ್ದು — ಮಧ್ಯಮ ತೇವಾಂಶ ಮತ್ತು ಮಣ್ಣಿನ ಸಾರಜನಕಕ್ಕೆ ಸೂಕ್ತ."),
            ("🥭", "ಹಣ್ಣು ಮತ್ತು ತೋಟಗಾರಿಕೆ", "ಉದಾ: ಮಾವು, ಬಾಳೆ, ದ್ರಾಕ್ಷಿ, ಸೇಬು, ದಾಳಿಂಬೆ — ಪೊಟ್ಯಾಸಿಯಮ್ ಮತ್ತು ತಾಪಮಾನ ಆಧಾರಿತ."),
            ("☕", "ವಾಣಿಜ್ಯ ಮತ್ತು ತೋಟದ ಬೆಳೆಗಳು", "ಉದಾ: ಹತ್ತಿ, ಸೆಣಬು, ಕಾಫಿ, ತೆಂಗು — ವಿಶೇಷ ಆರ್ದ್ರತೆ, pH ಮತ್ತು ಮಳೆ ಅಗತ್ಯ."),
        ],
        "hi": [
            ("🌾", "अनाज फसलें", "उदा: धान (Rice), मक्का (Maize) — वर्षा, नाइट्रोजन और नमी के प्रति संवेदनशील।"),
            ("🫘", "दलहन / दालें", "उदा: चना, अरहर, मूंग, उड़द, मसूर — मध्यम नमी और नाइट्रोजन संतुलन के लिए उपयुक्त।"),
            ("🥭", "फल और बागवानी", "उदा: आम, केला, अंगूर, सेब, अनार — पोटाश और तापमान के विशेष स्तरों पर निर्भर।"),
            ("☕", "नकदी और बागान फसलें", "उदा: कपास, जूट, कॉफ़ी, नारियल — विशिष्ट आर्द्रता, pH और वर्षा की आवश्यकता।"),
        ],
    }
    families = families_by_lang.get(lang, families_by_lang["en"])
    fam_cards = []
    for icon, title, desc in families:
        fam_cards.append(
            f'<div style="background:#FFFFFF; border:1px solid #CBE7D4; border-left:4px solid #2D6A4F; border-radius:12px; padding:0.9rem 1rem; box-shadow:0 2px 10px rgba(27,67,50,0.04);">'
            f'<div style="font-size:1.4rem; margin-bottom:0.25rem;">{icon}</div>'
            f'<div style="font-size:0.96rem; font-weight:800; color:#1B4332;">{html.escape(title)}</div>'
            f'<div style="font-size:0.80rem; color:#4F6358; margin-top:0.25rem; line-height:1.35;">{html.escape(desc)}</div>'
            f'</div>'
        )
    render_clean_html(
        f'<div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:0.75rem; margin:0.5rem 0 1.1rem 0;">{"".join(fam_cards)}</div>'
    )
