
# AgroGuide – Smart Crop Recommendation System

**DATATHON 2026 – Agriculture Track Prototype**  
An end-to-end, leak-free, explainable Machine Learning web application built with **Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Plotly, Joblib, and Streamlit**.

---

## 1. Problem Statement

Farmers need actionable guidance on crops that may suit specific soil nutrient profiles and local climatic conditions. **AgroGuide** analyses seven soil and weather measurements:

- **Nitrogen (`N`)**
- **Phosphorus (`P`)**
- **Potassium (`K`)**
- **Temperature (`°C`)**
- **Relative Humidity (`%`)**
- **Soil pH (`0–14`)**
- **Rainfall (`mm`)**

Using supervised classification (`DummyClassifier`, `DecisionTreeClassifier`, and `RandomForestClassifier`), AgroGuide identifies patterns between these measurements and historical crop labels while transparently communicating dataset quality, model trade-offs, non-causation caveats, and the mandatory need for local agronomic validation.

---

## 2. System Architecture & ML Pipeline Graph

```mermaid
flowchart LR
    A["1. CSV Upload & Schema Audit"] --> B["2. Data Cleaning & Quality Score"]
    B --> C["3. Exploratory Data Analysis (8+ Charts)"]
    C --> D["4. Stratified Split (80/20, Zero Leakage)"]
    D --> E["5. Sklearn Pipelines (Imputer + Scaler + 3 Models)"]
    E --> F["6. Macro-F1 Model Evaluation"]
    F --> G["7. Impurity & Permutation Explainability"]
    G --> H["8. Validated Top-3 Crop Recommender & Export"]
```

A high-resolution architecture diagram is generated at [`assets/graphs/agroguide_architecture_pipeline.png`](assets/graphs/agroguide_architecture_pipeline.png). You can also generate dataset- and model-specific presentation PNGs using `scripts/generate_project_graphs.py`.

---

## 3. Project Structure

```text
DataThon/
├── app.py                              # Main Streamlit dashboard (9 interactive sections)
├── requirements.txt                    # Python package dependencies
├── README.md                           # Full project documentation & run guide
├── .streamlit/
│   └── config.toml                     # Agriculture theme (dark green, light green, white)
├── src/
│   ├── config.py                       # Schema, column aliases, physical bounds, theme palette
│   ├── data_loader.py                  # Safe CSV parsing, alias mapping, dataset quality score
│   ├── data_cleaning.py                # Missing labels, duplicates, range/outlier audit
│   ├── eda.py                          # 8 interactive EDA visualizations + observations
│   ├── ml_pipeline.py                  # Stratified split, leak-free Pipelines, Joblib export
│   ├── evaluation.py                   # Comparison table/charts, confusion matrices, diagnostics
│   ├── explainability.py               # Impurity + permutation importance & non-causation notes
│   ├── recommender.py                  # Input validation, top-3 predictions, empirical profile check
│   ├── reporting.py                    # Downloadable Markdown & CSV reports
│   ├── project_graphs.py               # Architecture flow & cleaning Sankey visualizations
│   └── ui_components.py                # Custom CSS, KPI cards, and responsible-use banners
├── scripts/
│   └── generate_project_graphs.py      # CLI tool to export presentation-ready PNG charts
├── data/
│   └── README.md                       # Instructions for optional local CSV placement
├── models/                             # Saved Joblib model bundles (created upon training)
├── assets/
│   └── graphs/                         # Generated architecture & evaluation PNG graphs
└── tests/
    ├── test_data_loader.py
    ├── test_data_cleaning.py
    ├── test_ml_pipeline.py
    └── test_recommender.py
```

---

## 4. Key Engineering & Data Science Highlights

### Dataset Management & Quality Score
- Accepts CSV uploads matching `N, P, K, temperature, humidity, ph, rainfall, label` (with automatic mapping of common column aliases such as `nitrogen`, `temp_c`, `soil_ph`, `crop_label`, etc.).
- Computes a transparent **0–100 Dataset Quality Score** across 5 weighted criteria: Schema Compliance (20%), Cell Completeness (25%), Row Uniqueness (15%), Type & Physical Validity (25%), and Target Label Integrity & Class Balance (15%).
- Never silently invents missing training rows or crop labels.

### Anti-Leakage Data Cleaning & Preprocessing
- **Target Labels:** Missing `label` rows are excluded and counted (never fabricated).
- **Duplicates:** Exact duplicate rows are detected and removed by default so identical rows cannot leak across train and test splits.
- **Invalid & Extreme Values:** Non-numeric and physically impossible entries (e.g., `pH < 0` or `> 14`, `humidity > 100%`, negative rainfall/NPK) are flagged and handled explicitly. Statistical IQR outliers are **preserved** and documented because distinct crops legitimately require extreme nutrient or rainfall regimes.
- **Zero Data Leakage:** `LabelEncoder`, `SimpleImputer(strategy="median")`, and `StandardScaler()` are fitted **only on the training split** inside Scikit-learn `Pipeline` objects.

### Machine Learning & Evaluation
- Compares **Dummy Classifier (Baseline)**, **Decision Tree Classifier**, and **Random Forest Classifier** on identical stratified train/test splits plus Stratified K-Fold CV on training data.
- Reports **Accuracy**, **Macro Precision**, **Macro Recall**, **Macro F1-Score**, **Weighted F1-Score**, **Train–Test Accuracy Gap**, **Classification Report**, and **Confusion Matrix**.
- Selects the best model using **Macro F1-Score** (not accuracy alone) so minority or balanced crop classes are weighted equally.

### Responsible Use & Limitations
- Dataset coverage may not represent all regions, altitudes, or soil taxonomies.
- Factors such as soil texture, micronutrients, irrigation, seed genetics, pests, season, and market prices are not included.
- Model scores reflect historical pattern similarity—**not** guaranteed probabilities of agronomic success.
- Feature importance measures predictive utility, **not** biological causation.
- Always perform local laboratory soil testing and consult an agricultural specialist before planting.

---

## 5. How to Run the Project (Step-by-Step)

### Prerequisites
- Python 3.10+ (tested on Python 3.15.1)

### 1. Create and Activate Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If `python` is not on your PATH, use the full path to your Python executable, e.g. `C:\Users\prajw\AppData\Local\Python\bin\python.exe -m venv .venv`.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Launch the AgroGuide Streamlit Dashboard
```powershell
streamlit run app.py
```
Then open the local URL shown in the terminal (usually `http://localhost:8501`) in your browser.

### 4. Generate Project Graphs (Optional CLI Export for Presentations)
To export the system architecture diagram (and auto-detect any single CSV placed in `data/`):
```powershell
python scripts/generate_project_graphs.py
```
To export architecture + dataset & model evaluation PNG charts from a specific CSV dataset (replace with your actual CSV path):
```powershell
python scripts/generate_project_graphs.py --csv path\to\your_crop_dataset.csv
```
*(Note: No raw dataset CSV is pre-bundled in `data/`; place your own Crop Recommendation CSV inside `data/` or pass `--csv`.)*
Generated PNG files will be saved in `assets/graphs/`.

### 5. Run Automated Tests
```powershell
pytest -v
```
