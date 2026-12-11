# ROOTX – SmartFarm AI

> **“From Roots to Revolution – Smart Decisions. Sustainable Farming. Better Future.”**

ROOTX is a modular, AI-powered smart agriculture platform built with **Streamlit, Python, Scikit-learn, Pandas, NumPy, Plotly, Matplotlib, Joblib, SQLite, and TensorFlow/Keras**.

---

## Key Modules

1. **AI Crop Recommendation (`modules/crop_recommendation.py`)**
   - Takes `N`, `P`, `K`, `Soil pH`, `Temperature`, `Humidity`, and `Rainfall`.
   - Uses leak-free scikit-learn pipelines trained on an 80:20 stratified split across 22 crops (`data/crop_recommendation.csv`).
   - Returns **Top 3 crop recommendations** with actual model probability scores, dataset-backed soil/climate envelopes, Indian state/district & seasonal suitability notes, cultivation guidance, and downloadable `.md` reports.
2. **Soil Analysis (`modules/soil_analysis.py`)**
   - Diagnoses `N`, `P`, `K`, and `pH` levels, calculates a Soil Health Index, visualizes macronutrients vs reference ranges, and gives targeted soil remediation suggestions (distinct from lab tests).
3. **AI Crop Disease Detection (`modules/disease_detection.py` + `training/train_disease_model.py`)**
   - Runs **TensorFlow/Keras MobileNetV2** inference when trained PlantVillage weights (`models/disease_detection_model.keras` and `models/disease_classes.json`) are present.
   - Automatically activates a **clearly labelled Demo Mode** (visual leaf color-ratio heuristic) when trained weights are absent or TensorFlow native DLLs are restricted, never claiming an untrained model can medically diagnose diseases.
4. **Weather Integration (`modules/weather.py`)**
   - Reads `OPENWEATHER_API_KEY` from `.env` for OpenWeatherMap current + 5-day forecasts, with automatic live fallback to Open-Meteo (no key required) and agricultural weather alerts.
5. **Smart Irrigation (`modules/irrigation.py`)**
   - Recommends irrigation decisions, water depth (`mm`), and water-saving techniques from crop requirements, weather, and optional user-entered soil moisture.
6. **Profit & Yield Estimator (`modules/profit_estimation.py`)**
   - Calculates total expenses, expected revenue, net profit/loss, margin %, ROI %, and break-even price (clearly labelled as planning estimates).
7. **Explainable AI (`modules/explainable_ai.py`)**
   - Explains why the #1 crop was selected and why #2 and #3 are viable runner-ups using Random Forest feature importances and per-feature alignment, while noting that importance reflects statistical association rather than causation.
8. **Personalized Farmer Dashboard & SQLite History (`database/db.py`)**
   - Persists crop predictions, soil analyses, disease scans, weather lookups, irrigation advice, profit plans, and activity logs in `database/rootx_smartfarm.db`.

---

## Project Structure

```text
ROOTX/
├── app.py                 # Vercel FastAPI entry point
├── streamlit_app.py       # Original local Streamlit interface
├── requirements.txt
├── requirements-local.txt
├── vercel_app.py
├── vercel.json
├── README.md
├── .env.example
├── web/
│   └── index.html
├── assets/
│   ├── generate_assets.py
│   ├── logo.png
│   └── images/
│       ├── hero_farm.png
│       ├── sample_healthy_leaf.png
│       └── sample_blight_leaf.png
├── data/
│   └── crop_recommendation.csv
├── database/
│   ├── __init__.py
│   └── db.py
├── models/
│   ├── crop_recommendation_model.pkl
│   ├── preprocessing.pkl
│   ├── model_metrics.json
│   ├── evaluation_report.md
│   └── best_model_confusion_matrix.png
├── modules/
│   ├── __init__.py
│   ├── charts.py
│   ├── crop_recommendation.py
│   ├── disease_detection.py
│   ├── explainable_ai.py
│   ├── irrigation.py
│   ├── profit_estimation.py
│   ├── regional_data.py
│   ├── rf_compat.py
│   ├── soil_analysis.py
│   ├── ui_styles.py
│   └── weather.py
└── training/
    ├── __init__.py
    ├── train_crop_model.py
    ├── evaluate_models.py
    └── train_disease_model.py
```

---

## ML Training & Measured Evaluation Results

Dataset: `data/crop_recommendation.csv` (2,200 clean records, 22 crops, 0 missing/duplicate rows).
Pipeline: 80:20 stratified train-test split + 5-fold stratified cross-validation; `StandardScaler` and `LabelEncoder` fitted strictly on the training split to prevent data leakage.

See [`models/evaluation_report.md`](models/evaluation_report.md) for the full generated report and [`models/best_model_confusion_matrix.png`](models/best_model_confusion_matrix.png) for the confusion matrix.

To re-run training & evaluation:

```bash
python training/train_crop_model.py
python training/evaluate_models.py
```

### Optional: Training the PlantVillage Disease Detection Model

1. Download the public **PlantVillage** dataset (e.g., from Kaggle `emmarex/plantdisease` or TensorFlow Datasets `plant_village`).
2. Place class folders inside `data/plantvillage/train/<class_name>/` (and optionally `data/plantvillage/val/<class_name>/`).
3. Run:

```bash
python training/train_disease_model.py --epochs 10
```

This writes `models/disease_detection_model.keras` and `models/disease_classes.json`.

---

## Setup & Running in VS Code

1. **Open the Project Folder in VS Code**
   - File -> Open Folder -> select `RootX`.
2. **Create / Activate a Python Environment (Python 3.10–3.12)**
   ```powershell
   python -m pip install -r requirements-local.txt
   ```
   *(If `pip.exe` is restricted on your Windows machine, use `python -m pip` as shown above.)*
3. **Configure Environment Variables (Optional)**
   - Copy `.env.example` to `.env` and set `OPENWEATHER_API_KEY` if you want OpenWeatherMap as primary provider (otherwise Open-Meteo live weather works out-of-the-box without a key).
4. **Launch the Streamlit Application**
   ```powershell
   python -m streamlit run streamlit_app.py
   ```
5. Open the URL printed in the VS Code terminal (typically `http://localhost:8501`).

## Deploying the Vercel Web App

The project includes a separate FastAPI web entry point for Vercel. It reuses the
crop, soil, weather, irrigation, profit, explainability, and leaf-analysis
modules while leaving the Streamlit app available for local use.

1. Import the `REFiLA99/RootX` repository into Vercel and deploy from the
   repository root. The root `app.py` exports the FastAPI application as
   `app`; Python 3.12 is selected in `.python-version`.
2. Redeploy after pushing changes. Set `OPENWEATHER_API_KEY` in Vercel project
   environment variables only if you want OpenWeatherMap; Open-Meteo works
   without a key.

The Vercel app does not use the local SQLite farmer-history database because
Vercel Function filesystems are temporary. The hosted leaf checker uses the
clearly labelled demo heuristic unless a trained disease model and its runtime
are added separately. Install `requirements-local.txt` to run the original
Streamlit interface and its optional TensorFlow support locally.
