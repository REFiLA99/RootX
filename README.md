# ROOTX – SmartFarm AI

> **“From Roots to Revolution – Smart Decisions. Sustainable Farming. Better Future.”**

ROOTX is a modular, AI-powered smart agriculture platform built with **Streamlit, Python, Scikit-learn, Pandas, NumPy, Plotly, Matplotlib, Joblib, SQLite, TensorFlow, and ONNX Runtime**.

---

## Key Modules

1. **AI Crop Recommendation (`modules/crop_recommendation.py`)**
   - Takes `N`, `P`, `K`, `Soil pH`, `Temperature`, `Humidity`, and `Rainfall`.
   - Uses leak-free scikit-learn pipelines trained on an 80:20 stratified split across 22 crops (`data/crop_recommendation.csv`).
   - Returns **Top 3 crop recommendations** with actual model probability scores, dataset-backed soil/climate envelopes, Indian state/district & seasonal suitability notes, cultivation guidance, and downloadable `.md` reports.
2. **Soil Analysis (`modules/soil_analysis.py`)**
   - Diagnoses `N`, `P`, `K`, and `pH` levels, calculates a Soil Health Index, visualizes macronutrients vs reference ranges, and gives targeted soil remediation suggestions (distinct from lab tests).
3. **AI Crop Disease Detection (`modules/disease_detection.py` + `training/train_disease_model.py`)**
   - Trains a TensorFlow MobileNetV2 classifier on PlantVillage and runs the exported ONNX model with ONNX Runtime.
   - The classifier has 38 PlantVillage classes across 14 crop groups; it does not identify plant species or cover every plant disease or pest. Images outside those classes can receive unrelated nearest-class matches, even with high scores. Outputs are references, not diagnoses; confirm plant identity and symptoms before treatment.
   - For available model matches, shows approximate color-cue highlights and image color measurements, reference class guidance, and crop precautions. The highlights are not lesion segmentation, and scores are uncalibrated.
   - Shows a neutral pixel-color summary when trained weights or ONNX Runtime are unavailable; it returns no disease prediction or score and never substitutes color heuristics for model output.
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

The crop location selector includes all 36 Indian states and union territories (784 districts) in [`data/indian_state_districts.json`](data/indian_state_districts.json). The list is based on the MIT-licensed [Indian-States-And-Districts dataset](https://github.com/sanjaynishad/Indian-States-And-Districts), data blob `ea5b7f93df8d8d24dbba9c4f58ed3e23d16a9d23`; its license is included in [`data/INDIAN_DISTRICTS_LICENSE.txt`](data/INDIAN_DISTRICTS_LICENSE.txt).

---

## Project Structure

```text
ROOTX/
├── app.py                 # Vercel FastAPI entry point
├── streamlit_app.py       # Original local Streamlit interface
├── requirements.txt
├── requirements-local.txt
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
│   ├── crop_recommendation.csv
│   ├── indian_state_districts.json
│   └── INDIAN_DISTRICTS_LICENSE.txt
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
The deployment pins scikit-learn to `1.9.1`, which matches the version used to serialize the checked-in crop model. If retraining with another version, update the deployment pin together with the regenerated model artifacts.

See [`models/evaluation_report.md`](models/evaluation_report.md) for the full generated report and [`models/best_model_confusion_matrix.png`](models/best_model_confusion_matrix.png) for the confusion matrix.

To re-run training & evaluation:

```bash
python training/train_crop_model.py
python training/evaluate_models.py
```

### Training the PlantVillage Disease Detection Model

The GitHub Actions workflow trains on the public TensorFlow Datasets [`plant_village`](https://www.tensorflow.org/datasets/catalog/plant_village) dataset when disease-training files change. It exports `models/disease_detection_model.onnx` and its class mapping, commits those artifacts, and Vercel can then deploy the classifier. You can also run training on Linux with Python 3.11:

```bash
python -m pip install -r requirements-training.txt
python training/train_disease_model.py --dataset-source plantvillage --epochs 10
```

The dataset contains 54,303 images across 38 PlantVillage categories and downloads from the public Hugging Face mirror. Training uses its original leaf-grouped train/test splits. TensorFlow is used for training; production inference uses ONNX Runtime. The model only covers PlantVillage categories and is not a confirmed field diagnosis.

---

## Setup & Running in VS Code

1. **Open the Project Folder in VS Code**
   - File -> Open Folder -> select `RootX`.
2. **Create / Activate a Python Environment (Python 3.11–3.12)**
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

### Farmer account authentication

The FastAPI website requires a farmer account before showing the app. It uses
Supabase Auth for email/password sign-in and email confirmation, then verifies
the registered mobile number by SMS during account setup. Mobile verification
is not repeated at every login. Sign-in uses email; the unique username is
stored as a profile field. State and district are optional.

1. Create a Supabase project and run [`database/supabase_schema.sql`](database/supabase_schema.sql)
   in its SQL Editor. This creates a private farmer profile table, a unique
   username/email constraint, row-level security, and a profile-creation trigger.
2. In Supabase Auth settings, enable email confirmations and phone authentication,
   set the minimum password length to 12, configure an SMS provider, and allow
   the website URL as an email redirect URL.
3. Set `SUPABASE_URL` and `SUPABASE_ANON_KEY` in the local `.env` file and in
   Vercel project environment variables. The anon/publishable key is public;
   never use or expose a service-role key in the browser or commit it to Git.
4. Registration collects full name, username, email, and an international-format
   mobile number; state and district are optional. Supabase Auth handles passwords.
   The website API rejects requests until both email and mobile are verified.

The website shows a setup message until Supabase and the profile schema are
configured. The local Streamlit application is separate and does not use this
website login gate.

## Deploying the Vercel Web App

The root `app.py` is a FastAPI application for Vercel. It reuses the crop, soil,
weather, irrigation, profit, explainability, and leaf-analysis modules while
the original Streamlit interface remains available locally as `streamlit_app.py`.

1. Import the `REFiLA99/RootX` repository into Vercel and deploy from the
   repository root. The root `app.py` exports the FastAPI application as
   `app`; Python 3.12 is selected in `.python-version`.
2. Set `SUPABASE_URL` and `SUPABASE_ANON_KEY` in Vercel project environment
   variables and complete the Supabase setup above. Set `OPENWEATHER_API_KEY`
   only if you want OpenWeatherMap; Open-Meteo works without a key.
3. Redeploy after pushing changes.

The Vercel app does not use the local SQLite farmer-history database because
Vercel Function filesystems are temporary. The hosted leaf checker uses the
clearly labelled demo heuristic unless a trained disease model and its runtime
are added separately. Install `requirements-local.txt` to run the original
Streamlit interface and its optional TensorFlow support locally.

The Vercel web interface offers English and all 22 Scheduled Languages for its
navigation, key controls, farmer profile, and language guidance. State changes
show principal official and widely used languages as suggestions; they do not
change the selected interface language. Crop and disease explanations and
downloaded reports remain in English. Farmer profile details are stored in the
configured Supabase project; passwords are managed by Supabase Auth.
