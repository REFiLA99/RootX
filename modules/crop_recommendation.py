"""
ROOTX – SmartFarm AI
Module 1: AI Crop Recommendation Engine

Loads the trained Joblib model pipeline and preprocessing artifacts, validates
user inputs, computes actual model probabilities for all 22 crops, and returns
the top three recommendations with dataset-backed soil/climate envelopes,
regional/seasonal notes, cultivation guidance, and downloadable report export.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from modules.regional_data import CROP_INFO, INDIAN_REGIONS

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "crop_recommendation_model.pkl"
PREPROC_PATH = MODELS_DIR / "preprocessing.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"


def load_crop_artifacts() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load trained model, preprocessing bundle, and evaluation metrics."""
    if not MODEL_PATH.exists() or not PREPROC_PATH.exists():
        raise FileNotFoundError(
            "Trained crop model artifacts were not found in models/. "
            "Run `python training/train_crop_model.py` first."
        )
    model = joblib.load(MODEL_PATH)
    preproc = joblib.load(PREPROC_PATH)
    metrics: dict[str, Any] = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return model, preproc, metrics


def validate_crop_inputs(
    inputs: dict[str, float],
    bounds: dict[str, tuple[float, float]],
) -> list[str]:
    """Validate input numeric values against agronomic physical bounds."""
    errors: list[str] = []
    labels = {
        "N": "Nitrogen (N)",
        "P": "Phosphorus (P)",
        "K": "Potassium (K)",
        "temperature": "Temperature (°C)",
        "humidity": "Humidity (%)",
        "ph": "Soil pH",
        "rainfall": "Rainfall (mm)",
    }
    for key, (low, high) in bounds.items():
        val = inputs.get(key)
        if val is None or pd.isna(val):
            errors.append(f"{labels.get(key, key)} is required.")
        elif val < low or val > high:
            errors.append(f"{labels.get(key, key)} must be between {low} and {high}.")
    return errors


def _build_reason_summary(
    crop: str,
    inputs: dict[str, float],
    profile: dict[str, dict[str, float]],
) -> str:
    """Summarize why this crop fits or slightly differs from the input conditions."""
    matched: list[str] = []
    near: list[str] = []
    pretty = {
        "N": "Nitrogen",
        "P": "Phosphorus",
        "K": "Potassium",
        "temperature": "temperature",
        "humidity": "humidity",
        "ph": "soil pH",
        "rainfall": "rainfall",
    }
    for feat, val in inputs.items():
        stats = profile.get(feat)
        if not stats:
            continue
        if stats["q25"] <= val <= stats["q75"]:
            matched.append(pretty[feat])
        elif stats["min"] <= val <= stats["max"]:
            near.append(pretty[feat])

    if matched:
        core = ", ".join(matched[:4])
        msg = f"Your {core} align closely with {crop.title()}'s typical core range in the dataset"
        if near:
            msg += f", while {', '.join(near[:2])} fall within its broader workable range."
        else:
            msg += "."
        return msg
    if near:
        return (
            f"Your {', '.join(near[:3])} fall within {crop.title()}'s observed dataset range, "
            "making it a viable alternative."
        )
    return f"Selected by the {crop.title()} decision boundary as a closest multi-factor match."


def recommend_crops(
    *,
    n: float,
    p: float,
    k: float,
    ph: float,
    temperature: float,
    humidity: float,
    rainfall: float,
    state: str = "Custom / Manual Input",
    district: str = "Manual Entry",
    season: str = "All Seasons",
) -> dict[str, Any]:
    """Run real ML inference and return Top 3 crop recommendations + full metadata."""
    model, preproc, metrics = load_crop_artifacts()
    feature_columns: list[str] = preproc["feature_columns"]
    bounds: dict[str, tuple[float, float]] = preproc["feature_bounds"]
    label_encoder = preproc["label_encoder"]
    crop_profiles: dict[str, dict[str, dict[str, float]]] = preproc["crop_profiles"]
    best_model_name: str = preproc.get("best_model_name", "Selected Classifier")

    raw_inputs = {
        "N": float(n),
        "P": float(p),
        "K": float(k),
        "temperature": float(temperature),
        "humidity": float(humidity),
        "ph": float(ph),
        "rainfall": float(rainfall),
    }

    errors = validate_crop_inputs(raw_inputs, bounds)
    if errors:
        raise ValueError(" ".join(errors))

    X_df = pd.DataFrame([[raw_inputs[col] for col in feature_columns]], columns=feature_columns)
    probabilities = model.predict_proba(X_df)[0]
    class_labels = label_encoder.inverse_transform(range(len(probabilities)))

    ranked_indices = probabilities.argsort()[::-1]
    all_scores = [
        {"crop": str(class_labels[idx]), "probability": float(probabilities[idx])}
        for idx in ranked_indices
    ]

    top_three: list[dict[str, Any]] = []
    for rank, idx in enumerate(ranked_indices[:3], start=1):
        crop_name = str(class_labels[idx])
        prob_pct = round(float(probabilities[idx]) * 100.0, 2)
        profile = crop_profiles.get(crop_name, {})
        meta = CROP_INFO.get(crop_name, {})
        seasons = meta.get("seasons", ["Kharif / Rabi"])
        regions = meta.get("regions", [])

        season_match = (
            season == "All Seasons"
            or any(season.lower() in s.lower() or "perennial" in s.lower() for s in seasons)
        )
        region_match = state == "Custom / Manual Input" or state in regions

        top_three.append(
            {
                "rank": rank,
                "crop": crop_name,
                "probability_pct": prob_pct,
                "profile": profile,
                "seasons": seasons,
                "regions": regions,
                "season_match": season_match,
                "region_match": region_match,
                "ideal_soil": meta.get("ideal_soil", "Well-drained loamy soil"),
                "water_need_mm": meta.get("water_need_mm", 600),
                "guidance": meta.get(
                    "guidance",
                    "Follow local agricultural university spacing, balanced NPK, and pest scouting.",
                ),
                "why_recommended": _build_reason_summary(crop_name, raw_inputs, profile),
            }
        )

    region_info = INDIAN_REGIONS.get(state, INDIAN_REGIONS["Custom / Manual Input"])

    return {
        "inputs": raw_inputs,
        "state": state,
        "district": district,
        "season": season,
        "region_note": region_info["note"],
        "model_name": best_model_name,
        "model_test_accuracy": metrics.get("models", {})
        .get(best_model_name, {})
        .get("test_accuracy"),
        "top_three": top_three,
        "all_probabilities": all_scores,
        "rf_feature_importances": preproc.get("rf_feature_importances", {}),
    }


def build_recommendation_report(
    result: dict[str, Any],
    xai_summary: dict[str, Any] | None = None,
    farmer_name: str = "Farmer",
) -> str:
    """Create a downloadable Markdown/text report for the farmer."""
    inp = result["inputs"]
    top_three = result["top_three"]
    acc = result.get("model_test_accuracy")
    acc_str = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else "N/A"

    lines = [
        "# ROOTX – SmartFarm AI | Crop Recommendation Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Farmer / Profile: {farmer_name}",
        f"Region: {result['district']}, {result['state']} | Target Season: {result['season']}",
        f"Model Used: {result['model_name']} (Held-out Test Accuracy: {acc_str})",
        "",
        "## 1. Field & Climate Inputs",
        f"- Nitrogen (N): {inp['N']:.1f} kg/ha equivalent",
        f"- Phosphorus (P): {inp['P']:.1f} kg/ha equivalent",
        f"- Potassium (K): {inp['K']:.1f} kg/ha equivalent",
        f"- Soil pH: {inp['ph']:.2f} (unitless)",
        f"- Temperature: {inp['temperature']:.1f} °C",
        f"- Humidity: {inp['humidity']:.1f} %",
        f"- Rainfall: {inp['rainfall']:.1f} mm",
        "",
        "## 2. Top 3 Recommended Crops",
    ]

    for item in top_three:
        lines.extend(
            [
                f"### #{item['rank']} {item['crop'].title()} — Suitability Score: {item['probability_pct']:.2f}%",
                f"- Why Recommended: {item['why_recommended']}",
                f"- Seasons: {', '.join(item['seasons'])} (Matches selected season: {'Yes' if item['season_match'] else 'Advisory check needed'})",
                f"- Ideal Soil: {item['ideal_soil']}",
                f"- Cultivation Guidance: {item['guidance']}",
                "",
            ]
        )

    if xai_summary:
        lines.extend(
            [
                "## 3. Explainable AI Summary",
                xai_summary.get("top_1_narrative", ""),
                "",
                xai_summary.get("alternatives_narrative", ""),
                "",
                f"Note: {xai_summary.get('causation_disclaimer', '')}",
                "",
            ]
        )

    lines.extend(
        [
            "## 4. Regional & Agronomic Disclaimer",
            f"- Regional Note ({result['state']}): {result['region_note']}",
            "- One national dataset cannot capture every micro-climate or local soil type across India.",
            "- Always validate with a local Soil Health Card lab test and Krishi Vigyan Kendra (KVK) advisory before sowing.",
        ]
    )
    return "\n".join(lines)
