"""
ROOTX – SmartFarm AI
Module 3: AI Crop Disease Detection

Supports real TensorFlow/Keras inference when a trained PlantVillage model
(`models/disease_detection_model.keras` + `models/disease_classes.json`) is present.
When no trained weights exist yet, operates in a clearly labelled Demo Mode
using transparent leaf color-distribution heuristics (never claiming an untrained
neural network can diagnose diseases).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DISEASE_MODEL_PATH = MODELS_DIR / "disease_detection_model.keras"
DISEASE_CLASSES_PATH = MODELS_DIR / "disease_classes.json"

# Knowledge base for prevention & treatment guidance across common PlantVillage classes
DISEASE_GUIDANCE: dict[str, dict[str, Any]] = {
    "healthy": {
        "severity": "None (Healthy Foliage)",
        "symptoms": "Uniform chlorophyll green coloration without necrotic spots, lesions, or powdery patches.",
        "prevention": [
            "Maintain balanced NPK nutrition and avoid excessive nitrogen.",
            "Ensure good plant spacing for air circulation.",
            "Continue weekly leaf-underside scouting.",
        ],
        "treatment": [
            "No chemical or fungicidal treatment needed.",
            "Keep irrigation scheduled during early morning hours.",
        ],
    },
    "blight": {
        "severity": "High (Fungal / Oomycete Risk)",
        "symptoms": "Dark brown/water-soaked lesions or concentric rings on older leaves, often surrounded by yellow halos.",
        "prevention": [
            "Avoid overhead sprinkler irrigation late in the day.",
            "Rotate crops away from Solanaceae (tomato/potato) for 2–3 seasons.",
            "Remove and destroy infected lower plant debris after harvest.",
        ],
        "treatment": [
            "Prune heavily infected lower leaves carefully to slow spread.",
            "Consult local KVK/agronomist for targeted protectant fungicides (e.g., copper oxychloride or mancozeb as label-approved).",
        ],
    },
    "yellowing_chlorosis": {
        "severity": "Moderate (Nutrient Stress / Viral / Mildew Indicator)",
        "symptoms": "Interveinal yellowing, pale chlorotic patches, or curling along leaf margins.",
        "prevention": [
            "Check soil pH and Nitrogen/Magnesium/Iron availability via soil analysis.",
            "Control sap-sucking vectors (whiteflies, aphids) using yellow sticky traps.",
        ],
        "treatment": [
            "Verify whether yellowing is uniform (Nitrogen) or interveinal (Magnesium/Iron) before foliar feeding.",
            "If powdery white dust accompanies yellowing, improve canopy airflow and apply sulfur-based organic spray if crop-safe.",
        ],
    },
    "leaf_spot": {
        "severity": "Moderate (Bacterial / Fungal Spot)",
        "symptoms": "Small dark brown or tan circular spots scattered across leaf lamina.",
        "prevention": [
            "Use certified disease-free seed and hot-water/Trichoderma seed treatment.",
            "Avoid working in the field when foliage is wet.",
        ],
        "treatment": [
            "Isolate badly affected shoots and sanitize pruning tools.",
            "Apply neem oil or recommended bio-fungicide (Trichoderma / Pseudomonas fluorescens) in early stages.",
        ],
    },
}


def _match_guidance(label: str) -> dict[str, Any]:
    low = label.lower()
    if "healthy" in low:
        return DISEASE_GUIDANCE["healthy"]
    if "blight" in low or "rust" in low or "scab" in low:
        return DISEASE_GUIDANCE["blight"]
    if "yellow" in low or "mosaic" in low or "mildew" in low or "curl" in low:
        return DISEASE_GUIDANCE["yellowing_chlorosis"]
    return DISEASE_GUIDANCE["leaf_spot"]


_TF_STATUS_CACHE: dict[str, Any] | None = None


def check_keras_model_status() -> dict[str, Any]:
    """Check whether trained Keras model weights and TensorFlow runtime are available."""
    global _TF_STATUS_CACHE
    weights_exist = DISEASE_MODEL_PATH.exists() and DISEASE_CLASSES_PATH.exists()
    if not weights_exist:
        return {
            "tf_available": False,
            "tf_version": None,
            "tf_error": "Skipped TensorFlow load because trained model weights are not yet present.",
            "weights_exist": False,
            "ready_for_inference": False,
            "model_path": str(DISEASE_MODEL_PATH),
        }

    if _TF_STATUS_CACHE is not None:
        return _TF_STATUS_CACHE

    tf_available = False
    tf_version = None
    tf_error = None
    try:
        import tensorflow as tf

        tf_available = True
        tf_version = tf.__version__
    except Exception as exc:
        tf_error = str(exc)

    _TF_STATUS_CACHE = {
        "tf_available": tf_available,
        "tf_version": tf_version,
        "tf_error": tf_error,
        "weights_exist": True,
        "ready_for_inference": tf_available,
        "model_path": str(DISEASE_MODEL_PATH),
    }
    return _TF_STATUS_CACHE


def analyze_leaf_image(image: Image.Image) -> dict[str, Any]:
    """
    Analyze an uploaded leaf image.
    - Uses trained TensorFlow/Keras MobileNetV2 model if available.
    - Otherwise runs a clearly labelled Demo Mode visual color-ratio heuristic.
    """
    rgb_img = image.convert("RGB")
    status = check_keras_model_status()

    if status["ready_for_inference"]:
        return _run_keras_inference(rgb_img, status)
    return _run_demo_visual_analysis(rgb_img, status)


def _run_keras_inference(rgb_img: Image.Image, status: dict[str, Any]) -> dict[str, Any]:
    import tensorflow as tf

    with open(DISEASE_CLASSES_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    class_names: list[str] = meta["class_names"]
    img_size = tuple(meta.get("img_size", [224, 224]))

    model = tf.keras.models.load_model(DISEASE_MODEL_PATH)
    resized = rgb_img.resize(img_size)
    arr = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)

    preds = model.predict(batch, verbose=0)[0]
    top_indices = preds.argsort()[::-1][:3]
    top_candidates = [
        {
            "label": class_names[idx].replace("___", " — ").replace("_", " "),
            "confidence_pct": round(float(preds[idx]) * 100.0, 2),
        }
        for idx in top_indices
    ]

    primary = top_candidates[0]
    guidance = _match_guidance(primary["label"])
    return {
        "is_demo_mode": False,
        "analysis_mode": f"TensorFlow/Keras Model (v{status['tf_version']})",
        "predicted_condition": primary["label"],
        "confidence_pct": primary["confidence_pct"],
        "top_candidates": top_candidates,
        "visual_metrics": None,
        "guidance": guidance,
        "notice": "Prediction generated by trained TensorFlow/Keras PlantVillage classifier.",
    }


def _run_demo_visual_analysis(rgb_img: Image.Image, status: dict[str, Any]) -> dict[str, Any]:
    """
    Transparent heuristic visual color analyzer for Demo Mode.
    Inspects leaf green dominance, yellow chlorosis, and dark/brown lesion pixels.
    """
    resized = rgb_img.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # Focus on non-background pixels (exclude near-white or pure black studio borders)
    brightness = (r + g + b) / 3.0
    leaf_mask = (brightness > 0.08) & (brightness < 0.94)
    if np.sum(leaf_mask) < 50:
        leaf_mask = np.ones_like(brightness, dtype=bool)

    r_l, g_l, b_l = r[leaf_mask], g[leaf_mask], b[leaf_mask]

    healthy_green_mask = (g_l > r_l * 1.08) & (g_l > b_l * 1.12) & (g_l > 0.20)
    yellow_mask = (r_l > 0.42) & (g_l > 0.40) & (b_l < 0.35) & (np.abs(r_l - g_l) < 0.18)
    brown_dark_mask = (r_l >= g_l) & (r_l > 0.15) & (g_l < 0.42) & (b_l < 0.32)

    green_pct = float(np.mean(healthy_green_mask) * 100.0)
    yellow_pct = float(np.mean(yellow_mask) * 100.0)
    lesion_pct = float(np.mean(brown_dark_mask) * 100.0)

    # Heuristic scoring strictly for Demo Mode illustration
    if lesion_pct >= 18.0:
        condition = "Potential Blight / Necrotic Lesion Pattern (Demo Heuristic)"
        guidance_key = "blight"
        conf = min(88.0, 58.0 + lesion_pct * 0.7)
    elif yellow_pct >= 20.0:
        condition = "Potential Chlorosis / Yellowing Stress (Demo Heuristic)"
        guidance_key = "yellowing_chlorosis"
        conf = min(84.0, 55.0 + yellow_pct * 0.65)
    elif lesion_pct >= 7.0:
        condition = "Potential Early Leaf Spot Indicator (Demo Heuristic)"
        guidance_key = "leaf_spot"
        conf = min(80.0, 52.0 + lesion_pct * 1.4)
    else:
        condition = "Likely Healthy Green Foliage (Demo Heuristic)"
        guidance_key = "healthy"
        conf = min(90.0, max(55.0, 50.0 + green_pct * 0.45))

    reason = (
        "Trained PlantVillage model file (`models/disease_detection_model.keras`) is not present yet."
        if not status["weights_exist"]
        else f"TensorFlow runtime unavailable ({status['tf_error']})."
    )

    return {
        "is_demo_mode": True,
        "analysis_mode": "Demo Mode (Color-Ratio Heuristic — Not Trained CNN)",
        "predicted_condition": condition,
        "confidence_pct": round(conf, 1),
        "top_candidates": [
            {"label": condition, "confidence_pct": round(conf, 1)},
        ],
        "visual_metrics": {
            "healthy_green_pct": round(green_pct, 1),
            "yellow_chlorosis_pct": round(yellow_pct, 1),
            "brown_lesion_pct": round(lesion_pct, 1),
        },
        "guidance": DISEASE_GUIDANCE[guidance_key],
        "notice": (
            f"DEMO MODE ACTIVE: {reason} This visual color check is an educational placeholder "
            "and must NOT be treated as a clinical plant pathology diagnosis. Run "
            "`python training/train_disease_model.py` with the PlantVillage dataset to enable "
            "the TensorFlow/Keras MobileNetV2 classifier."
        ),
    }
