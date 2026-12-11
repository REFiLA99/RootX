"""
ROOTX – SmartFarm AI
Module 3: AI Crop Disease Detection

Runs ONNX Runtime inference when a trained PlantVillage model
(`models/disease_detection_model.onnx` + `models/disease_classes.json`) is present.
When trained weights or ONNX Runtime are unavailable, analysis is disabled rather
than returning an untrained color heuristic as a diagnosis.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DISEASE_MODEL_PATH = MODELS_DIR / "disease_detection_model.onnx"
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


_MODEL_STATUS_CACHE: dict[str, Any] | None = None


def check_disease_model_status() -> dict[str, Any]:
    """Load the trained ONNX classifier once and report whether inference is ready."""
    global _MODEL_STATUS_CACHE
    weights_exist = DISEASE_MODEL_PATH.exists() and DISEASE_CLASSES_PATH.exists()
    if not weights_exist:
        return {
            "runtime_version": None,
            "model_error": "Trained PlantVillage ONNX model or class metadata is not installed.",
            "weights_exist": False,
            "ready_for_inference": False,
            "model_path": str(DISEASE_MODEL_PATH),
        }

    if _MODEL_STATUS_CACHE is not None:
        return _MODEL_STATUS_CACHE

    try:
        import onnxruntime as ort

        with open(DISEASE_CLASSES_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        class_names: list[str] = meta["class_names"]
        img_size = tuple(meta.get("img_size", [224, 224]))
        if len(class_names) < 2:
            raise ValueError("The classifier metadata must contain at least two classes.")

        session = ort.InferenceSession(
            str(DISEASE_MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("The ONNX classifier must have one input and one output.")
        output_class_count = outputs[0].shape[-1]
        if isinstance(output_class_count, int) and output_class_count != len(class_names):
            raise ValueError("The ONNX output size does not match the class metadata.")

        _MODEL_STATUS_CACHE = {
            "runtime_version": ort.__version__,
            "model_error": None,
            "weights_exist": True,
            "ready_for_inference": True,
            "model_path": str(DISEASE_MODEL_PATH),
            "session": session,
            "input_name": inputs[0].name,
            "class_names": class_names,
            "img_size": img_size,
        }
    except Exception as exc:
        _MODEL_STATUS_CACHE = {
            "runtime_version": None,
            "model_error": str(exc),
            "weights_exist": True,
            "ready_for_inference": False,
            "model_path": str(DISEASE_MODEL_PATH),
        }
    return _MODEL_STATUS_CACHE


def analyze_leaf_image(image: Image.Image) -> dict[str, Any]:
    """
    Analyze an uploaded leaf image, returning only a neutral color summary if
    the trained classifier or ONNX Runtime is unavailable.
    """
    rgb_img = image.convert("RGB")
    status = check_disease_model_status()

    if not status["ready_for_inference"]:
        return _describe_image_appearance(rgb_img, status)

    return _run_onnx_inference(rgb_img, status)


def _describe_image_appearance(rgb_img: Image.Image, status: dict[str, Any]) -> dict[str, Any]:
    """Report pixel color proportions without inferring plant health or disease."""
    resized = rgb_img.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    brightness = (red + green + blue) / 3.0
    visible = (brightness > 0.08) & (brightness < 0.94)
    if np.sum(visible) < 50:
        visible = np.ones_like(brightness, dtype=bool)

    red, green, blue = red[visible], green[visible], blue[visible]
    color_group = np.zeros(green.shape, dtype=np.uint8)
    green_dominant = (green > red * 1.08) & (green > blue * 1.12) & (green > 0.20)
    yellow_toned = (red > 0.42) & (green > 0.40) & (blue < 0.35) & (np.abs(red - green) < 0.18)
    brown_or_dark_toned = (red >= green) & (red > 0.15) & (green < 0.42) & (blue < 0.32)

    color_group[green_dominant] = 1
    color_group[(color_group == 0) & yellow_toned] = 2
    color_group[(color_group == 0) & brown_or_dark_toned] = 3

    green_pct = float(np.mean(color_group == 1) * 100.0)
    yellow_pct = float(np.mean(color_group == 2) * 100.0)
    brown_pct = float(np.mean(color_group == 3) * 100.0)
    other_pct = max(0.0, 100.0 - green_pct - yellow_pct - brown_pct)
    appearance = (
        f"Among visible image pixels, approximately {green_pct:.1f}% are green-dominant, "
        f"{yellow_pct:.1f}% yellow-toned, {brown_pct:.1f}% brown/dark-toned, and "
        f"{other_pct:.1f}% other colors."
    )

    if not status["weights_exist"]:
        notice = (
            "Disease classification is unavailable because the trained PlantVillage model "
            "is not installed. This color summary does not identify a plant or diagnose disease."
        )
    else:
        notice = (
            "Disease classification is unavailable because ONNX Runtime could not load "
            f"the trained model ({status['model_error']}). This color summary does not diagnose disease."
        )

    return {
        "classification_available": False,
        "analysis_mode": "Image color summary (not disease classification)",
        "predicted_condition": None,
        "confidence_pct": None,
        "appearance_description": appearance,
        "visual_metrics": {
            "green_dominant_pct": round(green_pct, 1),
            "yellow_toned_pct": round(yellow_pct, 1),
            "brown_or_dark_toned_pct": round(brown_pct, 1),
            "other_colors_pct": round(other_pct, 1),
        },
        "notice": notice,
    }


def _run_onnx_inference(rgb_img: Image.Image, status: dict[str, Any]) -> dict[str, Any]:
    class_names: list[str] = status["class_names"]
    img_size: tuple[int, int] = status["img_size"]
    resized = rgb_img.resize(img_size)
    arr = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)

    outputs = status["session"].run(None, {status["input_name"]: batch})
    preds = outputs[0][0]
    if len(preds) != len(class_names):
        raise RuntimeError("The ONNX model output no longer matches its class metadata.")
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
        "classification_available": True,
        "is_demo_mode": False,
        "analysis_mode": f"ONNX Runtime MobileNetV2 (v{status['runtime_version']})",
        "predicted_condition": primary["label"],
        "confidence_pct": primary["confidence_pct"],
        "top_candidates": top_candidates,
        "visual_metrics": None,
        "guidance": guidance,
        "notice": (
            "PlantVillage model match only; the score is not calibrated certainty or a "
            "confirmed field diagnosis. Confirm important decisions with a local expert."
        ),
    }
