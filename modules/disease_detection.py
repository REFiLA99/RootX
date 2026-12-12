"""
ROOTX – SmartFarm AI
Module 3: AI Crop Disease Detection

Runs ONNX Runtime inference when a trained PlantVillage model
(`models/disease_detection_model.onnx` + `models/disease_classes.json`) is present.
When trained weights or ONNX Runtime are unavailable, analysis is disabled rather
than returning an untrained color heuristic as a diagnosis.
"""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
DISEASE_MODEL_PATH = MODELS_DIR / "disease_detection_model.onnx"
DISEASE_CLASSES_PATH = MODELS_DIR / "disease_classes.json"

def _match_guidance(label: str) -> dict[str, Any]:
    low = label.lower().replace("___", " ").replace("_", " ")
    if "healthy" in low:
        return {
            "cause": "The model matched this image to a healthy PlantVillage class.",
            "why_it_occurs": "No disease cause is inferred from this image match.",
            "symptoms": "The reference class is healthy foliage; this is not a guarantee that the whole plant is disease-free.",
            "precautions": [
                "Continue checking both sides of leaves and new growth.",
                "Keep irrigation and nutrition balanced; avoid prolonged leaf wetness.",
            ],
            "next_steps": [
                "No disease treatment is indicated by this model match.",
                "Recheck if symptoms appear or spread.",
            ],
        }
    if "bacterial spot" in low:
        return {
            "cause": "Predicted disease class: bacterial spot. It is associated with Xanthomonas bacteria; the species can vary by host plant.",
            "why_it_occurs": "Warm conditions, prolonged leaf wetness, splashing rain or overhead irrigation, and infected seed or transplants can help bacterial spot spread.",
            "symptoms": "This category is associated with small dark or water-soaked spots, sometimes angular or surrounded by yellowing. Similar marks can have other causes.",
            "precautions": [
                "Use certified disease-free seed and healthy transplants.",
                "Avoid overhead watering; water at the soil line and allow foliage to dry.",
                "Do not handle plants while wet; clean tools between affected and healthy plants.",
                "Remove badly affected leaves or plants and dispose of them away from the crop; do not compost suspected infected material.",
                "Rotate away from tomato, pepper, and related hosts where practical; follow local crop guidance.",
            ],
            "next_steps": [
                "Inspect several plants and the undersides of leaves for whether spots are spreading.",
                "Do not apply a fungicide as a cure for a suspected bacterial disease. Use only locally registered products and label directions after confirming the problem.",
            ],
        }
    if "late blight" in low:
        return {
            "cause": "Late blight is caused by the oomycete Phytophthora infestans; the model cannot confirm the organism from a photograph.",
            "why_it_occurs": "Cool, humid weather and long periods of leaf wetness favor infection; wind-driven rain can spread it quickly.",
            "symptoms": "The category is associated with rapidly enlarging dark, water-soaked lesions, sometimes with pale growth under leaves in humid conditions.",
            "precautions": [
                "Avoid overhead irrigation and keep leaves dry where possible.",
                "Remove suspected infected plant material promptly; do not leave it in the field or compost.",
                "Use clean seed potatoes/transplants and rotate away from potato and tomato crops.",
                "Clean tools and avoid moving through wet crops.",
            ],
            "next_steps": [
                "Check neighboring plants promptly because late blight can spread quickly in favorable weather.",
                "Ask local extension services about confirmation and any currently registered crop protection product; follow its label.",
            ],
        }
    if "early blight" in low:
        return {
            "cause": "Early blight is commonly caused by Alternaria fungi; this image match does not confirm the pathogen.",
            "why_it_occurs": "Warm weather, repeated leaf wetness, stressed plants, and infected crop residue can favor infection and spread.",
            "symptoms": "The category is associated with brown spots that may develop concentric rings, often first on older leaves.",
            "precautions": [
                "Remove heavily affected lower leaves and crop residue; do not work among wet plants.",
                "Water at soil level, mulch to reduce soil splash, and improve spacing for airflow.",
                "Rotate away from tomato and potato crops and use healthy planting material.",
            ],
            "next_steps": [
                "Check whether spots have concentric rings and whether older leaves are affected first.",
                "Use fungicides only when locally recommended, registered for the crop, and applied according to the label.",
            ],
        }
    if "powdery mildew" in low:
        return {
            "cause": "Powdery mildew is caused by fungi in the powdery-mildew group; the exact species depends on the host plant.",
            "why_it_occurs": "Shaded, crowded canopies and favorable humidity can support outbreaks; conditions differ among crops.",
            "symptoms": "The category is associated with pale, powder-like patches on leaf surfaces, but the model does not verify that those patches are present in this photo.",
            "precautions": [
                "Improve airflow and avoid crowding plants.",
                "Remove heavily affected leaves and sanitize tools.",
                "Avoid excess nitrogen that produces dense, tender growth.",
            ],
            "next_steps": [
                "Check whether pale patches rub off like powder and inspect nearby plants.",
                "If treatment is needed, use only a crop-labeled product and follow its label; sulfur can injure some crops in hot weather.",
            ],
        }
    if "yellow leaf curl" in low:
        return {
            "cause": "Tomato yellow leaf curl is a viral disease commonly spread by whiteflies; a photo classifier cannot confirm the virus or vector.",
            "why_it_occurs": "Infected whiteflies can move the virus between plants, especially where susceptible crops and vector populations overlap.",
            "symptoms": "The category is associated with upward leaf curling, yellowing, and stunted growth; these signs can also have non-viral causes.",
            "precautions": [
                "Inspect leaf undersides for whiteflies and remove severely symptomatic plants where local guidance recommends it.",
                "Use healthy transplants and manage weeds that can host whiteflies.",
                "Use physical barriers or locally recommended vector management; follow pesticide labels and protect beneficial insects.",
            ],
            "next_steps": [
                "Check several plants for curling and stunting and look for whiteflies before choosing a treatment.",
                "There is no curative spray for a virus inside an infected plant; focus on prevention and vector management.",
            ],
        }
    if "mosaic virus" in low:
        return {
            "cause": "Mosaic symptoms can be caused by plant viruses; the image model cannot identify the virus or confirm infection.",
            "why_it_occurs": "Some mosaic viruses spread through infected seed or plant debris and can also spread on contaminated hands or tools; routes vary by virus.",
            "symptoms": "The category is associated with mottled light/dark green leaves and distortion, but nutrient stress and other diseases can look similar.",
            "precautions": [
                "Use certified seed and healthy transplants.",
                "Wash hands and disinfect tools after handling suspect plants.",
                "Remove severely affected plants if local crop guidance advises it; control weeds that may host the virus.",
            ],
            "next_steps": [
                "Compare several leaves and inspect the crop for spread; consider a plant diagnostic service for confirmation.",
                "Viruses have no curative pesticide treatment; avoid applying fungicides for mosaic symptoms.",
            ],
        }
    if "spider mite" in low:
        return {
            "cause": "The model matched a two-spotted spider mite category. Spider mites are pests, not a fungal or bacterial disease; the image cannot confirm mite presence.",
            "why_it_occurs": "Hot, dry, dusty conditions and stressed plants can support rapid mite population growth.",
            "symptoms": "Mites commonly cause fine pale stippling and sometimes webbing, especially on leaf undersides.",
            "precautions": [
                "Inspect leaf undersides with a hand lens for moving mites, eggs, or fine webbing.",
                "Reduce dust and water stress; conserve predatory mites and other beneficial insects.",
                "Remove badly infested leaves and avoid broad-spectrum sprays that can worsen mite outbreaks.",
            ],
            "next_steps": [
                "Confirm mites are present before treating; a strong water spray may dislodge some mites.",
                "If needed, choose a locally registered miticide and follow its label and harvest interval.",
            ],
        }
    if "citrus greening" in low or "huanglongbing" in low:
        return {
            "cause": "Citrus greening (huanglongbing) is associated with Candidatus Liberibacter bacteria and spread by citrus psyllids; this image match is not a diagnosis.",
            "why_it_occurs": "Infected planting material and psyllid vectors can spread the disease between citrus trees.",
            "symptoms": "The category can involve asymmetric leaf yellowing and blotchy mottling, but nutrient deficiencies can look similar.",
            "precautions": [
                "Use certified citrus planting material and inspect trees for psyllids.",
                "Do not move suspected infected citrus plants or budwood between orchards.",
                "Follow local plant-health authority guidance for reporting and vector management.",
            ],
            "next_steps": [
                "Seek a regulated plant diagnostic service promptly if citrus greening is suspected.",
                "There is no cure for an infected tree; do not remove trees based only on this model output.",
            ],
        }
    if "leaf mold" in low:
        return {
            "cause": "Tomato leaf mold is commonly associated with Passalora fulva; the image model cannot confirm the fungus.",
            "why_it_occurs": "High humidity, long leaf-wetness periods, and dense, poorly ventilated tomato canopies favor leaf mold.",
            "symptoms": "The category is associated with pale yellow patches on upper leaf surfaces and olive or gray fungal growth underneath.",
            "precautions": [
                "Increase spacing and airflow; ventilate protected growing areas.",
                "Water at soil level and avoid keeping foliage wet overnight.",
                "Remove affected leaves and crop residue; clean supports and tools between crops.",
            ],
            "next_steps": [
                "Inspect the underside of leaves for olive-gray growth and check humidity around the crop.",
                "If treatment is needed, use only a tomato-labeled product and follow its label.",
            ],
        }
    if "septoria" in low:
        return {
            "cause": "Septoria leaf spot of tomato is commonly caused by Septoria lycopersici; this model match does not confirm the pathogen.",
            "why_it_occurs": "The fungus can persist in crop debris and spread by splashing water, especially when leaves stay wet.",
            "symptoms": "The category is associated with small circular spots, often with pale centers and dark margins, beginning on lower leaves.",
            "precautions": [
                "Remove affected lower leaves and crop debris; avoid handling wet plants.",
                "Use mulch and soil-level watering to reduce splash; improve spacing for airflow.",
                "Rotate away from tomato and related hosts where practical.",
            ],
            "next_steps": [
                "Check whether spots have pale centers and whether symptoms start on lower leaves.",
                "Use only locally registered products and follow crop-label directions.",
            ],
        }
    if "target spot" in low:
        return {
            "cause": "Target spot is commonly associated with the fungus Corynespora cassiicola; a photograph cannot confirm the organism.",
            "why_it_occurs": "Warm, humid weather and repeated leaf wetness can favor infection and spread.",
            "symptoms": "The category is associated with brown lesions that may show concentric rings; other leaf spots can look similar.",
            "precautions": [
                "Reduce prolonged leaf wetness and improve canopy airflow.",
                "Remove badly affected leaves and crop debris; clean tools between plants.",
                "Avoid overhead irrigation where practical.",
            ],
            "next_steps": [
                "Compare lesions on several leaves and check for concentric rings before deciding on treatment.",
                "Use only locally registered crop products and follow the label.",
            ],
        }
    if "leaf scorch" in low:
        return {
            "cause": "The PlantVillage leaf-scorch class is associated with a fungal leaf disease; this image cannot identify the fungus.",
            "why_it_occurs": "Infection and spread can be favored by wet foliage and infected plant debris, but crop and local conditions matter.",
            "symptoms": "The category is associated with reddish-brown or dark lesions and scorched-looking areas along leaves.",
            "precautions": [
                "Remove badly affected leaves and crop debris; avoid moving between wet plants.",
                "Water at soil level and improve airflow around plants.",
                "Use clean planting material and sanitize tools.",
            ],
            "next_steps": [
                "Inspect additional leaves and nearby plants for a similar pattern.",
                "Confirm the crop-specific cause before using a pesticide.",
            ],
        }
    if "cercospora" in low or "gray leaf spot" in low or "leaf spot" in low:
        return {
            "cause": "This leaf-spot class is associated with a crop-specific fungal pathogen; the classifier cannot confirm which organism is present.",
            "why_it_occurs": "Infected crop residue, splash from rain or irrigation, and long periods of leaf wetness can contribute to fungal leaf-spot spread.",
            "symptoms": "The category can involve tan, gray, or dark spots with margins or halos; similar marks can also result from other diseases or stress.",
            "precautions": [
                "Remove affected crop residue and avoid working among wet plants.",
                "Water at soil level, improve airflow, and rotate crops when appropriate for the host.",
                "Clean tools and use healthy planting material.",
            ],
            "next_steps": [
                "Inspect several plants and compare the spot pattern with a crop-specific guide.",
                "Use only locally registered products for the crop and follow label directions.",
            ],
        }
    if "rust" in low:
        cause = "Rust is a fungal disease group; the exact fungus depends on the crop and cannot be identified from this image."
        why = "Long leaf-wetness periods and humid conditions often favor rust infection; wind can move spores."
        symptoms = "Rust categories are associated with orange, yellow, or brown powdery pustules, often on leaf undersides."
    elif "black rot" in low or "apple scab" in low or "esca" in low or "leaf blight" in low:
        cause = "This PlantVillage class is associated with a fungal disease group; a photo match cannot identify a pathogen."
        why = "Infected crop residue, wet foliage, poor airflow, and crop-specific weather can contribute; the relevant factors vary by disease and host."
        symptoms = "Fungal leaf-spot categories can cause dark or tan lesions, sometimes with yellow margins; check multiple leaves for a consistent pattern."
    else:
        cause = "This is a PlantVillage image-class match, not laboratory identification of a pathogen."
        why = "Weather, leaf wetness, pests, plant stress, nutrition, and crop hygiene can all affect leaf symptoms; this photo alone cannot establish the cause."
        symptoms = "The model matched a known PlantVillage category. Compare the pictured leaf with the typical symptoms for that crop and inspect more than one plant."

    return {
        "cause": cause,
        "why_it_occurs": why,
        "symptoms": symptoms,
        "precautions": [
            "Inspect both sides of several leaves and check whether symptoms are spreading.",
            "Keep foliage dry where practical, improve airflow, and avoid moving from affected to healthy plants with unclean tools.",
            "Remove badly affected material and dispose of it safely; rotate crops when appropriate for the host.",
        ],
        "next_steps": [
            "Compare the symptoms with a trusted crop-specific guide before treatment.",
            "Use only products registered for the crop and follow the label, local regulations, and harvest interval.",
        ],
    }


def _supported_plant_groups(class_names: list[str]) -> list[str]:
    return list(
        dict.fromkeys(
            _display_plant_group(class_name)
            for class_name in class_names
        )
    )


def _display_plant_group(class_name: str) -> str:
    return class_name.split("___", 1)[0].replace("_", " ").strip()


def _prediction_details(class_name: str) -> dict[str, str | None]:
    plant_name, separator, condition = class_name.partition("___")
    if not separator:
        condition = plant_name
    condition_name = condition.replace("_", " ").strip()
    is_healthy = "healthy" in condition_name.lower()
    return {
        "plant_group": _display_plant_group(class_name),
        "disease": None if is_healthy else condition_name,
    }


def _classification_scope_notice(class_names: list[str]) -> str:
    supported_plants = _supported_plant_groups(class_names)
    plant_list = ", ".join(supported_plants)
    return (
        f"This model compares images against {len(class_names)} PlantVillage classes "
        f"across {len(supported_plants)} plant groups: {plant_list}. It does not identify "
        "the plant species or cover every plant disease or pest. It always selects from "
        "these classes, so an unsupported plant may receive an unrelated match even when "
        "the score is high. This is not a diagnosis; confirm the plant and symptoms with "
        "a qualified local expert before treatment."
    )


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


def _image_evidence(rgb_img: Image.Image) -> dict[str, Any]:
    resized = rgb_img.resize((224, 224))
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    brightness = (red + green + blue) / 3.0
    visible = (brightness > 0.08) & (brightness < 0.94)
    if np.sum(visible) < 50:
        visible = np.ones_like(brightness, dtype=bool)

    green_dominant = (green > red * 1.08) & (green > blue * 1.12) & (green > 0.20)
    yellow_toned = (red > 0.42) & (green > 0.40) & (blue < 0.35) & (np.abs(red - green) < 0.18)
    brown_or_dark_toned = (red >= green) & (red > 0.15) & (green < 0.42) & (blue < 0.32)
    dark_toned = (brightness < 0.24) & (green < 0.36)

    color_group = np.zeros(green.shape, dtype=np.uint8)
    color_group[green_dominant] = 1
    color_group[(color_group == 0) & yellow_toned] = 2
    color_group[(color_group == 0) & (brown_or_dark_toned | dark_toned)] = 3

    visible_groups = color_group[visible]
    green_pct = float(np.mean(visible_groups == 1) * 100.0)
    yellow_pct = float(np.mean(visible_groups == 2) * 100.0)
    brown_pct = float(np.mean(visible_groups == 3) * 100.0)
    other_pct = max(0.0, 100.0 - green_pct - yellow_pct - brown_pct)
    appearance = (
        f"Approximate visible-pixel colors: {green_pct:.1f}% green-dominant, "
        f"{yellow_pct:.1f}% yellow-toned, {brown_pct:.1f}% brown/dark-toned, "
        f"and {other_pct:.1f}% other."
    )

    # Highlight discolored pixels close to green pixels as visual cues, not lesions.
    green_mask = Image.fromarray(green_dominant.astype(np.uint8) * 255)
    near_green = np.asarray(green_mask.filter(ImageFilter.MaxFilter(19))) > 0
    highlight_mask = (yellow_toned | brown_or_dark_toned | dark_toned) & near_green & visible
    highlighted_image_data_uri = None
    if int(np.sum(highlight_mask)) >= 8:
        preview = rgb_img.copy()
        preview.thumbnail((512, 512))
        mask_image = Image.fromarray(highlight_mask.astype(np.uint8) * 255).resize(
            preview.size,
            resample=Image.Resampling.NEAREST,
        )
        overlay = Image.new("RGBA", preview.size, (230, 52, 48, 0))
        overlay.putalpha(mask_image.point(lambda value: 105 if value else 0))
        marked = Image.alpha_composite(preview.convert("RGBA"), overlay).convert("RGB")
        encoded = BytesIO()
        marked.save(encoded, format="PNG")
        highlighted_image_data_uri = (
            "data:image/png;base64,"
            + base64.b64encode(encoded.getvalue()).decode("ascii")
        )

    return {
        "appearance_description": appearance,
        "visual_metrics": {
            "green_dominant_pct": round(green_pct, 1),
            "yellow_toned_pct": round(yellow_pct, 1),
            "brown_or_dark_toned_pct": round(brown_pct, 1),
            "other_colors_pct": round(other_pct, 1),
        },
        "highlighted_image_data_uri": highlighted_image_data_uri,
        "highlight_note": (
            "Red overlay marks approximate yellow/brown/dark color patches near green "
            "pixels. It is not lesion segmentation; shadows, background, aging, and "
            "lighting can also be highlighted."
        ),
    }


def _describe_image_appearance(rgb_img: Image.Image, status: dict[str, Any]) -> dict[str, Any]:
    """Report pixel color proportions without inferring plant health or disease."""
    evidence = _image_evidence(rgb_img)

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
        "appearance_description": evidence["appearance_description"],
        "visual_metrics": evidence["visual_metrics"],
        "visual_evidence": evidence,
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
    primary_class = class_names[int(top_indices[0])]
    prediction = _prediction_details(primary_class)
    guidance = _match_guidance(primary_class)
    visual_evidence = _image_evidence(rgb_img)
    return {
        "classification_available": True,
        "is_demo_mode": False,
        "is_diagnosis": False,
        "analysis_mode": f"ONNX Runtime MobileNetV2 (v{status['runtime_version']})",
        "predicted_condition": primary["label"],
        "predicted_disease": prediction["disease"],
        "predicted_plant_group": prediction["plant_group"],
        "confidence_pct": primary["confidence_pct"],
        "top_candidates": top_candidates,
        "supported_plants": _supported_plant_groups(class_names),
        "scope_notice": _classification_scope_notice(class_names),
        "appearance_description": visual_evidence["appearance_description"],
        "visual_metrics": visual_evidence["visual_metrics"],
        "visual_evidence": visual_evidence,
        "guidance": guidance,
        "notice": (
            "The score is an uncalibrated model output, not the probability that a disease "
            "is present. A class match does not confirm a pathogen."
        ),
    }
