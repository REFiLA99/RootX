"""
ROOTX – SmartFarm AI
Module 2: Soil Nutrient & pH Analysis

Evaluates Nitrogen (N), Phosphorus (P), Potassium (K), and Soil pH levels,
computes a transparent Soil Health Index, identifies deficiencies or excesses,
and provides practical organic & mineral soil improvement advice.
"""

from __future__ import annotations

from typing import Any

# Dataset-calibrated / general agronomic reference bands
NUTRIENT_BENCHMARKS: dict[str, dict[str, Any]] = {
    "N": {
        "name": "Nitrogen (N)",
        "low": 40.0,
        "high": 100.0,
        "unit": "ratio / kg/ha eq.",
        "low_advice": "Apply organic compost, farmyard manure (FYM), green manuring (dhaincha/sunhemp), or split urea/neem-coated urea doses.",
        "high_advice": "Avoid excess Nitrogen fertilizers this cycle to prevent lodging, lush pest-prone foliage, and groundwater nitrate leaching.",
        "optimal_advice": "Maintain current Nitrogen balance with split application matched to crop growth stages.",
    },
    "P": {
        "name": "Phosphorus (P)",
        "low": 30.0,
        "high": 80.0,
        "unit": "ratio / kg/ha eq.",
        "low_advice": "Incorporate Single Super Phosphate (SSP), DAP, bone meal, or Phosphate Solubilizing Bacteria (PSB) at sowing.",
        "high_advice": "Skip basal Phosphorus fertilization this season; excess P can lock up Zinc and Iron uptake.",
        "optimal_advice": "Phosphorus is well balanced for root establishment and flowering.",
    },
    "K": {
        "name": "Potassium (K)",
        "low": 30.0,
        "high": 85.0,
        "unit": "ratio / kg/ha eq.",
        "low_advice": "Supplement with Muriate of Potash (MOP), wood ash, or potash-rich compost to improve drought and disease resilience.",
        "high_advice": "Reduce Potassium inputs temporarily; very high K can antagonize Magnesium and Calcium uptake.",
        "optimal_advice": "Potassium level supports strong stem strength, water regulation, and grain/fruit quality.",
    },
}


def classify_ph(ph: float) -> dict[str, str]:
    """Classify soil pH and suggest practical remediation."""
    if ph < 5.5:
        return {
            "status": "Strongly Acidic",
            "color": "#d97706",
            "impact": "Low pH can reduce Phosphorus availability and increase Aluminum/Manganese toxicity.",
            "suggestion": "Apply agricultural lime (calcium carbonate) or dolomite mixed into topsoil 3–4 weeks before sowing, plus organic compost.",
        }
    if 5.5 <= ph < 6.0:
        return {
            "status": "Slightly Acidic",
            "color": "#65a30d",
            "impact": "Suitable for acid-tolerant crops (tea, coffee, potato, rice), though legumes prefer closer to neutral.",
            "suggestion": "Monitor pH annually and add well-rotted compost or light liming if growing pulses.",
        }
    if 6.0 <= ph <= 7.5:
        return {
            "status": "Neutral (Optimal)",
            "color": "#16a34a",
            "impact": "Optimal pH window where N, P, K, and most micronutrients remain readily bio-available.",
            "suggestion": "Preserve pH stability through crop residue mulching and balanced organic matter.",
        }
    if 7.5 < ph <= 8.2:
        return {
            "status": "Slightly Alkaline",
            "color": "#ca8a04",
            "impact": "Mild alkalinity may gradually reduce Iron, Zinc, and Phosphorus uptake.",
            "suggestion": "Incorporate gypsum, elemental sulfur, or acidic organic compost/green manure.",
        }
    return {
        "status": "Strongly Alkaline / Sodic",
        "color": "#dc2626",
        "impact": "High pH severely restricts micronutrient availability and weakens soil structure.",
        "suggestion": "Test soil ESP/EC at a lab; apply recommended gypsum with proper drainage leaching and green manuring.",
    }


def analyze_soil(n: float, p: float, k: float, ph: float) -> dict[str, Any]:
    """Analyze N, P, K, and pH and return structured indicators and improvement guidance."""
    if not (0 <= n <= 300 and 0 <= p <= 300 and 0 <= k <= 350 and 0 <= ph <= 14):
        raise ValueError(
            "Soil values out of valid range (N: 0–300, P: 0–300, K: 0–350, pH: 0–14)."
        )

    values = {"N": float(n), "P": float(p), "K": float(k)}
    nutrient_results: list[dict[str, Any]] = []
    sub_scores: list[float] = []

    for code, val in values.items():
        bench = NUTRIENT_BENCHMARKS[code]
        low, high = bench["low"], bench["high"]
        if val < low:
            status = "Insufficient (Low)"
            badge = "warning"
            advice = bench["low_advice"]
            score = max(25.0, (val / low) * 75.0)
        elif val > high:
            status = "Excessive (High)"
            badge = "info"
            advice = bench["high_advice"]
            excess_ratio = (val - high) / high
            score = max(45.0, 90.0 - excess_ratio * 35.0)
        else:
            status = "Optimal"
            badge = "success"
            advice = bench["optimal_advice"]
            score = 95.0

        sub_scores.append(score)
        nutrient_results.append(
            {
                "code": code,
                "name": bench["name"],
                "value": val,
                "ideal_low": low,
                "ideal_high": high,
                "status": status,
                "badge": badge,
                "advice": advice,
                "score": round(score, 1),
            }
        )

    ph_info = classify_ph(float(ph))
    # pH contribution to overall index
    if 6.0 <= ph <= 7.5:
        ph_score = 98.0
    elif 5.5 <= ph < 6.0 or 7.5 < ph <= 8.0:
        ph_score = 78.0
    else:
        ph_score = max(30.0, 75.0 - abs(ph - 6.75) * 14.0)

    soil_health_index = round((sum(sub_scores) + ph_score) / 4.0, 1)

    deficient = [r["name"] for r in nutrient_results if "Insufficient" in r["status"]]
    excessive = [r["name"] for r in nutrient_results if "Excessive" in r["status"]]

    if not deficient and not excessive and ph_info["status"] == "Neutral (Optimal)":
        summary = "Balanced soil fertility profile with optimal pH."
    else:
        parts = []
        if deficient:
            parts.append(f"Low {', '.join(deficient)}")
        if excessive:
            parts.append(f"High {', '.join(excessive)}")
        if ph_info["status"] != "Neutral (Optimal)":
            parts.append(f"pH: {ph_info['status']}")
        summary = "; ".join(parts)

    return {
        "inputs": {"N": float(n), "P": float(p), "K": float(k), "ph": float(ph)},
        "nutrients": nutrient_results,
        "ph_analysis": ph_info,
        "soil_health_index": soil_health_index,
        "deficient_nutrients": deficient,
        "excessive_nutrients": excessive,
        "summary": summary,
        "lab_disclaimer": (
            "Note: These ratings are dataset-calibrated general estimates based on the values "
            "you entered, NOT an accredited soil laboratory report. Always verify fertilizer doses "
            "using a Soil Health Card or certified soil testing lab."
        ),
    }
