"""
ROOTX – SmartFarm AI
Module 5: Smart Irrigation Advisor

Combines user-supplied soil moisture estimates (when available), crop water
requirements, and current/forecast weather conditions to recommend whether
irrigation is needed, how much water to apply, and water-saving practices.
Explicitly states that readings are manual unless IoT hardware is connected.
"""

from __future__ import annotations

from typing import Any

from modules.regional_data import CROP_INFO

# Optimal soil moisture band (%) and crop evapotranspiration demand tier
CROP_MOISTURE_PROFILES: dict[str, dict[str, Any]] = {
    "rice": {"min_moisture": 65.0, "target_moisture": 82.0, "base_mm": 35.0, "tier": "High"},
    "banana": {"min_moisture": 55.0, "target_moisture": 75.0, "base_mm": 30.0, "tier": "High"},
    "coconut": {"min_moisture": 50.0, "target_moisture": 70.0, "base_mm": 28.0, "tier": "High"},
    "jute": {"min_moisture": 55.0, "target_moisture": 75.0, "base_mm": 26.0, "tier": "High"},
    "coffee": {"min_moisture": 50.0, "target_moisture": 70.0, "base_mm": 24.0, "tier": "High"},
    "papaya": {"min_moisture": 45.0, "target_moisture": 65.0, "base_mm": 22.0, "tier": "Medium-High"},
    "cotton": {"min_moisture": 35.0, "target_moisture": 58.0, "base_mm": 22.0, "tier": "Medium"},
    "maize": {"min_moisture": 40.0, "target_moisture": 62.0, "base_mm": 22.0, "tier": "Medium"},
    "chickpea": {"min_moisture": 28.0, "target_moisture": 48.0, "base_mm": 15.0, "tier": "Low"},
    "lentil": {"min_moisture": 28.0, "target_moisture": 48.0, "base_mm": 15.0, "tier": "Low"},
    "mothbeans": {"min_moisture": 25.0, "target_moisture": 45.0, "base_mm": 12.0, "tier": "Low"},
}


def recommend_irrigation(
    *,
    crop: str,
    soil_moisture_pct: float | None,
    temperature_c: float,
    humidity_pct: float,
    expected_rain_mm: float,
    growth_stage: str = "Vegetative / Active Growth",
) -> dict[str, Any]:
    """Compute rule-based + weather-adjusted irrigation recommendation."""
    crop_key = crop.strip().lower()
    crop_meta = CROP_INFO.get(crop_key, {})
    profile = CROP_MOISTURE_PROFILES.get(
        crop_key,
        {"min_moisture": 40.0, "target_moisture": 62.0, "base_mm": 20.0, "tier": "Medium"},
    )

    stage_factor = {
        "Germination / Seedling": 0.75,
        "Vegetative / Active Growth": 1.0,
        "Flowering / Grain Filling (Critical)": 1.2,
        "Maturity / Pre-Harvest": 0.65,
    }.get(growth_stage, 1.0)

    # Simple thermal-humidity evaporation demand modifier
    evap_modifier = 1.0
    if temperature_c >= 34.0:
        evap_modifier += 0.22
    elif temperature_c <= 18.0:
        evap_modifier -= 0.15

    if humidity_pct <= 40.0:
        evap_modifier += 0.15
    elif humidity_pct >= 80.0:
        evap_modifier -= 0.15

    effective_rain = expected_rain_mm * 0.75
    raw_demand_mm = profile["base_mm"] * stage_factor * max(0.6, evap_modifier)

    moisture_note = ""
    if soil_moisture_pct is not None:
        if soil_moisture_pct < profile["min_moisture"]:
            deficit_ratio = (profile["target_moisture"] - soil_moisture_pct) / max(
                profile["target_moisture"], 1.0
            )
            net_need_mm = max(0.0, raw_demand_mm * (0.85 + deficit_ratio) - effective_rain)
            moisture_note = (
                f"Entered soil moisture ({soil_moisture_pct:.0f}%) is below {crop.title()}'s "
                f"minimum comfort threshold ({profile['min_moisture']:.0f}%)."
            )
        elif soil_moisture_pct >= profile["target_moisture"]:
            net_need_mm = 0.0
            moisture_note = (
                f"Entered soil moisture ({soil_moisture_pct:.0f}%) already meets or exceeds "
                f"the target range ({profile['target_moisture']:.0f}%)."
            )
        else:
            net_need_mm = max(0.0, (raw_demand_mm * 0.65) - effective_rain)
            moisture_note = (
                f"Entered soil moisture ({soil_moisture_pct:.0f}%) is moderate "
                f"(between {profile['min_moisture']:.0f}% and {profile['target_moisture']:.0f}%)."
            )
    else:
        net_need_mm = max(0.0, raw_demand_mm - effective_rain)
        moisture_note = (
            "No soil moisture reading provided; estimate uses crop water demand and weather conditions."
        )

    if expected_rain_mm >= 15.0 or net_need_mm < 4.0:
        decision = "Skip / Delay Irrigation"
        status_level = "success" if expected_rain_mm < 25.0 else "info"
        water_mm = 0.0
        schedule = (
            "Hold irrigation for 24–48 hours and re-check topsoil moisture by hand-feel "
            "(squeeze test at 10–15 cm depth) after expected rainfall."
        )
    elif net_need_mm >= 20.0:
        decision = "Irrigate Today (Priority)"
        status_level = "warning"
        water_mm = round(net_need_mm, 1)
        schedule = (
            f"Apply ~{water_mm:.1f} mm ({water_mm * 10:,.0f} litres/ha or ~{water_mm * 4047:,.0f} litres/acre) "
            "during early morning (5:30–8:30 AM) or late evening to minimize evaporation."
        )
    else:
        decision = "Schedule Light Supplemental Irrigation"
        status_level = "info"
        water_mm = round(net_need_mm, 1)
        schedule = (
            f"Apply light irrigation (~{water_mm:.1f} mm) within 24 hours, especially if topsoil "
            "feels dry 5 cm below the surface."
        )

    water_saving_tips = [
        "Use drip or micro-sprinkler irrigation where possible to save 30–50% water over flood irrigation.",
        "Apply 5 cm organic straw or crop-residue mulch around plant rows to cut soil evaporation.",
        "Irrigate strictly at early morning or dusk; midday watering loses significant water to heat & wind.",
        "In furrow-irrigated row crops, alternate-furrow irrigation keeps roots moist with lower volume.",
    ]

    return {
        "crop": crop_key,
        "decision": decision,
        "status_level": status_level,
        "water_needed_mm": water_mm,
        "seasonal_crop_need_mm": crop_meta.get("water_need_mm", 600),
        "demand_tier": profile["tier"],
        "target_moisture_range": f"{profile['min_moisture']:.0f}% – {profile['target_moisture']:.0f}%",
        "moisture_note": moisture_note,
        "watering_suggestion": schedule,
        "water_saving_tips": water_saving_tips,
        "hardware_disclaimer": (
            "Manual Entry / Weather-Assisted Estimate: ROOTX is not claiming live IoT field-sensor "
            "telemetry unless physical soil probes are connected."
        ),
    }
