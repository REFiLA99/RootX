"""
ROOTX – SmartFarm AI
Regional Indian Agricultural Reference, Crop Guidance & Multilingual Helpers

Provides Indian state/district presets, seasonal suitability (Kharif/Rabi/Zaid),
per-crop cultivation advice, and English/Hindi UI label translations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Indian state and union-territory districts are sourced from the data file in
# data/indian_state_districts.json. Existing regional guidance remains illustrative.
INDIAN_REGIONS: dict[str, dict[str, Any]] = {
    "Custom / Manual Input": {
        "districts": ["Manual Entry"],
        "climate_zone": "User-specified",
        "dominant_soil": "Specify via Soil Test",
        "defaults": {"N": 80, "P": 45, "K": 45, "ph": 6.5, "temperature": 26.0, "humidity": 72.0, "rainfall": 140.0},
        "note": "Enter your exact soil lab report and local weather values.",
    },
    "Punjab": {
        "districts": ["Ludhiana", "Amritsar", "Patiala", "Bathinda", "Jalandhar"],
        "climate_zone": "Semi-Arid to Sub-Humid Alluvial Plains",
        "dominant_soil": "Alluvial (Loamy to Sandy Loam)",
        "defaults": {"N": 95, "P": 50, "K": 42, "ph": 7.2, "temperature": 25.0, "humidity": 65.0, "rainfall": 90.0},
        "note": "Strong Kharif paddy/cotton & Rabi wheat/maize belt; monitor groundwater and alkaline pH.",
    },
    "Maharashtra": {
        "districts": ["Pune", "Nashik", "Nagpur", "Aurangabad", "Kolhapur"],
        "climate_zone": "Tropical Monsoon & Deccan Plateau",
        "dominant_soil": "Black Cotton (Regur) & Lateritic",
        "defaults": {"N": 105, "P": 46, "K": 25, "ph": 6.8, "temperature": 27.0, "humidity": 68.0, "rainfall": 115.0},
        "note": "Suited for cotton, pigeonpeas, grapes, pomegranate, and sugarcane/banana in irrigated pockets.",
    },
    "Uttar Pradesh": {
        "districts": ["Lucknow", "Varanasi", "Kanpur", "Meerut", "Agra"],
        "climate_zone": "Indo-Gangetic Sub-Humid Plains",
        "dominant_soil": "Fertile Alluvial Soil",
        "defaults": {"N": 85, "P": 48, "K": 40, "ph": 7.0, "temperature": 26.0, "humidity": 70.0, "rainfall": 130.0},
        "note": "Diverse cropping across Kharif (rice, maize, pulses) and Rabi (lentil, chickpea, mango orchards).",
    },
    "Karnataka": {
        "districts": ["Bengaluru Rural", "Mysuru", "Dharwad", "Belagavi", "Chikkamagaluru"],
        "climate_zone": "Deccan Plateau & Western Ghats",
        "dominant_soil": "Red Loamy, Black & Laterite Coffee Soils",
        "defaults": {"N": 90, "P": 38, "K": 36, "ph": 6.2, "temperature": 24.5, "humidity": 72.0, "rainfall": 145.0},
        "note": "Malnad supports coffee/coconut; northern plains favour cotton, pigeonpeas, and maize.",
    },
    "Tamil Nadu": {
        "districts": ["Coimbatore", "Thanjavur", "Madurai", "Salem", "Tiruchirappalli"],
        "climate_zone": "Tropical Wet-Dry & Coastal Plains",
        "dominant_soil": "Red Loam, Deltaic Alluvial & Black Soil",
        "defaults": {"N": 82, "P": 44, "K": 45, "ph": 6.6, "temperature": 28.5, "humidity": 78.0, "rainfall": 160.0},
        "note": "Cauvery delta favours rice/banana; western zone favours coconut, cotton, and pulses.",
    },
    "West Bengal": {
        "districts": ["Bardhaman", "Nadia", "Murshidabad", "Hooghly", "Darjeeling"],
        "climate_zone": "Humid Sub-Tropical & Gangetic Delta",
        "dominant_soil": "Deltaic Alluvial & Red Lateritic",
        "defaults": {"N": 88, "P": 46, "K": 42, "ph": 6.4, "temperature": 26.5, "humidity": 84.0, "rainfall": 210.0},
        "note": "High humidity and monsoon rainfall strongly favour jute, rice, and banana.",
    },
    "Madhya Pradesh": {
        "districts": ["Indore", "Bhopal", "Jabalpur", "Ujjain", "Gwalior"],
        "climate_zone": "Central Highlands Semi-Arid / Sub-Humid",
        "dominant_soil": "Medium-Deep Black & Mixed Red-Black",
        "defaults": {"N": 45, "P": 62, "K": 55, "ph": 7.1, "temperature": 25.0, "humidity": 52.0, "rainfall": 95.0},
        "note": "Major pulse hub (chickpea, lentil, blackgram, pigeonpeas) alongside maize and cotton.",
    },
    "Andhra Pradesh": {
        "districts": ["Guntur", "Krishna", "East Godavari", "Anantapur", "Chittoor"],
        "climate_zone": "Coastal Humid to Rayalaseema Semi-Arid",
        "dominant_soil": "Coastal Alluvial, Black Cotton & Red Sandy",
        "defaults": {"N": 92, "P": 48, "K": 44, "ph": 6.7, "temperature": 28.0, "humidity": 76.0, "rainfall": 155.0},
        "note": "Coastal districts excel in rice, banana, coconut; Rayalaseema suits groundnut, pulses, pomegranate.",
    },
    "Kerala": {
        "districts": ["Thrissur", "Palakkad", "Wayanad", "Kottayam", "Kozhikode"],
        "climate_zone": "Tropical Monsoon Wet Coastal & Highland",
        "dominant_soil": "Acidic Lateritic & Forest Loam",
        "defaults": {"N": 65, "P": 32, "K": 38, "ph": 5.7, "temperature": 26.5, "humidity": 88.0, "rainfall": 240.0},
        "note": "Acidic pH and heavy rainfall strongly favour coconut, coffee, banana, papaya, and rice.",
    },
    "Himachal Pradesh": {
        "districts": ["Shimla", "Kullu", "Kangra", "Solan", "Mandi"],
        "climate_zone": "Temperate & Sub-Alpine Himalayan",
        "dominant_soil": "Mountain Brown Forest & Podzolic",
        "defaults": {"N": 30, "P": 125, "K": 195, "ph": 6.0, "temperature": 20.5, "humidity": 82.0, "rainfall": 115.0},
        "note": "Cool temperate valleys favour apple orchards, kidneybeans, and off-season horticulture.",
    },
}

_DISTRICT_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "indian_state_districts.json"
)
with _DISTRICT_DATA_PATH.open(encoding="utf-8") as district_file:
    _district_rows: list[dict[str, Any]] = json.load(district_file)

INDIAN_DISTRICTS: dict[str, list[str]] = {
    row["name"]: row["districts"] for row in _district_rows
}

for _state_name, _districts in INDIAN_DISTRICTS.items():
    if _state_name in INDIAN_REGIONS:
        INDIAN_REGIONS[_state_name]["districts"] = _districts
    else:
        INDIAN_REGIONS[_state_name] = {
            "districts": _districts,
            "climate_zone": "Varies across the state or union territory",
            "dominant_soil": "Varies by district; use a soil test",
            "defaults": {
                "N": 80,
                "P": 45,
                "K": 45,
                "ph": 6.5,
                "temperature": 26.0,
                "humidity": 72.0,
                "rainfall": 140.0,
            },
            "note": (
                "District-level soil and climate vary. Use measured field soil "
                "and local weather values for a specific recommendation."
            ),
        }

INDIAN_REGION_LANGUAGES: dict[str, dict[str, list[str]]] = {
    "Andaman and Nicobar Islands": {
        "official": ["Hindi", "English"],
        "widely_used": ["Bengali", "Tamil", "Telugu", "Malayalam"],
    },
    "Andhra Pradesh": {"official": ["Telugu", "Urdu"], "widely_used": ["English", "Hindi"]},
    "Arunachal Pradesh": {
        "official": ["English"],
        "widely_used": ["Hindi", "Nyishi", "Adi", "Bengali"],
    },
    "Assam": {
        "official": ["Assamese", "Bengali", "Bodo"],
        "widely_used": ["English", "Hindi"],
    },
    "Bihar": {"official": ["Hindi", "Urdu"], "widely_used": ["Bhojpuri", "Maithili", "Magahi"]},
    "Chandigarh": {"official": ["English"], "widely_used": ["Punjabi", "Hindi"]},
    "Chhattisgarh": {"official": ["Hindi"], "widely_used": ["Chhattisgarhi", "Gondi"]},
    "Dadra and Nagar Haveli and Daman and Diu": {
        "official": ["Gujarati", "Hindi"],
        "widely_used": ["Marathi", "Konkani"],
    },
    "Delhi": {
        "official": ["Hindi", "English", "Punjabi", "Urdu"],
        "widely_used": ["Punjabi", "Urdu", "Bengali"],
    },
    "Goa": {"official": ["Konkani"], "widely_used": ["Marathi", "English", "Hindi"]},
    "Gujarat": {"official": ["Gujarati"], "widely_used": ["Hindi", "Sindhi", "English"]},
    "Haryana": {"official": ["Hindi", "Punjabi"], "widely_used": ["Haryanvi", "English"]},
    "Himachal Pradesh": {"official": ["Hindi", "Sanskrit"], "widely_used": ["Pahari", "Punjabi"]},
    "Jammu and Kashmir": {
        "official": ["Kashmiri", "Dogri", "Urdu", "Hindi", "English"],
        "widely_used": ["Pahari", "Gojri", "Punjabi"],
    },
    "Jharkhand": {
        "official": ["Hindi", "Urdu", "Bengali", "Santali"],
        "widely_used": ["Nagpuri", "Khortha", "Ho", "Mundari"],
    },
    "Karnataka": {
        "official": ["Kannada"],
        "widely_used": ["Urdu", "Telugu", "Tamil", "Tulu", "Konkani", "Marathi"],
    },
    "Kerala": {"official": ["Malayalam"], "widely_used": ["Tamil", "Kannada", "English"]},
    "Ladakh": {
        "official": ["English", "Hindi", "Urdu", "Bhoti", "Purgi"],
        "widely_used": ["Ladakhi", "Balti", "Shina"],
    },
    "Lakshadweep": {"official": ["Malayalam"], "widely_used": ["Mahl", "Jeseri", "English"]},
    "Madhya Pradesh": {"official": ["Hindi"], "widely_used": ["Bundeli", "Malvi", "Gondi"]},
    "Maharashtra": {
        "official": ["Marathi"],
        "widely_used": ["Hindi", "Urdu", "Gujarati", "Konkani"],
    },
    "Manipur": {"official": ["Meitei (Manipuri)", "English"], "widely_used": ["Tangkhul", "Thadou"]},
    "Meghalaya": {"official": ["English", "Khasi", "Garo"], "widely_used": ["Pnar", "Hajong"]},
    "Mizoram": {"official": ["Mizo", "English"], "widely_used": ["Lai", "Mara", "Hmar"]},
    "Nagaland": {"official": ["English"], "widely_used": ["Nagamese", "Ao", "Sumi", "Angami"]},
    "Odisha": {"official": ["Odia"], "widely_used": ["Santali", "Kui", "Urdu", "Telugu"]},
    "Puducherry": {
        "official": ["Tamil", "Telugu", "Malayalam", "English"],
        "widely_used": ["French"],
    },
    "Punjab": {"official": ["Punjabi"], "widely_used": ["Hindi", "Urdu", "English"]},
    "Rajasthan": {"official": ["Hindi"], "widely_used": ["Rajasthani", "Marwari", "Urdu"]},
    "Sikkim": {
        "official": ["English", "Nepali", "Sikkimese", "Lepcha"],
        "widely_used": ["Limbu", "Tamang", "Sherpa", "Hindi"],
    },
    "Tamil Nadu": {"official": ["Tamil"], "widely_used": ["Telugu", "Kannada", "Urdu", "Malayalam"]},
    "Telangana": {"official": ["Telugu", "Urdu"], "widely_used": ["Hindi", "Lambadi", "English"]},
    "Tripura": {"official": ["Bengali", "Kokborok", "English"], "widely_used": ["Manipuri", "Chakma"]},
    "Uttar Pradesh": {"official": ["Hindi", "Urdu"], "widely_used": ["Bhojpuri", "Awadhi", "Braj"]},
    "Uttarakhand": {"official": ["Hindi", "Sanskrit"], "widely_used": ["Garhwali", "Kumaoni", "Urdu"]},
    "West Bengal": {
        "official": ["Bengali", "English"],
        "widely_used": ["Nepali", "Hindi", "Urdu", "Santali"],
    },
    "Custom / Manual Input": {"official": [], "widely_used": []},
}


def validate_region_selection(state: str, district: str) -> None:
    """Reject missing or mismatched state/district selections."""
    if not state or state not in INDIAN_REGIONS:
        raise ValueError("Select a valid state or union territory.")
    if not district or not district.strip():
        raise ValueError(f"Select a district in {state}.")
    if district not in INDIAN_REGIONS[state]["districts"]:
        raise ValueError(
            f"{district} is not listed under {state}. "
            f"Choose a district from the {state} list."
        )


# Season compatibility for the 22 dataset crops
CROP_INFO: dict[str, dict[str, Any]] = {
    "rice": {
        "seasons": ["Kharif"],
        "regions": ["West Bengal", "Punjab", "Tamil Nadu", "Andhra Pradesh", "Uttar Pradesh", "Kerala"],
        "water_need_mm": 1200,
        "ideal_soil": "Clayey loam or alluvial soil with good water retention",
        "guidance": "Transplant 21-day seedlings in puddled fields; maintain 2–5 cm standing water during vegetative growth and drain 10 days before harvest.",
    },
    "maize": {
        "seasons": ["Kharif", "Rabi"],
        "regions": ["Karnataka", "Madhya Pradesh", "Punjab", "Uttar Pradesh", "Maharashtra"],
        "water_need_mm": 550,
        "ideal_soil": "Well-drained fertile loamy soil (avoid waterlogging)",
        "guidance": "Sow on ridges at 60×20 cm spacing; apply split Nitrogen at knee-high and tasseling stages.",
    },
    "chickpea": {
        "seasons": ["Rabi"],
        "regions": ["Madhya Pradesh", "Maharashtra", "Uttar Pradesh", "Karnataka"],
        "water_need_mm": 350,
        "ideal_soil": "Well-drained sandy loam to medium black soil",
        "guidance": "Use Rhizobium seed treatment before sowing; avoid excess irrigation which promotes vegetative overgrowth over pods.",
    },
    "kidneybeans": {
        "seasons": ["Kharif", "Rabi"],
        "regions": ["Himachal Pradesh", "Maharashtra", "Karnataka"],
        "water_need_mm": 450,
        "ideal_soil": "Well-drained loamy soil rich in organic matter",
        "guidance": "Ensure frost-free mild temperatures during flowering; provide light irrigation at pod filling.",
    },
    "pigeonpeas": {
        "seasons": ["Kharif"],
        "regions": ["Maharashtra", "Karnataka", "Madhya Pradesh", "Uttar Pradesh"],
        "water_need_mm": 500,
        "ideal_soil": "Deep well-drained black or red loamy soil",
        "guidance": "Deep-rooted drought-tolerant pulse; ideal for intercropping with short-duration millets or pulses.",
    },
    "mothbeans": {
        "seasons": ["Kharif"],
        "regions": ["Madhya Pradesh", "Maharashtra", "Karnataka"],
        "water_need_mm": 300,
        "ideal_soil": "Light sandy to arid loamy soils",
        "guidance": "Highly drought-resilient crop; sow with onset of monsoon and avoid standing water.",
    },
    "mungbean": {
        "seasons": ["Kharif", "Zaid"],
        "regions": ["Madhya Pradesh", "Maharashtra", "Uttar Pradesh", "Andhra Pradesh"],
        "water_need_mm": 350,
        "ideal_soil": "Well-drained loamy to sandy loam soil",
        "guidance": "Short 60–65 day crop ideal for summer/Zaid catch cropping; harvest when 80% of pods turn black/brown.",
    },
    "blackgram": {
        "seasons": ["Kharif", "Zaid"],
        "regions": ["Madhya Pradesh", "Tamil Nadu", "Andhra Pradesh", "Uttar Pradesh"],
        "water_need_mm": 400,
        "ideal_soil": "Fertile black or heavy loamy soil with drainage",
        "guidance": "Inoculate seeds with Rhizobium & PSB; protect against yellow mosaic virus via vector management.",
    },
    "lentil": {
        "seasons": ["Rabi"],
        "regions": ["Uttar Pradesh", "Madhya Pradesh", "West Bengal"],
        "water_need_mm": 320,
        "ideal_soil": "Light loamy to alluvial soils",
        "guidance": "Sow in cool post-monsoon moisture; 1–2 supplemental irrigations at branching and pod formation boost yield.",
    },
    "pomegranate": {
        "seasons": ["Perennial / Year-Round"],
        "regions": ["Maharashtra", "Karnataka", "Andhra Pradesh"],
        "water_need_mm": 650,
        "ideal_soil": "Deep loamy to medium black soil with good drainage",
        "guidance": "Use drip irrigation and bahar regulation; prune regularly and mulch basin to conserve moisture.",
    },
    "banana": {
        "seasons": ["Perennial / Year-Round"],
        "regions": ["Tamil Nadu", "Maharashtra", "Andhra Pradesh", "Kerala", "West Bengal"],
        "water_need_mm": 1100,
        "ideal_soil": "Deep, rich loamy soil with high organic matter",
        "guidance": "Requires high Potassium and steady drip moisture; remove unwanted suckers and prop bunches against wind.",
    },
    "mango": {
        "seasons": ["Perennial / Year-Round"],
        "regions": ["Uttar Pradesh", "Andhra Pradesh", "Karnataka", "Maharashtra", "Tamil Nadu"],
        "water_need_mm": 750,
        "ideal_soil": "Deep alluvial or well-drained lateritic loam",
        "guidance": "Withhold irrigation before flowering to encourage panicle initiation; irrigate during fruit development.",
    },
    "grapes": {
        "seasons": ["Perennial / Year-Round"],
        "regions": ["Maharashtra", "Karnataka", "Tamil Nadu"],
        "water_need_mm": 600,
        "ideal_soil": "Well-drained sandy loam to medium black soil",
        "guidance": "Follow foundation and fruit pruning schedules; maintain canopy airflow to prevent powdery and downy mildew.",
    },
    "watermelon": {
        "seasons": ["Zaid", "Rabi"],
        "regions": ["Uttar Pradesh", "Maharashtra", "Karnataka", "Andhra Pradesh", "Tamil Nadu"],
        "water_need_mm": 450,
        "ideal_soil": "Sandy loam or river-bed alluvial soil",
        "guidance": "Use raised beds with plastic mulch and drip irrigation; reduce watering near fruit ripening for higher sweetness.",
    },
    "muskmelon": {
        "seasons": ["Zaid"],
        "regions": ["Punjab", "Uttar Pradesh", "Maharashtra", "Madhya Pradesh"],
        "water_need_mm": 420,
        "ideal_soil": "Warm, well-drained sandy loam soil",
        "guidance": "Thrives in warm dry summer days; avoid overhead wetting of foliage to prevent fungal leaf spots.",
    },
    "apple": {
        "seasons": ["Perennial / Temperate"],
        "regions": ["Himachal Pradesh"],
        "water_need_mm": 800,
        "ideal_soil": "Deep well-drained mountain loam (pH 5.5–6.5)",
        "guidance": "Requires winter chilling hours; apply dormant pruning, balanced K/P nutrition, and hail-net protection.",
    },
    "orange": {
        "seasons": ["Perennial / Year-Round"],
        "regions": ["Maharashtra", "Madhya Pradesh", "Punjab", "Karnataka"],
        "water_need_mm": 700,
        "ideal_soil": "Well-drained medium loam without hardpan",
        "guidance": "Avoid water stagnation around the trunk collar; supplement micronutrients (Zn, B) via foliar sprays.",
    },
    "papaya": {
        "seasons": ["Perennial / Year-Round"],
        "regions": ["Andhra Pradesh", "Maharashtra", "Karnataka", "Tamil Nadu", "Kerala"],
        "water_need_mm": 800,
        "ideal_soil": "Fertile, strictly well-drained sandy loam",
        "guidance": "Very sensitive to waterlogging; plant on raised mounds and maintain regular balanced fertigation.",
    },
    "coconut": {
        "seasons": ["Perennial / Coastal"],
        "regions": ["Kerala", "Tamil Nadu", "Karnataka", "Andhra Pradesh", "West Bengal"],
        "water_need_mm": 1200,
        "ideal_soil": "Coastal sandy loam, lateritic, or alluvial soil",
        "guidance": "Practice basin mulching with coir pith/green leaves and regular Potassium & Boron nutrition.",
    },
    "cotton": {
        "seasons": ["Kharif"],
        "regions": ["Maharashtra", "Punjab", "Madhya Pradesh", "Karnataka", "Andhra Pradesh"],
        "water_need_mm": 650,
        "ideal_soil": "Deep black cotton (vertisol) or fertile alluvial soil",
        "guidance": "Ensure good drainage at seedling stage; scout weekly for sucking pests and bollworms using pheromone traps.",
    },
    "jute": {
        "seasons": ["Kharif"],
        "regions": ["West Bengal", "Uttar Pradesh"],
        "water_need_mm": 1100,
        "ideal_soil": "New grey alluvial soil in humid floodplains",
        "guidance": "Sow with pre-monsoon showers; harvest at small-pod stage (110–120 days) for finest fibre quality.",
    },
    "coffee": {
        "seasons": ["Perennial / Highland"],
        "regions": ["Karnataka", "Kerala", "Tamil Nadu"],
        "water_need_mm": 1300,
        "ideal_soil": "Slightly acidic forest loam rich in humus (pH 5.5–6.5)",
        "guidance": "Grow under filtered shade trees; timely blossom and backing showers are critical for berry set.",
    },
}

AGRICULTURAL_TIPS: list[str] = [
    "Always collect composite soil samples (15 cm depth from 6–8 spots per field) before finalizing NPK fertilizer doses.",
    "Pair Nitrogen applications with split timing rather than one heavy basal dose to cut leaching loss and improve uptake.",
    "Irrigate early morning or late afternoon to reduce evaporation losses by 20–30% compared to midday watering.",
    "Rotating cereals like rice or maize with legumes such as chickpea, lentil, or mungbean naturally restores soil nitrogen.",
    "Inspect the underside of crop leaves weekly after humid or rainy spells to catch early fungal or bacterial lesions.",
    "Use organic compost or green manuring to buffer extreme soil pH and improve moisture-holding capacity.",
]

# Multilingual dictionary (English and Hindi) for core UI headings and navigation
TRANSLATIONS: dict[str, dict[str, str]] = {
    "English": {
        "brand_sub": "SmartFarm AI Platform",
        "tagline": "From Roots to Revolution – Smart Decisions. Sustainable Farming. Better Future.",
        "hero_title": "Grow Smarter. Farm Better. Live Greener.",
        "hero_sub": "Your intelligent farming companion powered by Artificial Intelligence.",
        "start_farming": "Start Farming",
        "explore_features": "Explore Features",
        "nav_home": "Home",
        "nav_dashboard": "Farmer Dashboard",
        "nav_crop": "AI Crop Recommendation",
        "nav_soil": "Soil Analysis",
        "nav_disease": "Crop Disease Detection",
        "nav_weather": "Weather Intelligence",
        "nav_irrigation": "Smart Irrigation",
        "nav_profit": "Profit & Yield Estimator",
        "nav_xai": "Explainable AI & Models",
    },
    "हिन्दी (Hindi)": {
        "brand_sub": "स्मार्टफार्म एआई प्लेटफॉर्म",
        "tagline": "जड़ों से क्रांति तक – स्मार्ट निर्णय, टिकाऊ खेती, बेहतर भविष्य।",
        "hero_title": "स्मार्ट उगाएं। बेहतर खेती करें। हरित जीवन जिएं।",
        "hero_sub": "कृत्रिम बुद्धिमत्ता (AI) से संचालित आपका बुद्धिमान कृषि साथी।",
        "start_farming": "खेती शुरू करें",
        "explore_features": "सुविधाएं देखें",
        "nav_home": "होम (मुख्य पृष्ठ)",
        "nav_dashboard": "किसान डैशबोर्ड",
        "nav_crop": "AI फसल अनुशंसा",
        "nav_soil": "मृदा विश्लेषण",
        "nav_disease": "फसल रोग पहचान",
        "nav_weather": "मौसम जानकारी",
        "nav_irrigation": "स्मार्ट सिंचाई",
        "nav_profit": "लाभ और उपज अनुमान",
        "nav_xai": "व्याख्यात्मक AI और मॉडल",
    },
}


def tr(lang: str, key: str) -> str:
    """Look up translated UI string with English fallback."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["English"]).get(key, TRANSLATIONS["English"].get(key, key))
