from __future__ import annotations

import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import requests

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv()

from modules.crop_recommendation import build_recommendation_report, recommend_crops
from modules.disease_detection import analyze_leaf_image
from modules.explainable_ai import explain_recommendation
from modules.irrigation import recommend_irrigation
from modules.profit_estimation import estimate_profit, get_crop_baseline
from modules.regional_data import (
    CROP_INFO,
    INDIAN_REGION_LANGUAGES,
    INDIAN_REGIONS,
    validate_region_selection,
)
from modules.soil_analysis import analyze_soil
from modules.weather import fetch_weather

WEB_PAGE = ROOT_DIR / "web" / "index.html"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

app = FastAPI(title="ROOTX SmartFarm AI", version="1.0.0")


def _supabase_config() -> tuple[str, str] | None:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    anon_key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    if not url or not anon_key:
        return None
    return url, anon_key


@app.get("/api/auth/config")
def auth_config() -> dict[str, Any]:
    missing = [
        name
        for name in ("SUPABASE_URL", "SUPABASE_ANON_KEY")
        if not os.getenv(name, "").strip()
    ]
    config = _supabase_config()
    if config is None:
        return {"configured": False, "missing": missing}
    return {"configured": True, "url": config[0], "anon_key": config[1]}


def require_farmer_session(request: Request) -> dict[str, Any]:
    config = _supabase_config()
    if config is None:
        raise HTTPException(
            status_code=503,
            detail="Farmer accounts are not configured on this server.",
        )

    scheme, separator, access_token = request.headers.get("authorization", "").partition(" ")
    if not separator or scheme.lower() != "bearer" or not access_token.strip():
        raise HTTPException(status_code=401, detail="Sign in to access ROOTX.")

    url, anon_key = config
    try:
        response = requests.get(
            f"{url}/auth/v1/user",
            headers={
                "apikey": anon_key,
                "Authorization": f"Bearer {access_token.strip()}",
            },
            timeout=8,
        )
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail="Farmer account verification is temporarily unavailable.",
        ) from exc

    if response.status_code in (401, 403):
        raise HTTPException(status_code=401, detail="Your session is invalid or expired.")
    if response.status_code != 200:
        raise HTTPException(
            status_code=503,
            detail="Farmer account verification is temporarily unavailable.",
        )
    try:
        user = response.json()
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="The account provider returned an invalid response.",
        ) from exc

    if not isinstance(user, dict) or not user.get("id"):
        raise HTTPException(status_code=401, detail="Your session is invalid or expired.")
    if not user.get("email_confirmed_at"):
        raise HTTPException(status_code=403, detail="Confirm your email before continuing.")
    if not user.get("phone_confirmed_at"):
        raise HTTPException(status_code=403, detail="Verify your mobile number before continuing.")
    return user


class CropRequest(BaseModel):
    n: float
    p: float
    k: float
    ph: float
    temperature: float
    humidity: float
    rainfall: float
    state: str = "Custom / Manual Input"
    district: str = "Manual Entry"
    season: str = "All Seasons"


class SoilRequest(BaseModel):
    n: float = Field(ge=0, le=300)
    p: float = Field(ge=0, le=300)
    k: float = Field(ge=0, le=350)
    ph: float = Field(ge=0, le=14)


class IrrigationRequest(BaseModel):
    crop: str
    soil_moisture_pct: float | None = Field(default=None, ge=0, le=100)
    temperature_c: float
    humidity_pct: float = Field(ge=0, le=100)
    expected_rain_mm: float = Field(ge=0)
    growth_stage: str = "Vegetative / Active Growth"


class ProfitRequest(BaseModel):
    crop: str
    area_acres: float = Field(gt=0)
    seed_cost: float = Field(ge=0)
    fertilizer_cost: float = Field(ge=0)
    labour_cost: float = Field(ge=0)
    irrigation_cost: float = Field(ge=0)
    other_expenses: float = Field(ge=0)
    expected_yield_total: float = Field(ge=0)
    selling_price_per_unit: float = Field(ge=0)


@app.get("/", response_class=FileResponse)
def home() -> FileResponse:
    if not WEB_PAGE.is_file():
        raise HTTPException(status_code=503, detail="ROOTX web interface is unavailable.")
    return FileResponse(WEB_PAGE, media_type="text/html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "ROOTX SmartFarm AI"}


@app.get("/api/meta", dependencies=[Depends(require_farmer_session)])
def metadata() -> dict[str, Any]:
    return {
        "crops": sorted(CROP_INFO),
        "regions": INDIAN_REGIONS,
        "region_languages": INDIAN_REGION_LANGUAGES,
        "seasons": ["All Seasons", "Kharif", "Rabi", "Zaid"],
        "growth_stages": [
            "Germination / Seedling",
            "Vegetative / Active Growth",
            "Flowering / Grain Filling (Critical)",
            "Maturity / Pre-Harvest",
        ],
    }


@app.post("/api/crop", dependencies=[Depends(require_farmer_session)])
def crop_recommendation(request: CropRequest) -> dict[str, Any]:
    try:
        validate_region_selection(request.state, request.district)
        result = recommend_crops(
            n=request.n,
            p=request.p,
            k=request.k,
            ph=request.ph,
            temperature=request.temperature,
            humidity=request.humidity,
            rainfall=request.rainfall,
            state=request.state,
            district=request.district,
            season=request.season,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    explanation = explain_recommendation(result)
    return {
        "recommendation": result,
        "explanation": explanation,
        "report": build_recommendation_report(result, explanation),
    }


@app.post("/api/soil", dependencies=[Depends(require_farmer_session)])
def soil_analysis(request: SoilRequest) -> dict[str, Any]:
    try:
        return analyze_soil(request.n, request.p, request.k, request.ph)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/weather", dependencies=[Depends(require_farmer_session)])
def weather(city: str = Query(min_length=2, max_length=100)) -> dict[str, Any]:
    try:
        return fetch_weather(city)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (requests.RequestException, RuntimeError) as exc:
        raise HTTPException(status_code=502, detail=f"Weather lookup failed: {exc}") from exc


@app.post("/api/irrigation", dependencies=[Depends(require_farmer_session)])
def irrigation_advice(request: IrrigationRequest) -> dict[str, Any]:
    try:
        return recommend_irrigation(
            crop=request.crop,
            soil_moisture_pct=request.soil_moisture_pct,
            temperature_c=request.temperature_c,
            humidity_pct=request.humidity_pct,
            expected_rain_mm=request.expected_rain_mm,
            growth_stage=request.growth_stage,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/profit/baseline/{crop}", dependencies=[Depends(require_farmer_session)])
def profit_baseline(crop: str) -> dict[str, Any]:
    return get_crop_baseline(crop)


@app.post("/api/profit", dependencies=[Depends(require_farmer_session)])
def profit_estimate(request: ProfitRequest) -> dict[str, Any]:
    try:
        return estimate_profit(
            crop=request.crop,
            area_acres=request.area_acres,
            seed_cost=request.seed_cost,
            fertilizer_cost=request.fertilizer_cost,
            labour_cost=request.labour_cost,
            irrigation_cost=request.irrigation_cost,
            other_expenses=request.other_expenses,
            expected_yield_total=request.expected_yield_total,
            selling_price_per_unit=request.selling_price_per_unit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/disease", dependencies=[Depends(require_farmer_session)])
async def disease_scan(image: UploadFile = File(...)) -> dict[str, Any]:
    if image.content_type is None or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a supported image file.")
    contents = await image.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 5 MB or smaller.")
    try:
        with Image.open(BytesIO(contents)) as uploaded:
            if uploaded.width * uploaded.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions must be 25 megapixels or smaller.",
                )
            uploaded.verify()
        with Image.open(BytesIO(contents)) as uploaded:
            rgb_image = uploaded.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from exc
    return analyze_leaf_image(rgb_image)
