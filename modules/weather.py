"""
ROOTX – SmartFarm AI
Module 4: Weather API Integration & Farming Advisories

Reads OPENWEATHER_API_KEY from environment variables (.env supported).
- Uses OpenWeatherMap API when OPENWEATHER_API_KEY is configured.
- Uses Open-Meteo public live API (no key required) as a real live fallback.
- Fails gracefully with user-friendly messages if offline or location is unknown.
"""

from __future__ import annotations

import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

OWM_CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
OWM_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
OM_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OM_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WMO_CODE_MAP: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


def generate_farming_alerts(
    temperature: float,
    humidity: float,
    rainfall_mm: float,
    wind_kmh: float = 0.0,
) -> tuple[list[dict[str, str]], list[str]]:
    """Generate actionable agricultural weather alerts and cultivation impact notes."""
    alerts: list[dict[str, str]] = []
    impacts: list[str] = []

    if temperature >= 36.0:
        alerts.append(
            {
                "level": "warning",
                "title": "Heat Stress Alert",
                "detail": f"Temperature is {temperature:.1f}°C. Risk of blossom drop and high evapotranspiration.",
            }
        )
        impacts.append("Shift irrigation to early morning/evening and apply straw mulch to cool root zones.")
    elif temperature <= 7.0:
        alerts.append(
            {
                "level": "warning",
                "title": "Cold / Frost Advisory",
                "detail": f"Temperature is {temperature:.1f}°C. Tender vegetables and seedlings may suffer chilling injury.",
            }
        )
        impacts.append("Provide light evening irrigation or low-tunnel cover for sensitive horticulture crops.")
    else:
        impacts.append(f"Ambient temperature ({temperature:.1f}°C) is comfortable for active crop photosynthesis.")

    if humidity >= 82.0:
        alerts.append(
            {
                "level": "warning",
                "title": "High Humidity — Fungal Disease Watch",
                "detail": f"Relative humidity is {humidity:.0f}%. Elevated risk of leaf blight, rust, and mildew.",
            }
        )
        impacts.append("Inspect lower canopies and avoid late-evening overhead watering.")
    elif humidity <= 32.0:
        alerts.append(
            {
                "level": "info",
                "title": "Dry Air Advisory",
                "detail": f"Low humidity ({humidity:.0f}%) accelerates moisture loss from leaves and topsoil.",
            }
        )
        impacts.append("Monitor young transplants closely; consider drip or mist conservation.")

    if rainfall_mm >= 15.0:
        alerts.append(
            {
                "level": "warning",
                "title": "Heavy Rainfall / Waterlogging Alert",
                "detail": f"Expected/recent rain ({rainfall_mm:.1f} mm). Skip irrigation and clear field drainage channels.",
            }
        )
        impacts.append("Postpone fertilizer top-dressing and foliar pesticide spraying to prevent wash-off.")
    elif rainfall_mm > 0.5:
        alerts.append(
            {
                "level": "info",
                "title": "Light Rain Window",
                "detail": f"Light rain ({rainfall_mm:.1f} mm) supports soil moisture recharge.",
            }
        )
        impacts.append("Delay scheduled irrigation and check topsoil moisture after rain stops.")
    else:
        impacts.append("Dry conditions: plan fertilizer/foliar applications when wind speed is calm (< 15 km/h).")

    if wind_kmh >= 25.0:
        alerts.append(
            {
                "level": "warning",
                "title": "High Wind Spraying Caution",
                "detail": f"Wind speed {wind_kmh:.1f} km/h increases spray drift and lodging risk for tall crops.",
            }
        )

    if not alerts:
        alerts.append(
            {
                "level": "success",
                "title": "Favourable Field Operations Window",
                "detail": "Current temperature, humidity, and rain levels show no severe acute weather hazards.",
            }
        )

    return alerts, impacts


def fetch_weather(city: str, timeout: int = 10) -> dict[str, Any]:
    """
    Fetch current weather and short-term forecast for a city/location.
    Uses OpenWeatherMap if OPENWEATHER_API_KEY is set; otherwise uses Open-Meteo live API.
    """
    query = city.strip()
    if not query:
        raise ValueError("Please enter a valid city or district name (e.g., Pune, Ludhiana, Nashik).")

    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    if api_key:
        try:
            return _fetch_openweathermap(query, api_key, timeout=timeout)
        except Exception as owm_err:
            # Fall back to Open-Meteo if OWM fails (e.g. invalid key or rate limit)
            try:
                data = _fetch_open_meteo(query, timeout=timeout)
                data["fallback_note"] = f"OpenWeatherMap failed ({owm_err}); switched to live Open-Meteo API."
                return data
            except Exception:
                raise RuntimeError(f"Weather lookup failed for '{query}': {owm_err}") from owm_err

    return _fetch_open_meteo(query, timeout=timeout)


def _fetch_openweathermap(city: str, api_key: str, timeout: int = 10) -> dict[str, Any]:
    cur_resp = requests.get(
        OWM_CURRENT_URL,
        params={"q": city, "appid": api_key, "units": "metric"},
        timeout=timeout,
    )
    if cur_resp.status_code == 401:
        raise RuntimeError("Invalid OPENWEATHER_API_KEY.")
    if cur_resp.status_code == 404:
        raise ValueError(f"Location '{city}' was not found by OpenWeatherMap.")
    cur_resp.raise_for_status()
    cur = cur_resp.json()

    temp = float(cur["main"]["temp"])
    humidity = float(cur["main"]["humidity"])
    rain_1h = float(cur.get("rain", {}).get("1h", 0.0))
    wind_kmh = float(cur.get("wind", {}).get("speed", 0.0)) * 3.6
    condition = cur["weather"][0]["description"].title() if cur.get("weather") else "Clear"
    loc_label = f"{cur.get('name', city)}, {cur.get('sys', {}).get('country', '')}".strip(", ")

    forecast_days: list[dict[str, Any]] = []
    try:
        fc_resp = requests.get(
            OWM_FORECAST_URL,
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=timeout,
        )
        fc_resp.raise_for_status()
        fc_json = fc_resp.json()
        daily_buckets: dict[str, list[dict[str, Any]]] = {}
        for item in fc_json.get("list", []):
            day_str = item["dt_txt"].split(" ")[0]
            daily_buckets.setdefault(day_str, []).append(item)

        for day_str, entries in list(daily_buckets.items())[:5]:
            temps = [e["main"]["temp"] for e in entries]
            hums = [e["main"]["humidity"] for e in entries]
            rain_sum = sum(float(e.get("rain", {}).get("3h", 0.0)) for e in entries)
            cond = entries[len(entries) // 2]["weather"][0]["description"].title()
            forecast_days.append(
                {
                    "date": day_str,
                    "temp_min": round(min(temps), 1),
                    "temp_max": round(max(temps), 1),
                    "humidity": round(sum(hums) / len(hums), 1),
                    "rainfall_mm": round(rain_sum, 1),
                    "condition": cond,
                }
            )
    except Exception:
        forecast_days = []

    next_24h_rain = forecast_days[0]["rainfall_mm"] if forecast_days else rain_1h
    alerts, impacts = generate_farming_alerts(temp, humidity, max(rain_1h, next_24h_rain), wind_kmh)

    return {
        "location": loc_label,
        "latitude": cur.get("coord", {}).get("lat"),
        "longitude": cur.get("coord", {}).get("lon"),
        "temperature_c": round(temp, 1),
        "humidity_pct": round(humidity, 1),
        "rainfall_mm": round(rain_1h, 1),
        "next_24h_rain_mm": round(next_24h_rain, 1),
        "wind_kmh": round(wind_kmh, 1),
        "condition": condition,
        "forecast": forecast_days,
        "alerts": alerts,
        "cultivation_impacts": impacts,
        "source": "OpenWeatherMap API",
        "fallback_note": None,
    }


def _fetch_open_meteo(city: str, timeout: int = 10) -> dict[str, Any]:
    geo_resp = requests.get(
        OM_GEOCODE_URL,
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=timeout,
    )
    geo_resp.raise_for_status()
    geo_data = geo_resp.json()
    results = geo_data.get("results") or []
    if not results:
        raise ValueError(f"Could not find coordinates for '{city}'. Try a major nearby city or district.")

    place = results[0]
    lat = place["latitude"]
    lon = place["longitude"]
    loc_label = ", ".join(
        part for part in [place.get("name"), place.get("admin1"), place.get("country")] if part
    )

    fc_resp = requests.get(
        OM_FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum",
            "timezone": "auto",
            "forecast_days": 5,
        },
        timeout=timeout,
    )
    fc_resp.raise_for_status()
    wx = fc_resp.json()

    cur = wx.get("current", {})
    temp = float(cur.get("temperature_2m", 25.0))
    humidity = float(cur.get("relative_humidity_2m", 65.0))
    rain_now = float(cur.get("precipitation", 0.0))
    wind_kmh = float(cur.get("wind_speed_10m", 0.0))
    wmo = int(cur.get("weather_code", 0))
    condition = WMO_CODE_MAP.get(wmo, "Partly cloudy")

    daily = wx.get("daily", {})
    dates = daily.get("time", [])
    t_max = daily.get("temperature_2m_max", [])
    t_min = daily.get("temperature_2m_min", [])
    precip_sum = daily.get("precipitation_sum", [])
    codes = daily.get("weather_code", [])

    forecast_days: list[dict[str, Any]] = []
    for idx, d in enumerate(dates):
        forecast_days.append(
            {
                "date": d,
                "temp_min": round(float(t_min[idx]), 1) if idx < len(t_min) else temp,
                "temp_max": round(float(t_max[idx]), 1) if idx < len(t_max) else temp,
                "humidity": round(humidity, 1),
                "rainfall_mm": round(float(precip_sum[idx]), 1) if idx < len(precip_sum) else 0.0,
                "condition": WMO_CODE_MAP.get(int(codes[idx]), "Variable") if idx < len(codes) else condition,
            }
        )

    next_24h_rain = forecast_days[0]["rainfall_mm"] if forecast_days else rain_now
    alerts, impacts = generate_farming_alerts(temp, humidity, max(rain_now, next_24h_rain), wind_kmh)

    return {
        "location": loc_label,
        "latitude": lat,
        "longitude": lon,
        "temperature_c": round(temp, 1),
        "humidity_pct": round(humidity, 1),
        "rainfall_mm": round(rain_now, 1),
        "next_24h_rain_mm": round(next_24h_rain, 1),
        "wind_kmh": round(wind_kmh, 1),
        "condition": condition,
        "forecast": forecast_days,
        "alerts": alerts,
        "cultivation_impacts": impacts,
        "source": "Open-Meteo Live Weather API (OPENWEATHER_API_KEY not set)",
        "fallback_note": None,
    }
