"""
ROOTX – SmartFarm AI
SQLite Database Layer

Stores farmer activity history across Crop Recommendations, Soil Analyses,
Disease Detection scans, Weather lookups, Irrigation advice, and Profit Estimations.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent / "rootx_smartfarm.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row_factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create all ROOTX SQLite tables if they do not exist."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS crop_recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                farmer_name TEXT DEFAULT 'Farmer',
                state TEXT,
                district TEXT,
                season TEXT,
                n REAL NOT NULL,
                p REAL NOT NULL,
                k REAL NOT NULL,
                ph REAL NOT NULL,
                temperature REAL NOT NULL,
                humidity REAL NOT NULL,
                rainfall REAL NOT NULL,
                top_crop TEXT NOT NULL,
                top_probability REAL NOT NULL,
                top_three_json TEXT NOT NULL,
                model_name TEXT NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS soil_analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                farmer_name TEXT DEFAULT 'Farmer',
                n REAL NOT NULL,
                p REAL NOT NULL,
                k REAL NOT NULL,
                ph REAL NOT NULL,
                soil_health_index REAL NOT NULL,
                ph_status TEXT NOT NULL,
                summary TEXT NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS disease_detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                image_name TEXT NOT NULL,
                predicted_condition TEXT NOT NULL,
                confidence REAL NOT NULL,
                analysis_mode TEXT NOT NULL,
                guidance TEXT NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS weather_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                location TEXT NOT NULL,
                temperature REAL,
                humidity REAL,
                rainfall REAL,
                condition TEXT,
                source TEXT NOT NULL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS irrigation_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                crop TEXT NOT NULL,
                soil_moisture REAL,
                temperature REAL,
                humidity REAL,
                expected_rain REAL,
                recommendation TEXT NOT NULL,
                water_needed_mm REAL
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS profit_estimations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                crop TEXT NOT NULL,
                area_acres REAL NOT NULL,
                total_expenses REAL NOT NULL,
                expected_revenue REAL NOT NULL,
                estimated_profit REAL NOT NULL,
                profit_margin_pct REAL NOT NULL,
                currency TEXT DEFAULT 'INR'
            )
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                module TEXT NOT NULL,
                summary TEXT NOT NULL
            )
            """
        )

        conn.commit()


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_activity(module: str, summary: str, db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO activity_log (created_at, module, summary) VALUES (?, ?, ?)",
            (_now_iso(), module, summary),
        )
        conn.commit()


def save_crop_recommendation(
    *,
    farmer_name: str,
    state: str,
    district: str,
    season: str,
    n: float,
    p: float,
    k: float,
    ph: float,
    temperature: float,
    humidity: float,
    rainfall: float,
    top_crop: str,
    top_probability: float,
    top_three: list[dict[str, Any]],
    model_name: str,
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO crop_recommendations (
                created_at, farmer_name, state, district, season,
                n, p, k, ph, temperature, humidity, rainfall,
                top_crop, top_probability, top_three_json, model_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                farmer_name or "Farmer",
                state,
                district,
                season,
                n,
                p,
                k,
                ph,
                temperature,
                humidity,
                rainfall,
                top_crop,
                top_probability,
                json.dumps(top_three),
                model_name,
            ),
        )
        conn.execute(
            "INSERT INTO activity_log (created_at, module, summary) VALUES (?, ?, ?)",
            (
                now,
                "Crop Recommendation",
                f"Recommended {top_crop.title()} ({top_probability:.1f}% score) for {district or state or 'Custom Location'}",
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_soil_analysis(
    *,
    farmer_name: str,
    n: float,
    p: float,
    k: float,
    ph: float,
    soil_health_index: float,
    ph_status: str,
    summary: str,
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO soil_analyses (
                created_at, farmer_name, n, p, k, ph, soil_health_index, ph_status, summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (now, farmer_name or "Farmer", n, p, k, ph, soil_health_index, ph_status, summary),
        )
        conn.execute(
            "INSERT INTO activity_log (created_at, module, summary) VALUES (?, ?, ?)",
            (now, "Soil Analysis", f"Soil index {soil_health_index:.0f}/100 ({ph_status})"),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_disease_detection(
    *,
    image_name: str,
    predicted_condition: str,
    confidence: float,
    analysis_mode: str,
    guidance: str,
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO disease_detections (
                created_at, image_name, predicted_condition, confidence, analysis_mode, guidance
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, image_name, predicted_condition, confidence, analysis_mode, guidance),
        )
        conn.execute(
            "INSERT INTO activity_log (created_at, module, summary) VALUES (?, ?, ?)",
            (
                now,
                "Disease Detection",
                f"Scanned '{image_name}': {predicted_condition} ({confidence:.1f}%, {analysis_mode})",
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_weather_log(
    *,
    location: str,
    temperature: float | None,
    humidity: float | None,
    rainfall: float | None,
    condition: str,
    source: str,
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO weather_logs (
                created_at, location, temperature, humidity, rainfall, condition, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (now, location, temperature, humidity, rainfall, condition, source),
        )
        conn.execute(
            "INSERT INTO activity_log (created_at, module, summary) VALUES (?, ?, ?)",
            (now, "Weather", f"Checked {location}: {temperature}°C, {condition} ({source})"),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_irrigation_log(
    *,
    crop: str,
    soil_moisture: float | None,
    temperature: float | None,
    humidity: float | None,
    expected_rain: float | None,
    recommendation: str,
    water_needed_mm: float | None,
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO irrigation_logs (
                created_at, crop, soil_moisture, temperature, humidity, expected_rain, recommendation, water_needed_mm
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (now, crop, soil_moisture, temperature, humidity, expected_rain, recommendation, water_needed_mm),
        )
        conn.execute(
            "INSERT INTO activity_log (created_at, module, summary) VALUES (?, ?, ?)",
            (now, "Smart Irrigation", f"{crop.title()}: {recommendation}"),
        )
        conn.commit()
        return int(cur.lastrowid)


def save_profit_estimation(
    *,
    crop: str,
    area_acres: float,
    total_expenses: float,
    expected_revenue: float,
    estimated_profit: float,
    profit_margin_pct: float,
    currency: str = "INR",
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    now = _now_iso()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO profit_estimations (
                created_at, crop, area_acres, total_expenses, expected_revenue,
                estimated_profit, profit_margin_pct, currency
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                crop,
                area_acres,
                total_expenses,
                expected_revenue,
                estimated_profit,
                profit_margin_pct,
                currency,
            ),
        )
        conn.execute(
            "INSERT INTO activity_log (created_at, module, summary) VALUES (?, ?, ?)",
            (
                now,
                "Profit Estimation",
                f"{crop.title()} ({area_acres} ac): Est. profit {currency} {estimated_profit:,.0f} ({profit_margin_pct:.1f}%)",
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def fetch_recent_records(table_name: str, limit: int = 10, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Safely fetch recent rows from an allowed table."""
    allowed_tables = {
        "crop_recommendations",
        "soil_analyses",
        "disease_detections",
        "weather_logs",
        "irrigation_logs",
        "profit_estimations",
        "activity_log",
    }
    if table_name not in allowed_tables:
        raise ValueError(f"Invalid table requested: {table_name}")

    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM {table_name} ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_dashboard_summary(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return latest records and table counts for the personalized Farmer Dashboard."""
    init_db(db_path)
    tables = [
        "crop_recommendations",
        "soil_analyses",
        "disease_detections",
        "weather_logs",
        "irrigation_logs",
        "profit_estimations",
    ]
    counts: dict[str, int] = {}
    latest: dict[str, dict[str, Any] | None] = {}
    with get_connection(db_path) as conn:
        for table in tables:
            count_row = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
            counts[table] = int(count_row["c"]) if count_row else 0
            last_row = conn.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT 1").fetchone()
            latest[table] = dict(last_row) if last_row else None

        activities = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM activity_log ORDER BY id DESC LIMIT 12"
            ).fetchall()
        ]
    return {"counts": counts, "latest": latest, "activities": activities}
