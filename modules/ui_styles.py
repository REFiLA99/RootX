"""
ROOTX – SmartFarm AI
Custom CSS & HTML UI Components for Streamlit

Nature-inspired emerald-green, crisp white, and warm earthy typography and cards.
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st


def image_to_base64(path: Path) -> str | None:
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def inject_custom_css() -> None:
    """Inject modern responsive agricultural startup styling into Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

        :root {
            --rx-forest: #14532d;
            --rx-emerald: #16a34a;
            --rx-mint: #dcfce7;
            --rx-sage: #f0fdf4;
            --rx-earth: #78350f;
            --rx-sand: #fefce8;
            --rx-ink: #0f172a;
            --rx-muted: #475569;
            --rx-border: #d1fae5;
        }

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--rx-ink);
        }

        .stApp {
            background: linear-gradient(180deg, #f6fbf7 0%, #ffffff 42%, #f8faf8 100%);
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f3d22 0%, #14532d 55%, #166534 100%);
            color: #f0fdf4;
            border-right: 1px solid rgba(255,255,255,0.08);
        }
        section[data-testid="stSidebar"] * {
            color: #ecfdf5 !important;
        }
        section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
            background-color: rgba(255, 255, 255, 0.12) !important;
            border-color: rgba(255, 255, 255, 0.25) !important;
        }

        /* Hero card */
        .rx-hero {
            background: linear-gradient(135deg, #0f3d22 0%, #14532d 50%, #15803d 100%);
            border-radius: 22px;
            padding: 2.6rem 2.4rem;
            color: #ffffff;
            box-shadow: 0 20px 45px -15px rgba(20, 83, 45, 0.35);
            position: relative;
            overflow: hidden;
            margin-bottom: 1.5rem;
            animation: rxFadeUp 0.55s ease-out;
        }
        .rx-hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(187, 247, 208, 0.35);
            color: #bbf7d0;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.9rem;
        }
        .rx-hero h1 {
            font-family: 'Fraunces', Georgia, serif;
            font-size: clamp(2.0rem, 3.6vw, 3.05rem);
            line-height: 1.12;
            margin: 0 0 0.75rem 0;
            color: #ffffff;
            font-weight: 700;
        }
        .rx-hero p {
            font-size: 1.08rem;
            line-height: 1.55;
            color: #dcfce7;
            max-width: 640px;
            margin: 0;
        }

        /* Dashboard & Feature Cards */
        .rx-card {
            background: #ffffff;
            border: 1px solid #d1fae5;
            border-radius: 16px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 6px 20px -8px rgba(15, 23, 42, 0.08);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            height: 100%;
            margin-bottom: 0.9rem;
        }
        .rx-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 26px -10px rgba(20, 83, 45, 0.18);
        }
        .rx-card-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #14532d;
            margin-bottom: 0.35rem;
        }
        .rx-card-body {
            font-size: 0.92rem;
            color: #475569;
            line-height: 1.5;
        }

        /* Top crop rank cards */
        .rx-rank-card {
            background: linear-gradient(180deg, #ffffff 0%, #f0fdf4 100%);
            border: 1.5px solid #86efac;
            border-radius: 18px;
            padding: 1.25rem;
            box-shadow: 0 10px 24px -12px rgba(22, 163, 74, 0.25);
            margin-bottom: 1rem;
        }
        .rx-rank-pill {
            display: inline-block;
            background: #14532d;
            color: #ffffff;
            font-size: 0.75rem;
            font-weight: 700;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .rx-crop-name {
            font-family: 'Fraunces', Georgia, serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f3d22;
            margin: 0.15rem 0;
        }

        /* Section headers */
        .rx-section-header {
            background: linear-gradient(90deg, #ecfdf5 0%, #ffffff 100%);
            border-left: 5px solid #16a34a;
            padding: 0.85rem 1.15rem;
            border-radius: 0 12px 12px 0;
            margin-bottom: 1.1rem;
        }
        .rx-section-header h2 {
            margin: 0;
            font-size: 1.45rem;
            color: #14532d;
            font-weight: 800;
        }
        .rx-section-header p {
            margin: 0.2rem 0 0 0;
            font-size: 0.92rem;
            color: #475569;
        }

        /* Primary buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #15803d 0%, #16a34a 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            padding: 0.55rem 1.2rem !important;
            transition: all 0.2s ease !important;
        }
        .stButton > button[kind="primary"]:hover {
            box-shadow: 0 8px 20px -6px rgba(22, 163, 74, 0.55) !important;
            transform: translateY(-1px);
        }

        /* Step flow cards */
        .rx-step-num {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: #16a34a;
            color: #ffffff;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            margin-bottom: 0.5rem;
        }

        /* Footer */
        .rx-footer {
            margin-top: 2.5rem;
            padding: 1.35rem 1.5rem;
            border-top: 1px solid #d1fae5;
            background: #f8faf8;
            border-radius: 14px;
            color: #475569;
            font-size: 0.86rem;
            text-align: center;
        }

        @keyframes rxFadeUp {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="rx-section-header">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
