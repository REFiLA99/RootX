"""
ROOTX – SmartFarm AI (Streamlit interface)
Tagline: "From Roots to Revolution – Smart Decisions. Sustainable Farming. Better Future."

Main Streamlit web application integrating:
- Premium Startup Homepage
- Personalized Farmer Dashboard (SQLite-backed)
- Module 1: AI Crop Recommendation (Top 3 + Regional/Seasonal + Report Download)
- Module 2: Soil Nutrient & pH Analysis
- Module 3: AI Crop Disease Detection (Keras CNN or clearly labelled Demo Mode)
- Module 4: Live Weather API Integration & Farming Alerts
- Module 5: Smart Irrigation Advisor
- Module 6: Profit & Yield Estimator
- Module 7: Explainable AI (XAI) & Real ML Model Evaluation Dashboard
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from database.db import (
    fetch_recent_records,
    get_dashboard_summary,
    init_db,
    save_crop_recommendation,
    save_disease_detection,
    save_irrigation_log,
    save_profit_estimation,
    save_soil_analysis,
    save_weather_log,
)
from modules.charts import (
    chart_model_comparison,
    chart_profit_breakdown,
    chart_rf_feature_importance,
    chart_soil_nutrients,
    chart_top_probabilities,
    chart_weather_forecast,
)
from modules.crop_recommendation import (
    build_recommendation_report,
    load_crop_artifacts,
    recommend_crops,
)
from modules.disease_detection import analyze_leaf_image, check_disease_model_status
from modules.explainable_ai import explain_recommendation
from modules.irrigation import recommend_irrigation
from modules.profit_estimation import estimate_profit, get_crop_baseline
from modules.regional_data import (
    AGRICULTURAL_TIPS,
    CROP_INFO,
    INDIAN_REGIONS,
    TRANSLATIONS,
    tr,
)
from modules.soil_analysis import analyze_soil
from modules.ui_styles import image_to_base64, inject_custom_css, render_section_header
from modules.weather import fetch_weather

ASSETS_DIR = BASE_DIR / "assets"
LOGO_PATH = ASSETS_DIR / "logo.png"
HERO_IMG_PATH = ASSETS_DIR / "images" / "hero_farm.png"
SAMPLE_HEALTHY_PATH = ASSETS_DIR / "images" / "sample_healthy_leaf.png"
SAMPLE_BLIGHT_PATH = ASSETS_DIR / "images" / "sample_blight_leaf.png"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
CM_PNG_PATH = BASE_DIR / "models" / "best_model_confusion_matrix.png"

NAV_KEYS = [
    "nav_home",
    "nav_dashboard",
    "nav_crop",
    "nav_soil",
    "nav_disease",
    "nav_weather",
    "nav_irrigation",
    "nav_profit",
    "nav_xai",
]


def _init_session_state() -> None:
    init_db()
    defaults = {
        "page_key": "nav_home",
        "language": "English",
        "farmer_name": "Kisan Partner",
        "crop_inputs": {
            "N": 90.0,
            "P": 42.0,
            "K": 43.0,
            "ph": 6.5,
            "temperature": 23.0,
            "humidity": 82.0,
            "rainfall": 202.0,
        },
        "last_crop_result": None,
        "last_xai_result": None,
        "last_weather": None,
        "show_features_overview": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _navigate_to(page_key: str) -> None:
    st.session_state["page_key"] = page_key
    st.rerun()


@st.cache_data(show_spinner=False)
def _load_metrics_cached() -> dict:
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def render_sidebar() -> str:
    lang = st.session_state["language"]
    with st.sidebar:
        logo_b64 = image_to_base64(LOGO_PATH)
        if logo_b64:
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:0.6rem;">
                    <img src="data:image/png;base64,{logo_b64}" width="48" style="border-radius:12px;box-shadow:0 4px 12px rgba(0,0,0,0.25);"/>
                    <div>
                        <div style="font-size:1.35rem;font-weight:800;letter-spacing:0.03em;line-height:1.1;">ROOTX</div>
                        <div style="font-size:0.78rem;opacity:0.85;">{tr(lang, "brand_sub")}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("## 🌱 ROOTX")

        st.caption(tr(lang, "tagline"))
        st.divider()

        st.session_state["language"] = st.selectbox(
            "Language / भाषा",
            options=list(TRANSLATIONS.keys()),
            index=list(TRANSLATIONS.keys()).index(st.session_state["language"]),
        )
        lang = st.session_state["language"]

        st.session_state["farmer_name"] = st.text_input(
            "Farmer / Profile Name",
            value=st.session_state["farmer_name"],
            max_chars=40,
        )

        nav_labels = {k: tr(lang, k) for k in NAV_KEYS}
        current_idx = NAV_KEYS.index(st.session_state["page_key"])
        selected_key = st.radio(
            "Navigation",
            options=NAV_KEYS,
            index=current_idx,
            format_func=lambda k: nav_labels[k],
            label_visibility="collapsed",
        )
        if selected_key != st.session_state["page_key"]:
            st.session_state["page_key"] = selected_key
            st.rerun()

        st.divider()
        metrics = _load_metrics_cached()
        best_name = metrics.get("best_model_name", "Random Forest")
        best_acc = metrics.get("models", {}).get(best_name, {}).get("test_accuracy")
        acc_text = f"{best_acc * 100:.2f}%" if isinstance(best_acc, (int, float)) else "Trained"
        st.markdown(
            f"""
            <div style="background:rgba(255,255,255,0.1);padding:0.75rem;border-radius:12px;font-size:0.8rem;">
                <div><strong>Production ML:</strong> {best_name}</div>
                <div><strong>Held-out Accuracy:</strong> {acc_text}</div>
                <div><strong>Crops Supported:</strong> 22 Indian &amp; global crops</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return st.session_state["page_key"]


def render_footer() -> None:
    st.markdown(
        """
        <div class="rx-footer">
            <strong>ROOTX – SmartFarm AI</strong> &nbsp;|&nbsp;
            <em>“From Roots to Revolution – Smart Decisions. Sustainable Farming. Better Future.”</em><br/>
            Built with Streamlit, Scikit-learn, Pandas, Plotly, SQLite, TensorFlow training &amp; ONNX Runtime inference.
            Recommendations support agronomic decision-making alongside local Soil Health Card &amp; KVK guidance.
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_home() -> None:
    lang = st.session_state["language"]
    metrics = _load_metrics_cached()
    best_name = metrics.get("best_model_name", "Random Forest")
    best_acc = metrics.get("models", {}).get(best_name, {}).get("test_accuracy")
    acc_display = f"{best_acc * 100:.2f}%" if isinstance(best_acc, (int, float)) else "Verified"

    col_hero, col_img = st.columns([1.35, 1.0], gap="large")
    with col_hero:
        st.markdown(
            f"""
            <div class="rx-hero">
                <div class="rx-hero-badge">ROOTX • SMARTFARM AI PLATFORM</div>
                <h1>{tr(lang, "hero_title")}</h1>
                <p>{tr(lang, "hero_sub")}</p>
                <p style="margin-top:0.8rem;font-size:0.92rem;color:#bbf7d0;">
                    <em>“{tr(lang, "tagline")}”</em>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        btn_c1, btn_c2, _ = st.columns([1, 1, 0.4])
        with btn_c1:
            if st.button(f"🌾 {tr(lang, 'start_farming')}", type="primary", width="stretch"):
                _navigate_to("nav_crop")
        with btn_c2:
            if st.button(f"✨ {tr(lang, 'explore_features')}", width="stretch"):
                st.session_state["show_features_overview"] = True

    with col_img:
        if HERO_IMG_PATH.exists():
            st.image(str(HERO_IMG_PATH), width="stretch", caption="ROOTX Precision Agriculture Intelligence")
        k1, k2, k3 = st.columns(3)
        k1.metric("Trained Crops", "22")
        k2.metric("Best Model Acc", acc_display)
        k3.metric("AI Modules", "7 Active")

    st.markdown("### Key Intelligence Modules")
    if st.session_state.get("show_features_overview"):
        st.success("All 7 ROOTX modules below are live and interactive—click any module button to launch it.")

    features = [
        ("🌾 AI Crop Recommendation", "Top-3 crop predictions with real model probabilities, regional Indian presets, and downloadable reports.", "nav_crop"),
        ("🧪 Soil Analysis", "Evaluate N, P, K and pH levels, Soil Health Index, and targeted nutrient remediation guidance.", "nav_soil"),
        ("🍃 Crop Disease Detection", "Upload leaf images for PlantVillage MobileNetV2 analysis when trained model weights are installed.", "nav_disease"),
        ("🌦️ Weather Intelligence", "Live city/district weather, 5-day forecast charts, and cultivation-focused weather alerts.", "nav_weather"),
        ("💧 Smart Irrigation", "Crop-specific moisture thresholds combined with weather forecasts and water-saving schedules.", "nav_irrigation"),
        ("💰 Profit & Yield Estimator", "Calculate cultivation cost breakdown, revenue, net profit/loss, margin, and break-even price.", "nav_profit"),
        ("🧠 Explainable AI (XAI)", "Understand why #1, #2, and #3 crops were selected using Random Forest feature importances.", "nav_xai"),
        ("📊 Farmer Dashboard", "Unified SQLite-backed farm summary tracking recommendations, scans, weather, and finances.", "nav_dashboard"),
    ]

    for row_start in range(0, len(features), 4):
        cols = st.columns(4)
        for col, (title, desc, target_key) in zip(cols, features[row_start : row_start + 4]):
            with col:
                st.markdown(
                    f"""
                    <div class="rx-card">
                        <div class="rx-card-title">{title}</div>
                        <div class="rx-card-body">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Open Module", key=f"home_open_{target_key}", width="stretch"):
                    _navigate_to(target_key)

    st.markdown("### How RootX Works")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("1", "Capture Soil & Region", "Select your Indian state, district, season, and enter N, P, K, pH & local weather."),
        ("2", "Run Multi-Model AI", "Our best-performing classifier scores all 22 crops and ranks the Top 3 probabilities."),
        ("3", "Inspect Explainable AI", "See exactly which soil and climate factors drove the recommendation in plain English."),
        ("4", "Plan Water, Health & Profit", "Check leaf health, irrigation timing, and expected profit before sowing."),
    ]
    for col, (num, stitle, sdesc) in zip((s1, s2, s3, s4), steps):
        with col:
            st.markdown(
                f"""
                <div class="rx-card">
                    <div class="rx-step-num">{num}</div>
                    <div class="rx-card-title">{stitle}</div>
                    <div class="rx-card-body">{sdesc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    v_col, m_col = st.columns(2)
    with v_col:
        st.markdown(
            """
            <div class="rx-card" style="background:linear-gradient(135deg,#f0fdf4,#ffffff);">
                <div class="rx-card-title">🌍 Our Vision</div>
                <div class="rx-card-body">
                    Empower every farmer—from smallholder plots to regional cooperatives—with transparent,
                    explainable, and accessible AI tools that protect soil longevity and rural livelihoods.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m_col:
        st.markdown(
            """
            <div class="rx-card" style="background:linear-gradient(135deg,#fefce8,#ffffff);">
                <div class="rx-card-title">🚀 Our Mission</div>
                <div class="rx-card-body">
                    Bridge soil science, live weather intelligence, plant pathology, and farm economics in one
                    honest, practical platform—turning raw field numbers into sustainable seasonal decisions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("💡 Daily Agricultural Tips & Best Practices", expanded=False):
        for tip in AGRICULTURAL_TIPS:
            st.markdown(f"- {tip}")


def page_dashboard() -> None:
    render_section_header(
        "Personalized Farmer Dashboard",
        f"Welcome, {st.session_state['farmer_name']} — unified overview stored locally in SQLite.",
    )
    summary = get_dashboard_summary()
    counts = summary["counts"]
    latest = summary["latest"]

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Crop Predictions", counts["crop_recommendations"])
    m2.metric("Soil Analyses", counts["soil_analyses"])
    m3.metric("Leaf Scans", counts["disease_detections"])
    m4.metric("Weather Checks", counts["weather_logs"])
    m5.metric("Irrigation Advice", counts["irrigation_logs"])
    m6.metric("Profit Plans", counts["profit_estimations"])

    c1, c2, c3 = st.columns(3)
    with c1:
        cr = latest["crop_recommendations"]
        st.markdown("#### 🌾 Latest Crop Recommendation")
        if cr:
            st.success(f"**{cr['top_crop'].title()}** ({cr['top_probability']:.1f}% score)")
            st.caption(f"{cr['district']}, {cr['state']} • {cr['season']} • {cr['created_at']}")
        else:
            st.info("No crop prediction saved yet.")
            if st.button("Run Crop Recommendation", key="dash_crop_btn"):
                _navigate_to("nav_crop")

    with c2:
        sa = latest["soil_analyses"]
        st.markdown("#### 🧪 Latest Soil Analysis")
        if sa:
            st.success(f"Health Index: **{sa['soil_health_index']:.0f}/100** ({sa['ph_status']})")
            st.caption(f"N:{sa['n']} P:{sa['p']} K:{sa['k']} pH:{sa['ph']} • {sa['created_at']}")
        else:
            st.info("No soil analysis saved yet.")
            if st.button("Analyze Soil", key="dash_soil_btn"):
                _navigate_to("nav_soil")

    with c3:
        dd = latest["disease_detections"]
        st.markdown("#### 🍃 Latest Leaf Scan")
        if dd:
            st.info(
                f"Nearest PlantVillage class (not a diagnosis): **{dd['predicted_condition']}**"
            )
            st.caption(
                f"Uncalibrated model score: {dd['confidence']:.1f}% • "
                f"{dd['analysis_mode']} • {dd['created_at']}"
            )
        else:
            st.info("No leaf scan saved yet.")
            if st.button("Scan Crop Leaf", key="dash_dis_btn"):
                _navigate_to("nav_disease")

    c4, c5, c6 = st.columns(3)
    with c4:
        wx = latest["weather_logs"]
        st.markdown("#### 🌦️ Latest Weather")
        if wx:
            st.info(f"**{wx['location']}**: {wx['temperature']}°C, {wx['humidity']}% RH")
            st.caption(f"{wx['condition']} • {wx['created_at']}")
        else:
            st.info("No weather lookup yet.")
            if st.button("Check Weather", key="dash_wx_btn"):
                _navigate_to("nav_weather")

    with c5:
        ir = latest["irrigation_logs"]
        st.markdown("#### 💧 Latest Irrigation")
        if ir:
            st.info(f"**{ir['crop'].title()}**: {ir['recommendation']}")
            st.caption(f"Water suggested: {ir['water_needed_mm']} mm • {ir['created_at']}")
        else:
            st.info("No irrigation check yet.")
            if st.button("Check Irrigation", key="dash_ir_btn"):
                _navigate_to("nav_irrigation")

    with c6:
        pe = latest["profit_estimations"]
        st.markdown("#### 💰 Latest Profit Plan")
        if pe:
            st.success(f"**{pe['crop'].title()}** ({pe['area_acres']} ac): Est. ₹{pe['estimated_profit']:,.0f}")
            st.caption(f"Margin: {pe['profit_margin_pct']:.1f}% (Estimate) • {pe['created_at']}")
        else:
            st.info("No profit estimate yet.")
            if st.button("Estimate Profit", key="dash_prof_btn"):
                _navigate_to("nav_profit")

    st.divider()
    tab_act, tab_crops, tab_profits = st.tabs(
        ["Recent Farming Activities", "Crop Prediction History", "Profit History"]
    )
    with tab_act:
        acts = summary["activities"]
        if acts:
            st.dataframe(pd.DataFrame(acts), width="stretch", hide_index=True)
        else:
            st.info("Your SQLite activity feed will populate automatically as you use ROOTX modules.")

    with tab_crops:
        rows = fetch_recent_records("crop_recommendations", limit=15)
        if rows:
            df_c = pd.DataFrame(rows)[
                ["created_at", "state", "district", "season", "n", "p", "k", "ph", "rainfall", "top_crop", "top_probability"]
            ]
            st.dataframe(df_c, width="stretch", hide_index=True)
        else:
            st.info("No crop recommendations recorded yet.")

    with tab_profits:
        prows = fetch_recent_records("profit_estimations", limit=15)
        if prows:
            df_p = pd.DataFrame(prows)[
                ["created_at", "crop", "area_acres", "total_expenses", "expected_revenue", "estimated_profit", "profit_margin_pct"]
            ]
            st.dataframe(df_p, width="stretch", hide_index=True)
        else:
            st.info("No profit estimations recorded yet.")


def page_crop_recommendation() -> None:
    render_section_header(
        "AI Crop Recommendation Engine",
        "Enter soil nutrients and climate conditions to get Top-3 ML-ranked crop recommendations.",
    )

    try:
        _, preproc, _ = load_crop_artifacts()
        bounds = preproc["feature_bounds"]
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    with st.expander("📍 Regional Indian Context & Presets", expanded=True):
        rcol1, rcol2, rcol3, rcol4 = st.columns([1.2, 1.1, 1.0, 1.1])
        with rcol1:
            state = st.selectbox("Indian State / Region", options=list(INDIAN_REGIONS.keys()))
        with rcol2:
            districts = INDIAN_REGIONS[state]["districts"]
            district = st.selectbox("District", options=districts)
        with rcol3:
            season = st.selectbox("Target Season", options=["All Seasons", "Kharif", "Rabi", "Zaid", "Perennial"])
        with rcol4:
            st.write("")
            if st.button("Load Regional Defaults", width="stretch"):
                st.session_state["crop_inputs"] = dict(INDIAN_REGIONS[state]["defaults"])
                st.success(f"Loaded typical defaults for {state}.")

        reg_meta = INDIAN_REGIONS[state]
        st.caption(
            f"**Climate Zone:** {reg_meta['climate_zone']} | **Typical Soil:** {reg_meta['dominant_soil']} — {reg_meta['note']}"
        )

    if st.session_state.get("last_weather"):
        wx = st.session_state["last_weather"]
        if st.button(f"🌦️ Sync Current Weather from {wx['location']} ({wx['temperature_c']}°C, {wx['humidity_pct']}% RH)"):
            st.session_state["crop_inputs"]["temperature"] = float(wx["temperature_c"])
            st.session_state["crop_inputs"]["humidity"] = float(wx["humidity_pct"])
            st.success("Synced temperature and humidity from Weather module.")

    inp = st.session_state["crop_inputs"]
    with st.form("crop_recommendation_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            n_val = st.number_input("Nitrogen (N, kg/ha equivalent)", min_value=float(bounds["N"][0]), max_value=float(bounds["N"][1]), value=float(inp["N"]), step=1.0)
            temp_val = st.number_input("Temperature (°C)", min_value=float(bounds["temperature"][0]), max_value=float(bounds["temperature"][1]), value=float(inp["temperature"]), step=0.5)
        with c2:
            p_val = st.number_input("Phosphorus (P, kg/ha equivalent)", min_value=float(bounds["P"][0]), max_value=float(bounds["P"][1]), value=float(inp["P"]), step=1.0)
            hum_val = st.number_input("Humidity (%)", min_value=float(bounds["humidity"][0]), max_value=float(bounds["humidity"][1]), value=float(inp["humidity"]), step=1.0)
        with c3:
            k_val = st.number_input("Potassium (K, kg/ha equivalent)", min_value=float(bounds["K"][0]), max_value=float(bounds["K"][1]), value=float(inp["K"]), step=1.0)
            rain_val = st.number_input("Rainfall (mm)", min_value=float(bounds["rainfall"][0]), max_value=float(bounds["rainfall"][1]), value=float(inp["rainfall"]), step=5.0)
        with c4:
            ph_val = st.number_input("Soil pH (unitless)", min_value=float(bounds["ph"][0]), max_value=float(bounds["ph"][1]), value=float(inp["ph"]), step=0.1)
            st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
            submitted = st.form_submit_button("🌱 Predict Best Crops", type="primary", width="stretch")

    if submitted:
        st.session_state["crop_inputs"] = {
            "N": n_val,
            "P": p_val,
            "K": k_val,
            "ph": ph_val,
            "temperature": temp_val,
            "humidity": hum_val,
            "rainfall": rain_val,
        }
        try:
            result = recommend_crops(
                n=n_val,
                p=p_val,
                k=k_val,
                ph=ph_val,
                temperature=temp_val,
                humidity=hum_val,
                rainfall=rain_val,
                state=state,
                district=district,
                season=season,
            )
            xai = explain_recommendation(result)
            st.session_state["last_crop_result"] = result
            st.session_state["last_xai_result"] = xai

            top1 = result["top_three"][0]
            save_crop_recommendation(
                farmer_name=st.session_state["farmer_name"],
                state=state,
                district=district,
                season=season,
                n=n_val,
                p=p_val,
                k=k_val,
                ph=ph_val,
                temperature=temp_val,
                humidity=hum_val,
                rainfall=rain_val,
                top_crop=top1["crop"],
                top_probability=top1["probability_pct"],
                top_three=[{"crop": c["crop"], "score": c["probability_pct"]} for c in result["top_three"]],
                model_name=result["model_name"],
            )
        except Exception as exc:
            st.error(f"Could not generate crop recommendation: {exc}")
            return

    result = st.session_state.get("last_crop_result")
    xai = st.session_state.get("last_xai_result")
    if not result:
        st.info("Adjust the soil & weather parameters above and click **Predict Best Crops** to see Top-3 AI recommendations.")
        return

    st.success(
        f"Prediction completed using **{result['model_name']}** "
        f"(Actual held-out test accuracy: **{result['model_test_accuracy']*100:.2f}%**). Saved to farmer history."
    )

    st.markdown("### Top 3 Recommended Crops")
    rcols = st.columns(3)
    for col, item in zip(rcols, result["top_three"]):
        with col:
            season_badge = "✅ Season Fit" if item["season_match"] else "⚠️ Check Season"
            region_badge = "✅ Common in Region" if item["region_match"] else "ℹ️ Verify Local Variety"
            st.markdown(
                f"""
                <div class="rx-rank-card">
                    <span class="rx-rank-pill">RANK #{item['rank']} • {item['probability_pct']:.1f}% SCORE</span>
                    <div class="rx-crop-name">{item['crop'].title()}</div>
                    <div style="font-size:0.84rem;color:#15803d;font-weight:600;margin-bottom:0.45rem;">
                        {season_badge} &nbsp;•&nbsp; {region_badge}
                    </div>
                    <div style="font-size:0.88rem;color:#334155;line-height:1.45;">
                        {item['why_recommended']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(100, max(1, int(round(item["probability_pct"])))))
            with st.expander(f"Soil, Climate & Cultivation Guide — {item['crop'].title()}"):
                st.write(f"**Seasons:** {', '.join(item['seasons'])}")
                st.write(f"**Ideal Soil:** {item['ideal_soil']}")
                st.write(f"**Guidance:** {item['guidance']}")
                if item["profile"]:
                    prof_rows = [
                        {
                            "Parameter": k,
                            "Your Input": result["inputs"][k],
                            "Dataset Core (25–75%)": f"{v['q25']:.1f} – {v['q75']:.1f}",
                            "Full Range": f"{v['min']:.1f} – {v['max']:.1f}",
                        }
                        for k, v in item["profile"].items()
                    ]
                    st.dataframe(pd.DataFrame(prof_rows), width="stretch", hide_index=True)

    c_chart, c_xai = st.columns([1.1, 1.0])
    with c_chart:
        st.plotly_chart(chart_top_probabilities(result["all_probabilities"], top_n=8), width="stretch")
    with c_xai:
        if xai:
            st.markdown("#### 🧠 Quick Explainable AI Summary")
            st.markdown(xai["top_1_narrative"])
            st.markdown("**Why #2 & #3 are strong alternatives:**")
            st.markdown(xai["alternatives_narrative"])
            st.caption(xai["causation_disclaimer"])
            if st.button("Open Full Explainable AI & Model Analytics"):
                _navigate_to("nav_xai")

    report_md = build_recommendation_report(result, xai, farmer_name=st.session_state["farmer_name"])
    st.download_button(
        "⬇️ Download Crop Recommendation Report (.md)",
        data=report_md,
        file_name=f"ROOTX_Crop_Report_{result['top_three'][0]['crop']}.md",
        mime="text/markdown",
    )
    st.warning(
        "Regional Note: One agricultural dataset does not perform identically across every micro-agroclimatic zone in India. "
        f"({result['state']}: {result['region_note']})"
    )


def page_soil_analysis() -> None:
    render_section_header(
        "Soil Nutrient & pH Analysis",
        "Diagnose N, P, K balance, soil acidity/alkalinity, and get actionable soil improvement advice.",
    )
    inp = st.session_state["crop_inputs"]
    with st.form("soil_analysis_form"):
        c1, c2, c3, c4 = st.columns(4)
        n_val = c1.number_input("Nitrogen (N, kg/ha equivalent)", min_value=0.0, max_value=300.0, value=float(inp["N"]), step=1.0)
        p_val = c2.number_input("Phosphorus (P, kg/ha equivalent)", min_value=0.0, max_value=300.0, value=float(inp["P"]), step=1.0)
        k_val = c3.number_input("Potassium (K, kg/ha equivalent)", min_value=0.0, max_value=350.0, value=float(inp["K"]), step=1.0)
        ph_val = c4.number_input("Soil pH (unitless)", min_value=0.0, max_value=14.0, value=float(inp["ph"]), step=0.1)
        run_soil = st.form_submit_button("🧪 Analyze Soil Profile", type="primary")

    if run_soil:
        try:
            analysis = analyze_soil(n_val, p_val, k_val, ph_val)
            st.session_state["last_soil_analysis"] = analysis
            save_soil_analysis(
                farmer_name=st.session_state["farmer_name"],
                n=n_val,
                p=p_val,
                k=k_val,
                ph=ph_val,
                soil_health_index=analysis["soil_health_index"],
                ph_status=analysis["ph_analysis"]["status"],
                summary=analysis["summary"],
            )
        except ValueError as exc:
            st.error(str(exc))
            return

    analysis = st.session_state.get("last_soil_analysis") or analyze_soil(
        float(inp["N"]), float(inp["P"]), float(inp["K"]), float(inp["ph"])
    )

    k1, k2, k3 = st.columns(3)
    k1.metric("Soil Health Index (Est.)", f"{analysis['soil_health_index']:.1f} / 100")
    k2.metric("Soil pH Condition", analysis["ph_analysis"]["status"], f"pH {analysis['inputs']['ph']:.1f}")
    k3.metric(
        "Deficient / Excessive",
        f"{len(analysis['deficient_nutrients'])} Low / {len(analysis['excessive_nutrients'])} High",
    )

    st.info(analysis["lab_disclaimer"])

    ch_col, det_col = st.columns([1.15, 1.0])
    with ch_col:
        st.plotly_chart(chart_soil_nutrients(analysis["nutrients"]), width="stretch")
    with det_col:
        st.markdown("#### Nutrient Status & Remediation")
        for nut in analysis["nutrients"]:
            st.markdown(f"**{nut['name']} — {nut['value']:.1f} kg/ha equivalent** (`{nut['status']}`, Optimal: {nut['ideal_low']:.0f}–{nut['ideal_high']:.0f} kg/ha equivalent)")
            st.write(nut["advice"])
        ph_inf = analysis["ph_analysis"]
        st.markdown(f"**Soil pH ({analysis['inputs']['ph']:.1f}, unitless) — {ph_inf['status']}**")
        st.write(f"{ph_inf['impact']} **Suggestion:** {ph_inf['suggestion']}")


def page_disease_detection() -> None:
    render_section_header(
        "AI Crop Disease Detection",
        "Upload a leaf photo for a PlantVillage class comparison. This model does not identify plant species or cover every plant disease or pest.",
    )
    status = check_disease_model_status()
    if status["ready_for_inference"]:
        st.success(f"PlantVillage ONNX model active (ONNX Runtime v{status['runtime_version']}).")
        st.warning(
            "The model always chooses among its trained PlantVillage classes. If the "
            "uploaded plant is outside those classes, the match may be unrelated, even "
            "with a high score. Treat results as references, not diagnoses."
        )
    else:
        st.warning(
            "**Classifier unavailable:** No prediction or score will be shown until trained PlantVillage "
            "ONNX weights and a working ONNX Runtime are available. Uploads can still be previewed."
        )

    col_up, col_demo = st.columns([1.3, 1.0])
    with col_up:
        uploaded = st.file_uploader("Upload Crop Leaf Image (JPG / PNG)", type=["jpg", "jpeg", "png"])
    with col_demo:
        st.markdown("**Quick Hackathon Test Samples:**")
        s_col1, s_col2 = st.columns(2)
        if s_col1.button("🌿 Sample Healthy Leaf", width="stretch"):
            st.session_state["sample_leaf_choice"] = str(SAMPLE_HEALTHY_PATH)
        if s_col2.button("🍂 Sample Blight Leaf", width="stretch"):
            st.session_state["sample_leaf_choice"] = str(SAMPLE_BLIGHT_PATH)

    selected_image: Image.Image | None = None
    image_label = ""
    if uploaded is not None:
        selected_image = Image.open(uploaded)
        image_label = uploaded.name
    elif st.session_state.get("sample_leaf_choice"):
        p = Path(st.session_state["sample_leaf_choice"])
        if p.exists():
            selected_image = Image.open(p)
            image_label = p.name

    if selected_image is not None:
        img_col, res_col = st.columns([0.9, 1.3], gap="large")
        with img_col:
            st.image(selected_image, caption=f"Analyzed Image: {image_label}", width="stretch")

        with res_col:
            if not status["ready_for_inference"]:
                appearance = analyze_leaf_image(selected_image)
                st.info(appearance["notice"])
                st.markdown(f"**Image appearance (color-only):** {appearance['appearance_description']}")
            else:
                res = analyze_leaf_image(selected_image)
                if st.session_state.get("last_saved_leaf") != f"{image_label}:{res['predicted_condition']}":
                    save_disease_detection(
                        image_name=image_label,
                        predicted_condition=res["predicted_condition"],
                        confidence=res["confidence_pct"],
                        analysis_mode=res["analysis_mode"],
                        guidance="; ".join(
                            res["guidance"]["precautions"] + res["guidance"]["next_steps"]
                        ),
                    )
                    st.session_state["last_saved_leaf"] = f"{image_label}:{res['predicted_condition']}"

                if res["predicted_disease"] is None:
                    st.markdown(
                        f"### Model result: Healthy class — {res['predicted_plant_group']}"
                    )
                else:
                    st.markdown(f"### Predicted disease: `{res['predicted_disease']}`")
                    st.caption(f"Plant group in this model class: {res['predicted_plant_group']}")
                m1, m2 = st.columns(2)
                m1.metric("Model match score", f"{res['confidence_pct']:.1f}%")
                m2.metric("Analysis engine", "MobileNetV2 · ONNX Runtime")
                st.warning(res["scope_notice"])
                st.caption(res["notice"])

                g = res["guidance"]
                st.markdown(f"**Typical symptoms for this class:** {g['symptoms']}")
                st.markdown("**Precautions if this class is confirmed:**")
                for item in g["precautions"]:
                    st.markdown(f"- {item}")
                st.markdown("**Suggested next checks:**")
                for item in g["next_steps"]:
                    st.markdown(f"- {item}")
    else:
        st.info("Upload a leaf photo or click one of the Quick Test Sample buttons to run analysis.")


def page_weather() -> None:
    render_section_header(
        "Weather API Intelligence & Farming Alerts",
        "Search live weather by city or Indian district, view 5-day forecasts, and get cultivation alerts.",
    )
    q_col, btn_col = st.columns([2.2, 1.0])
    with q_col:
        city = st.text_input("City / District Name", value="Pune", placeholder="e.g., Ludhiana, Pune, Nashik, Coimbatore")
    with btn_col:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        fetch_btn = st.button("🌦️ Fetch Live Weather", type="primary", width="stretch")

    quick_cities = ["Pune", "Ludhiana", "Indore", "Coimbatore", "Bardhaman"]
    qcols = st.columns(len(quick_cities))
    for qc, cname in zip(qcols, quick_cities):
        if qc.button(cname, width="stretch"):
            city = cname
            fetch_btn = True

    if fetch_btn or st.session_state.get("last_weather") is None:
        try:
            wx = fetch_weather(city)
            st.session_state["last_weather"] = wx
            save_weather_log(
                location=wx["location"],
                temperature=wx["temperature_c"],
                humidity=wx["humidity_pct"],
                rainfall=wx["next_24h_rain_mm"],
                condition=wx["condition"],
                source=wx["source"],
            )
        except Exception as exc:
            st.error(f"Weather API error: {exc}")
            return

    wx = st.session_state.get("last_weather")
    if not wx:
        return

    st.caption(f"**Location:** {wx['location']} &nbsp;|&nbsp; **Source:** {wx['source']}")
    if wx.get("fallback_note"):
        st.info(wx["fallback_note"])

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Temperature", f"{wx['temperature_c']} °C")
    m2.metric("Humidity", f"{wx['humidity_pct']} %")
    m3.metric("Current Rain", f"{wx['rainfall_mm']} mm")
    m4.metric("24h Rain Forecast", f"{wx['next_24h_rain_mm']} mm")
    m5.metric("Wind Speed", f"{wx['wind_kmh']} km/h")

    a_col, f_col = st.columns([1.0, 1.3])
    with a_col:
        st.markdown("#### 🚨 Farming Weather Alerts")
        for alert in wx["alerts"]:
            if alert["level"] == "warning":
                st.warning(f"**{alert['title']}:** {alert['detail']}")
            elif alert["level"] == "success":
                st.success(f"**{alert['title']}:** {alert['detail']}")
            else:
                st.info(f"**{alert['title']}:** {alert['detail']}")

        st.markdown("#### 🌱 Cultivation Impact")
        for imp in wx["cultivation_impacts"]:
            st.markdown(f"- {imp}")

    with f_col:
        if wx["forecast"]:
            st.plotly_chart(chart_weather_forecast(wx["forecast"]), width="stretch")
            st.dataframe(pd.DataFrame(wx["forecast"]), width="stretch", hide_index=True)


def page_irrigation() -> None:
    render_section_header(
        "Smart Irrigation Advisor",
        "Combine crop water needs, optional soil moisture input, and weather forecasts to schedule watering.",
    )
    wx = st.session_state.get("last_weather")
    default_temp = float(wx["temperature_c"]) if wx else float(st.session_state["crop_inputs"]["temperature"])
    default_hum = float(wx["humidity_pct"]) if wx else float(st.session_state["crop_inputs"]["humidity"])
    default_rain = float(wx["next_24h_rain_mm"]) if wx else 4.0

    crop_list = sorted(CROP_INFO.keys())
    default_crop = (
        st.session_state["last_crop_result"]["top_three"][0]["crop"]
        if st.session_state.get("last_crop_result")
        else "rice"
    )
    default_idx = crop_list.index(default_crop) if default_crop in crop_list else 0

    with st.form("irrigation_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            crop = st.selectbox("Selected Crop", options=crop_list, index=default_idx, format_func=str.title)
            growth_stage = st.selectbox(
                "Crop Growth Stage",
                options=[
                    "Germination / Seedling",
                    "Vegetative / Active Growth",
                    "Flowering / Grain Filling (Critical)",
                    "Maturity / Pre-Harvest",
                ],
                index=1,
            )
        with c2:
            has_moisture = st.checkbox("I have a soil moisture reading (manual / field meter)", value=True)
            soil_moisture = st.slider("Soil Moisture (%)", 5, 95, 42, disabled=not has_moisture)
            expected_rain = st.number_input("Expected 24h Rainfall (mm)", min_value=0.0, max_value=500.0, value=default_rain, step=1.0)
        with c3:
            temp = st.number_input("Ambient Temperature (°C)", min_value=-5.0, max_value=55.0, value=default_temp, step=0.5)
            hum = st.number_input("Relative Humidity (%)", min_value=5.0, max_value=100.0, value=default_hum, step=1.0)
            submit_irr = st.form_submit_button("💧 Compute Irrigation Plan", type="primary", width="stretch")

    if submit_irr:
        advice = recommend_irrigation(
            crop=crop,
            soil_moisture_pct=float(soil_moisture) if has_moisture else None,
            temperature_c=temp,
            humidity_pct=hum,
            expected_rain_mm=expected_rain,
            growth_stage=growth_stage,
        )
        st.session_state["last_irrigation"] = advice
        save_irrigation_log(
            crop=crop,
            soil_moisture=float(soil_moisture) if has_moisture else None,
            temperature=temp,
            humidity=hum,
            expected_rain=expected_rain,
            recommendation=advice["decision"],
            water_needed_mm=advice["water_needed_mm"],
        )

    advice = st.session_state.get("last_irrigation")
    if advice:
        st.info(advice["hardware_disclaimer"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Recommendation", advice["decision"])
        k2.metric("Suggested Water Depth", f"{advice['water_needed_mm']:.1f} mm")
        k3.metric("Target Soil Moisture", advice["target_moisture_range"])
        k4.metric("Crop Water Demand Tier", advice["demand_tier"])

        st.markdown(f"**Moisture Assessment:** {advice['moisture_note']}")
        st.success(f"**Watering Suggestion:** {advice['watering_suggestion']}")
        st.markdown("**Water-Saving Recommendations:**")
        for tip in advice["water_saving_tips"]:
            st.markdown(f"- {tip}")


def page_profit_estimation() -> None:
    render_section_header(
        "Profit & Yield Estimation Calculator",
        "Estimate cultivation costs, expected revenue, profit margin, and break-even price (planning estimate).",
    )
    crop_list = sorted(CROP_INFO.keys())
    default_crop = (
        st.session_state["last_crop_result"]["top_three"][0]["crop"]
        if st.session_state.get("last_crop_result")
        else "maize"
    )
    default_idx = crop_list.index(default_crop) if default_crop in crop_list else 0

    sel_col, area_col, load_col = st.columns([1.2, 1.0, 1.0])
    with sel_col:
        crop = st.selectbox("Select Crop", options=crop_list, index=default_idx, format_func=str.title)
    with area_col:
        area = st.number_input("Cultivated Land Area (Acres)", min_value=0.1, max_value=1000.0, value=2.0, step=0.5)
    with load_col:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        if st.button("Load Editable Baseline Estimates", width="stretch"):
            base = get_crop_baseline(crop)
            st.session_state["profit_defaults"] = {
                "seed": base["seed"] * area,
                "fertilizer": base["fertilizer"] * area,
                "labour": base["labour"] * area,
                "irrigation": base["irrigation"] * area,
                "other": base["other"] * area,
                "yield_total": base["yield_qtl_acre"] * area,
                "price": base["price_qtl"],
            }

    if "profit_defaults" not in st.session_state:
        base = get_crop_baseline(crop)
        st.session_state["profit_defaults"] = {
            "seed": base["seed"] * area,
            "fertilizer": base["fertilizer"] * area,
            "labour": base["labour"] * area,
            "irrigation": base["irrigation"] * area,
            "other": base["other"] * area,
            "yield_total": base["yield_qtl_acre"] * area,
            "price": base["price_qtl"],
        }

    pdef = st.session_state["profit_defaults"]
    with st.form("profit_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            seed_c = st.number_input("Seed Cost (₹)", min_value=0.0, value=float(pdef["seed"]), step=500.0)
            fert_c = st.number_input("Fertilizer Cost (₹)", min_value=0.0, value=float(pdef["fertilizer"]), step=500.0)
            lab_c = st.number_input("Labour Cost (₹)", min_value=0.0, value=float(pdef["labour"]), step=500.0)
        with c2:
            irr_c = st.number_input("Irrigation Cost (₹)", min_value=0.0, value=float(pdef["irrigation"]), step=500.0)
            oth_c = st.number_input("Other Expenses (₹)", min_value=0.0, value=float(pdef["other"]), step=500.0)
        with c3:
            exp_yield = st.number_input("Expected Total Yield (Quintals)", min_value=0.0, value=float(pdef["yield_total"]), step=1.0)
            sell_price = st.number_input("Expected Selling Price (₹ / Quintal)", min_value=0.0, value=float(pdef["price"]), step=100.0)
            calc_btn = st.form_submit_button("💰 Calculate Profit Estimate", type="primary", width="stretch")

    if calc_btn:
        try:
            est = estimate_profit(
                crop=crop,
                area_acres=area,
                seed_cost=seed_c,
                fertilizer_cost=fert_c,
                labour_cost=lab_c,
                irrigation_cost=irr_c,
                other_expenses=oth_c,
                expected_yield_total=exp_yield,
                selling_price_per_unit=sell_price,
            )
            st.session_state["last_profit_est"] = est
            save_profit_estimation(
                crop=crop,
                area_acres=area,
                total_expenses=est["total_expenses"],
                expected_revenue=est["expected_revenue"],
                estimated_profit=est["estimated_profit"],
                profit_margin_pct=est["profit_margin_pct"],
            )
        except ValueError as exc:
            st.error(str(exc))
            return

    est = st.session_state.get("last_profit_est")
    if est:
        st.warning(est["disclaimer"])
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Expenses (Est.)", f"₹{est['total_expenses']:,.0f}")
        k2.metric("Expected Revenue (Est.)", f"₹{est['expected_revenue']:,.0f}")
        k3.metric(
            "Estimated Net Profit" if est["is_profitable"] else "Estimated Net Loss",
            f"₹{est['estimated_profit']:,.0f}",
            f"{est['profit_margin_pct']:.1f}% margin",
        )
        k4.metric("Estimated ROI", f"{est['roi_pct']:.1f}%")
        k5.metric(
            "Break-Even Price",
            f"₹{est['break_even_price']:,.0f}/qtl" if est["break_even_price"] is not None else "N/A",
        )

        pie_fig, bar_fig = chart_profit_breakdown(
            est["expense_breakdown"],
            est["total_expenses"],
            est["expected_revenue"],
            est["estimated_profit"],
        )
        g1, g2 = st.columns(2)
        g1.plotly_chart(pie_fig, width="stretch")
        g2.plotly_chart(bar_fig, width="stretch")


def page_explainable_ai() -> None:
    render_section_header(
        "Explainable AI (XAI) & Model Evaluation",
        "Transparent explanations of every crop prediction alongside verified ML benchmark metrics.",
    )
    result = st.session_state.get("last_crop_result")
    xai = st.session_state.get("last_xai_result")

    if not result or not xai:
        st.info("No live prediction in session yet — running Explainable AI on default field sample values so you can inspect right away.")
        inp = st.session_state["crop_inputs"]
        result = recommend_crops(
            n=inp["N"],
            p=inp["P"],
            k=inp["K"],
            ph=inp["ph"],
            temperature=inp["temperature"],
            humidity=inp["humidity"],
            rainfall=inp["rainfall"],
        )
        xai = explain_recommendation(result)

    st.markdown(f"### Why **{xai['primary_crop'].title()}** Was Selected")
    st.success(xai["top_1_narrative"])
    st.markdown("### Why #2 and #3 Options Are Also Suitable")
    st.markdown(xai["alternatives_narrative"])
    st.warning(xai["causation_disclaimer"])

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        st.markdown("#### Factor-by-Factor Alignment Table")
        df_fac = pd.DataFrame(xai["factor_breakdown"])[
            ["feature", "farmer_value", "ideal_core_range", "rf_importance_pct", "alignment_status", "alignment_score"]
        ]
        df_fac.columns = ["Factor", "Your Value", "Crop Core Range (Q25–Q75)", "RF Importance (%)", "Status", "Match (/100)"]
        st.dataframe(df_fac, width="stretch", hide_index=True)
    with c_right:
        st.plotly_chart(chart_rf_feature_importance(result["rf_feature_importances"]), width="stretch")

    st.divider()
    st.markdown("### Scikit-Learn Model Comparison & Evaluation Report (Measured Metrics)")
    metrics = _load_metrics_cached()
    if metrics:
        clean = metrics["cleaning_summary"]
        st.caption(
            f"Dataset: `{metrics['dataset_path']}` ({clean['final_rows']} clean rows, {clean['num_crops']} crops) • "
            f"{metrics['split_strategy']} • {metrics['cv_strategy']}"
        )
        rows = []
        for mname, m in metrics["models"].items():
            rows.append(
                {
                    "Model": f"{mname} ★" if mname == metrics["best_model_name"] else mname,
                    "Test Accuracy": f"{m['test_accuracy'] * 100:.2f}%",
                    "Macro Precision": f"{m['test_precision_macro'] * 100:.2f}%",
                    "Macro Recall": f"{m['test_recall_macro'] * 100:.2f}%",
                    "Macro F1": f"{m['test_f1_macro'] * 100:.2f}%",
                    "5-Fold CV Accuracy": f"{m['cv_accuracy_mean'] * 100:.2f}% ± {m['cv_accuracy_std'] * 100:.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.plotly_chart(chart_model_comparison(metrics["models"]), width="stretch")

        if CM_PNG_PATH.exists():
            with st.expander("View Best Model Confusion Matrix & EDA Correlation"):
                st.image(str(CM_PNG_PATH), width="stretch")
    else:
        st.warning("Model evaluation metrics JSON not found. Run `python training/train_crop_model.py`.")


def main() -> None:
    st.set_page_config(
        page_title="ROOTX – SmartFarm AI",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    _init_session_state()

    current_page = render_sidebar()
    page_dispatch = {
        "nav_home": page_home,
        "nav_dashboard": page_dashboard,
        "nav_crop": page_crop_recommendation,
        "nav_soil": page_soil_analysis,
        "nav_disease": page_disease_detection,
        "nav_weather": page_weather,
        "nav_irrigation": page_irrigation,
        "nav_profit": page_profit_estimation,
        "nav_xai": page_explainable_ai,
    }
    page_dispatch.get(current_page, page_home)()
    render_footer()


if __name__ == "__main__":
    main()
