"""
ROOTX – SmartFarm AI
Reusable Plotly Visualizations
"""

from __future__ import annotations

from typing import Any

import plotly.express as px
import plotly.graph_objects as go


def chart_top_probabilities(all_probs: list[dict[str, Any]], top_n: int = 8) -> go.Figure:
    """Horizontal bar chart of top predicted crop probabilities."""
    subset = all_probs[:top_n][::-1]
    crops = [item["crop"].title() for item in subset]
    scores = [round(item["probability"] * 100.0, 2) for item in subset]
    colors = ["#16a34a" if i == len(subset) - 1 else "#86efac" for i in range(len(subset))]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=crops,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f}%" for s in scores],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Top {top_n} Crop Suitability Scores (Model Probabilities)",
        xaxis_title="Suitability Probability (%)",
        yaxis_title="",
        xaxis_range=[0, max(105, max(scores) + 12) if scores else 100],
        height=340,
        margin=dict(l=20, r=30, t=45, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_rf_feature_importance(rf_importances: dict[str, float]) -> go.Figure:
    """Horizontal bar chart of global Random Forest feature importances."""
    items = sorted(rf_importances.items(), key=lambda x: x[1])
    labels = [k for k, _ in items]
    vals = [round(v * 100.0, 2) for _, v in items]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color="#15803d",
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Random Forest Global Feature Importance (%)",
        xaxis_title="Relative Importance (%)",
        yaxis_title="",
        xaxis_range=[0, max(vals) + 8 if vals else 30],
        height=320,
        margin=dict(l=20, r=30, t=45, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_soil_nutrients(nutrients: list[dict[str, Any]]) -> go.Figure:
    """Grouped bar chart comparing farmer N/P/K levels against optimal bounds."""
    names = [n["name"] for n in nutrients]
    vals = [n["value"] for n in nutrients]
    lows = [n["ideal_low"] for n in nutrients]
    highs = [n["ideal_high"] for n in nutrients]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Your Soil Value", x=names, y=vals, marker_color="#16a34a", text=vals, textposition="outside")
    )
    fig.add_trace(
        go.Bar(name="Optimal Min", x=names, y=lows, marker_color="#bbf7d0")
    )
    fig.add_trace(
        go.Bar(name="Optimal Max", x=names, y=highs, marker_color="#14532d")
    )
    fig.update_layout(
        barmode="group",
        title="Soil Macronutrients vs Reference Optimal Band",
        yaxis_title="Level (kg/ha equivalent)",
        height=360,
        margin=dict(l=20, r=20, t=45, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_weather_forecast(forecast: list[dict[str, Any]]) -> go.Figure:
    """Dual-axis forecast chart for temperature range and rainfall."""
    dates = [f["date"] for f in forecast]
    t_max = [f["temp_max"] for f in forecast]
    t_min = [f["temp_min"] for f in forecast]
    rain = [f["rainfall_mm"] for f in forecast]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=dates, y=t_max, name="Max Temp (°C)", mode="lines+markers", line=dict(color="#dc2626", width=2.5))
    )
    fig.add_trace(
        go.Scatter(x=dates, y=t_min, name="Min Temp (°C)", mode="lines+markers", line=dict(color="#16a34a", width=2.5))
    )
    fig.add_trace(
        go.Bar(x=dates, y=rain, name="Rainfall (mm)", yaxis="y2", marker_color="rgba(59, 130, 246, 0.45)")
    )
    fig.update_layout(
        title="5-Day Temperature & Rainfall Forecast",
        yaxis=dict(title="Temperature (°C)"),
        yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right", rangemode="tozero"),
        height=350,
        margin=dict(l=20, r=30, t=45, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_profit_breakdown(breakdown: dict[str, float], total_expenses: float, expected_revenue: float, est_profit: float) -> tuple[go.Figure, go.Figure]:
    """Return (expense donut chart, revenue vs expense vs profit bar chart)."""
    pie_fig = px.pie(
        names=list(breakdown.keys()),
        values=list(breakdown.values()),
        hole=0.45,
        title="Cultivation Cost Breakdown",
        color_discrete_sequence=["#14532d", "#15803d", "#22c55e", "#86efac", "#ca8a04"],
    )
    pie_fig.update_layout(height=340, margin=dict(l=15, r=15, t=45, b=20))

    bar_colors = ["#b45309", "#15803d", "#16a34a" if est_profit >= 0 else "#dc2626"]
    bar_fig = go.Figure(
        go.Bar(
            x=["Total Expenses", "Expected Revenue", "Estimated Profit / Loss"],
            y=[total_expenses, expected_revenue, est_profit],
            marker_color=bar_colors,
            text=[f"₹{v:,.0f}" for v in (total_expenses, expected_revenue, est_profit)],
            textposition="outside",
        )
    )
    bar_fig.update_layout(
        title="Financial Summary (INR)",
        yaxis_title="Amount (₹)",
        height=340,
        margin=dict(l=20, r=20, t=45, b=30),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return pie_fig, bar_fig


def chart_model_comparison(models_dict: dict[str, dict[str, Any]]) -> go.Figure:
    """Grouped bar chart comparing all four ML classifiers on real held-out metrics."""
    names = list(models_dict.keys())
    acc = [round(models_dict[n]["test_accuracy"] * 100, 2) for n in names]
    f1 = [round(models_dict[n]["test_f1_macro"] * 100, 2) for n in names]
    cv_acc = [round(models_dict[n]["cv_accuracy_mean"] * 100, 2) for n in names]

    fig = go.Figure(
        data=[
            go.Bar(name="Test Accuracy (%)", x=names, y=acc, marker_color="#14532d"),
            go.Bar(name="Test Macro F1 (%)", x=names, y=f1, marker_color="#16a34a"),
            go.Bar(name="5-Fold CV Accuracy (%)", x=names, y=cv_acc, marker_color="#86efac"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Classifier Performance Comparison (80:20 Stratified Split & 5-Fold CV)",
        yaxis_title="Score (%)",
        yaxis_range=[90, 101],
        height=370,
        margin=dict(l=20, r=20, t=50, b=35),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
