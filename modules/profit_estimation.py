"""
ROOTX – SmartFarm AI
Module 6: Profit & Yield Estimation Calculator

Calculates total cultivation expenses, expected gross revenue, net profit/loss,
profit margin, ROI, and break-even price per quintal from farmer-provided inputs.
All outputs are explicitly labelled as planning estimates, not guaranteed earnings.
"""

from __future__ import annotations

from typing import Any

# Editable baseline Indian reference estimates (per acre, in INR & quintals)
# Farmers can and should override every field with local mandi rates and actual costs.
CROP_ECONOMICS_BASELINE: dict[str, dict[str, float]] = {
    "rice": {"seed": 2200, "fertilizer": 5200, "labour": 9500, "irrigation": 3200, "other": 2500, "yield_qtl_acre": 22.0, "price_qtl": 2300},
    "maize": {"seed": 2400, "fertilizer": 4500, "labour": 6500, "irrigation": 2200, "other": 2000, "yield_qtl_acre": 24.0, "price_qtl": 2225},
    "chickpea": {"seed": 2800, "fertilizer": 2800, "labour": 5000, "irrigation": 1500, "other": 1600, "yield_qtl_acre": 8.0, "price_qtl": 5650},
    "kidneybeans": {"seed": 3200, "fertilizer": 3200, "labour": 5500, "irrigation": 1800, "other": 1800, "yield_qtl_acre": 7.5, "price_qtl": 6800},
    "pigeonpeas": {"seed": 1800, "fertilizer": 2600, "labour": 5500, "irrigation": 1400, "other": 1500, "yield_qtl_acre": 7.0, "price_qtl": 7550},
    "mothbeans": {"seed": 1400, "fertilizer": 1800, "labour": 4000, "irrigation": 900, "other": 1200, "yield_qtl_acre": 4.5, "price_qtl": 6200},
    "mungbean": {"seed": 1800, "fertilizer": 2200, "labour": 4500, "irrigation": 1400, "other": 1400, "yield_qtl_acre": 5.0, "price_qtl": 8680},
    "blackgram": {"seed": 1800, "fertilizer": 2200, "labour": 4500, "irrigation": 1400, "other": 1400, "yield_qtl_acre": 5.5, "price_qtl": 7400},
    "lentil": {"seed": 2200, "fertilizer": 2400, "labour": 4800, "irrigation": 1300, "other": 1400, "yield_qtl_acre": 6.5, "price_qtl": 6700},
    "pomegranate": {"seed": 12000, "fertilizer": 14000, "labour": 18000, "irrigation": 7000, "other": 8000, "yield_qtl_acre": 45.0, "price_qtl": 5500},
    "banana": {"seed": 14000, "fertilizer": 16000, "labour": 18000, "irrigation": 8500, "other": 7500, "yield_qtl_acre": 140.0, "price_qtl": 1400},
    "mango": {"seed": 8000, "fertilizer": 10000, "labour": 14000, "irrigation": 5000, "other": 6000, "yield_qtl_acre": 40.0, "price_qtl": 3800},
    "grapes": {"seed": 16000, "fertilizer": 18000, "labour": 24000, "irrigation": 8000, "other": 12000, "yield_qtl_acre": 80.0, "price_qtl": 4200},
    "watermelon": {"seed": 4500, "fertilizer": 6000, "labour": 8000, "irrigation": 3500, "other": 4000, "yield_qtl_acre": 100.0, "price_qtl": 950},
    "muskmelon": {"seed": 4200, "fertilizer": 5500, "labour": 7500, "irrigation": 3200, "other": 3500, "yield_qtl_acre": 70.0, "price_qtl": 1300},
    "apple": {"seed": 15000, "fertilizer": 14000, "labour": 22000, "irrigation": 6000, "other": 12000, "yield_qtl_acre": 50.0, "price_qtl": 5500},
    "orange": {"seed": 9000, "fertilizer": 11000, "labour": 14000, "irrigation": 5500, "other": 6000, "yield_qtl_acre": 55.0, "price_qtl": 2800},
    "papaya": {"seed": 6500, "fertilizer": 10500, "labour": 13000, "irrigation": 5000, "other": 5000, "yield_qtl_acre": 130.0, "price_qtl": 1200},
    "coconut": {"seed": 6000, "fertilizer": 8500, "labour": 11000, "irrigation": 4500, "other": 4000, "yield_qtl_acre": 45.0, "price_qtl": 2800},
    "cotton": {"seed": 2800, "fertilizer": 5800, "labour": 10500, "irrigation": 3200, "other": 3000, "yield_qtl_acre": 10.0, "price_qtl": 7121},
    "jute": {"seed": 1800, "fertilizer": 3600, "labour": 11500, "irrigation": 1800, "other": 2200, "yield_qtl_acre": 11.0, "price_qtl": 5335},
    "coffee": {"seed": 10000, "fertilizer": 12000, "labour": 19000, "irrigation": 5000, "other": 7000, "yield_qtl_acre": 6.0, "price_qtl": 18000},
}


def get_crop_baseline(crop: str) -> dict[str, float]:
    """Return editable per-acre baseline numbers for a selected crop."""
    return CROP_ECONOMICS_BASELINE.get(
        crop.lower(),
        {
            "seed": 2500,
            "fertilizer": 4500,
            "labour": 7500,
            "irrigation": 2500,
            "other": 2000,
            "yield_qtl_acre": 15.0,
            "price_qtl": 3500,
        },
    )


def estimate_profit(
    *,
    crop: str,
    area_acres: float,
    seed_cost: float,
    fertilizer_cost: float,
    labour_cost: float,
    irrigation_cost: float,
    other_expenses: float,
    expected_yield_total: float,
    selling_price_per_unit: float,
) -> dict[str, Any]:
    """
    Calculate farming expenses, revenue, profit/loss, and margin.
    Cost inputs are total across the cultivated land area.
    """
    if area_acres <= 0:
        raise ValueError("Cultivated land area must be greater than 0 acres.")
    if any(
        v < 0
        for v in (
            seed_cost,
            fertilizer_cost,
            labour_cost,
            irrigation_cost,
            other_expenses,
            expected_yield_total,
            selling_price_per_unit,
        )
    ):
        raise ValueError("Costs, expected yield, and selling price cannot be negative.")

    breakdown = {
        "Seed / Planting Material": round(seed_cost, 2),
        "Fertilizer & Soil Amendments": round(fertilizer_cost, 2),
        "Labour & Field Operations": round(labour_cost, 2),
        "Irrigation & Energy": round(irrigation_cost, 2),
        "Other Expenses (Pesticides/Transport)": round(other_expenses, 2),
    }

    total_expenses = round(sum(breakdown.values()), 2)
    expected_revenue = round(expected_yield_total * selling_price_per_unit, 2)
    estimated_profit = round(expected_revenue - total_expenses, 2)

    profit_margin_pct = (
        round((estimated_profit / expected_revenue) * 100.0, 2)
        if expected_revenue > 0
        else -100.0 if total_expenses > 0 else 0.0
    )
    roi_pct = (
        round((estimated_profit / total_expenses) * 100.0, 2)
        if total_expenses > 0
        else 0.0
    )
    break_even_price = (
        round(total_expenses / expected_yield_total, 2)
        if expected_yield_total > 0
        else None
    )

    return {
        "crop": crop,
        "area_acres": round(area_acres, 2),
        "expense_breakdown": breakdown,
        "total_expenses": total_expenses,
        "expected_yield_total": round(expected_yield_total, 2),
        "selling_price_per_unit": round(selling_price_per_unit, 2),
        "expected_revenue": expected_revenue,
        "estimated_profit": estimated_profit,
        "profit_margin_pct": profit_margin_pct,
        "roi_pct": roi_pct,
        "break_even_price": break_even_price,
        "is_profitable": estimated_profit >= 0,
        "disclaimer": (
            "Financial Planning Estimate Only: Actual returns depend on realized yield, "
            "weather events, input price fluctuations, and local mandi selling rates. "
            "These calculations are estimates, not guaranteed earnings."
        ),
    }
