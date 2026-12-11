"""
ROOTX – SmartFarm AI
Module 7: Explainable AI (XAI)

Explains why the primary crop was chosen and why the 2nd and 3rd options are
suitable alternatives, combining global Random Forest feature importances with
per-feature alignment against each crop's observed dataset profile.
"""

from __future__ import annotations

from typing import Any

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "N": ("Nitrogen (N)", "kg/ha equivalent"),
    "P": ("Phosphorus (P)", "kg/ha equivalent"),
    "K": ("Potassium (K)", "kg/ha equivalent"),
    "temperature": ("Temperature", "°C"),
    "humidity": ("Humidity", "%"),
    "ph": ("Soil pH", "unitless"),
    "rainfall": ("Rainfall", "mm"),
}


def _evaluate_feature_alignment(
    value: float,
    stats: dict[str, float],
) -> tuple[str, float]:
    """
    Evaluate how closely a single input aligns with a crop's dataset profile.
    Returns (status_label, alignment_score_0_to_100).
    """
    q25 = stats["q25"]
    q75 = stats["q75"]
    low = stats["min"]
    high = stats["max"]
    mean = stats["mean"]
    std = max(stats["std"], 1e-3)

    if q25 <= value <= q75:
        z = abs(value - mean) / std
        score = max(82.0, min(100.0, 100.0 - z * 12.0))
        return "Ideal Core Match", round(score, 1)
    if low <= value <= high:
        z = abs(value - mean) / std
        score = max(55.0, min(81.0, 82.0 - z * 10.0))
        direction = "Slightly Low" if value < q25 else "Slightly High"
        return f"Workable ({direction})", round(score, 1)

    gap = (low - value) if value < low else (value - high)
    span = max(high - low, std)
    penalty = min(50.0, (gap / span) * 45.0)
    direction = "Below Observed Range" if value < low else "Above Observed Range"
    return direction, round(max(5.0, 52.0 - penalty), 1)


def explain_recommendation(result: dict[str, Any]) -> dict[str, Any]:
    """Generate farmer-friendly Explainable AI insights for Top 3 crop predictions."""
    inputs: dict[str, float] = result["inputs"]
    top_three: list[dict[str, Any]] = result["top_three"]
    rf_importances: dict[str, float] = result.get("rf_feature_importances", {})

    if not top_three:
        return {}

    primary = top_three[0]
    primary_profile = primary.get("profile", {})

    factor_rows: list[dict[str, Any]] = []
    for feat, val in inputs.items():
        label, unit = FEATURE_LABELS.get(feat, (feat, ""))
        stats = primary_profile.get(feat)
        imp = float(rf_importances.get(feat, 0.0))
        if stats:
            status, align_score = _evaluate_feature_alignment(val, stats)
            ideal_range = f"{stats['q25']:.1f} – {stats['q75']:.1f} {unit}".strip()
            full_range = f"{stats['min']:.1f} – {stats['max']:.1f} {unit}".strip()
        else:
            status, align_score = "N/A", 50.0
            ideal_range = "N/A"
            full_range = "N/A"

        # Combined influence score = RF global importance * local alignment
        combined_strength = round(imp * align_score, 2)
        factor_rows.append(
            {
                "feature_key": feat,
                "feature": label,
                "unit": unit,
                "farmer_value": round(val, 2),
                "ideal_core_range": ideal_range,
                "observed_range": full_range,
                "rf_importance_pct": round(imp * 100.0, 2),
                "alignment_status": status,
                "alignment_score": align_score,
                "combined_strength": combined_strength,
            }
        )

    # Sort by RF importance descending so the most influential features come first
    factor_rows_sorted = sorted(
        factor_rows, key=lambda r: r["rf_importance_pct"], reverse=True
    )

    top_matching = [
        r for r in factor_rows_sorted if "Ideal" in r["alignment_status"] or "Workable" in r["alignment_status"]
    ]
    top_drivers = top_matching[:3] if top_matching else factor_rows_sorted[:3]
    driver_phrases = [
        f"**{r['feature']}** ({r['farmer_value']} {r['unit']}, ideal {r['ideal_core_range']})"
        for r in top_drivers
    ]

    top_1_narrative = (
        f"**{primary['crop'].title()}** was selected as the #1 recommendation "
        f"(model suitability score: **{primary['probability_pct']:.1f}%**) because your field's "
        f"{', '.join(driver_phrases)} closely match what {primary['crop'].title()} typically "
        f"requires in the training data. Across the entire model, **{_top_rf_names(rf_importances)}** "
        f"carry the highest weight when separating different crops."
    )

    alt_sentences: list[str] = []
    for alt in top_three[1:]:
        alt_name = alt["crop"].title()
        alt_profile = alt.get("profile", {})
        alt_good: list[str] = []
        alt_gap: list[str] = []
        for feat, val in inputs.items():
            st = alt_profile.get(feat)
            if not st:
                continue
            lbl, unit = FEATURE_LABELS[feat]
            status, _ = _evaluate_feature_alignment(val, st)
            if "Ideal" in status:
                alt_good.append(lbl)
            elif "Below" in status or "Above" in status:
                alt_gap.append(f"{lbl} (your {val:.1f} vs {alt_name}'s {st['q25']:.1f}–{st['q75']:.1f} {unit})")

        sentence = (
            f"- **#{alt['rank']} {alt_name} ({alt['probability_pct']:.1f}% score):** "
            f"Shares strong compatibility on {', '.join(alt_good[:3]) if alt_good else 'overall climate/soil balance'}."
        )
        if alt_gap:
            sentence += f" Main difference vs #1: {alt_gap[0]}."
        alt_sentences.append(sentence)

    alternatives_narrative = (
        "\n".join(alt_sentences)
        if alt_sentences
        else "No runner-up alternatives met threshold."
    )

    return {
        "primary_crop": primary["crop"],
        "factor_breakdown": factor_rows_sorted,
        "top_drivers": top_drivers,
        "top_1_narrative": top_1_narrative,
        "alternatives_narrative": alternatives_narrative,
        "causation_disclaimer": (
            "Important: Random Forest feature importance indicates which variables were most "
            "informative for separating crop classes in the dataset. It reflects statistical "
            "association, not proof of direct biological causation."
        ),
    }


def _top_rf_names(rf_importances: dict[str, float], k: int = 2) -> str:
    ordered = sorted(rf_importances.items(), key=lambda x: x[1], reverse=True)[:k]
    names = [FEATURE_LABELS.get(feat, (feat, ""))[0] for feat, _ in ordered]
    return " and ".join(names) if names else "key soil and weather inputs"
