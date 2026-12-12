"""
Teammate Module (Member 2): Farmer Profit Calculator & Unified Contract Adapter.
Uses the exact `calculate_profit` logic and `recommend_best_mandi` engine from
agricultural_engine/mandi/profit_calculator.py.
"""

from __future__ import annotations

import math
from typing import Any

from shared.validators import normalize_crop_name, validate_quantity_kg
from tools.mandi.mandi_locations import resolve_location_details
from tools.mandi.transport_cost import default_cost_per_km_for_load, vehicle_label_for_rate


def calculate_profit(
    quantity_quintals,
    modal_price,
    transport_cost,
    other_expenses=None,
):
    """
    Calculate gross revenue and estimated return after listed expenses.
    All monetary values are in INR. Modal price is per quintal.
    """
    values = {
        "quantity_quintals": quantity_quintals,
        "modal_price": modal_price,
        "transport_cost": transport_cost,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a valid number.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be non-negative and finite.")

    gross_revenue = quantity_quintals * modal_price
    known_other_expenses = 0.0
    missing_expenses: list[str] = []

    if other_expenses is not None:
        known_other_expenses = float(other_expenses["known_expenses_total"])
        missing_expenses = list(other_expenses["missing_expenses"])

    total_known_expenses = transport_cost + known_other_expenses
    estimated_return = gross_revenue - total_known_expenses

    return {
        "quantity_quintals": quantity_quintals,
        "modal_price": modal_price,
        "gross_revenue": round(gross_revenue, 2),
        "transport_cost": round(transport_cost, 2),
        "known_other_expenses": round(known_other_expenses, 2),
        "total_known_expenses": round(total_known_expenses, 2),
        "estimated_return_after_listed_expenses": round(estimated_return, 2),
        "missing_expenses": missing_expenses,
        "is_fully_costed": len(missing_expenses) == 0,
        "disclaimer": "Estimated return after listed expenses only. Actual return may vary.",
    }


def calculate_best_mandi(
    crop: str,
    quantity_kg: float,
    farmer_location: str = "Guntur",
    cost_per_km: float | None = None,
    round_trip: bool = False,
    loading_cost: float | None = None,
    unloading_cost: float | None = None,
    labour_cost: float | None = None,
    weighing_cost: float | None = None,
    other_cost: float | None = None,
    max_markets_to_route: int = 8,
) -> dict[str, Any]:
    """
    Integrated Best-Mandi entry point powered strictly by teammates'
    `recommend_best_mandi` & `calculate_profit` logic from agricultural_engine.
    """
    from tools.mandi.recommendation import recommend_best_mandi

    canonical_crop = normalize_crop_name(crop)
    qty_kg = validate_quantity_kg(quantity_kg)
    qty_qtl = round(qty_kg / 100.0, 4)
    clean_location = (farmer_location or "Guntur").strip().title()

    origin = resolve_location_details(clean_location)
    # Match teammates' default vehicle rate from agricultural_engine/main.py (25 INR/km) when unspecified
    effective_rate = float(cost_per_km) if cost_per_km is not None else 25.0
    vehicle_type = vehicle_label_for_rate(effective_rate)

    rec = recommend_best_mandi(
        commodity=canonical_crop,
        quantity_quintals=qty_qtl,
        farmer_latitude=float(origin["lat"]),
        farmer_longitude=float(origin["lon"]),
        cost_per_km=effective_rate,
        district=None,
        round_trip=round_trip,
        loading_cost=loading_cost,
        unloading_cost=unloading_cost,
        labour_cost=labour_cost,
        weighing_cost=weighing_cost,
        other_cost=other_cost,
        limit=10,
        max_markets_to_route=max_markets_to_route,
    )

    recs = rec.get("recommendations") or []
    if not recs:
        raise ValueError(rec.get("message") or f"No mandi price records found for '{canonical_crop}'.")

    comparison = [
        {
            "mandi_name": str(r["market"]),
            "district": str(r.get("district", "")),
            "state": str(r.get("state", "Andhra Pradesh")),
            "arrival_date": str(r.get("arrival_date", "")),
            "price_change": "",
            "distance_km": float(r["distance_km"]),
            "travel_duration_min": float(r.get("duration_minutes") or 0.0),
            "distance_source": str(r.get("route_source") or "Google Routes / Cache"),
            "vehicle_type": vehicle_type,
            "selling_price_per_quintal": float(r["modal_price"]),
            "gross_revenue": float(r["gross_revenue"]),
            "transport_cost": float(r["total_known_expenses"]),
            "estimated_net_profit": float(r["estimated_return_after_listed_expenses"]),
        }
        for r in recs
    ]

    best = comparison[0]
    local_baseline = min(comparison, key=lambda item: item["distance_km"])
    profit_gain = round(max(0.0, best["estimated_net_profit"] - local_baseline["estimated_net_profit"]), 2)

    known_exp = rec.get("known_expenses") or {}
    best_raw = recs[0]
    breakdown = {
        "vehicle_type": vehicle_type,
        "cost_per_km": effective_rate,
        "round_trip": round_trip,
        "distance_km": best["distance_km"],
        "travel_duration_min": best["travel_duration_min"],
        "freight_cost": float(best_raw["transport_cost"]),
        "loading_unloading_cost": float(known_exp.get("loading", 0.0)) + float(known_exp.get("unloading", 0.0)),
        "labour_cost": float(known_exp.get("labour", 0.0)),
        "mandi_weighing_fee": float(known_exp.get("weighing", 0.0)),
        "other_cost": float(known_exp.get("other", 0.0)),
        "total_transport_cost": float(best_raw["total_known_expenses"]),
        "missing_expenses": rec.get("missing_expenses") or [],
        "is_fully_costed": bool(best_raw.get("is_fully_costed", False)),
    }

    return {
        "crop": canonical_crop,
        "quantity_kg": qty_kg,
        "farmer_location": clean_location,
        "recommended_mandi": best["mandi_name"],
        "distance_km": best["distance_km"],
        "selling_price": best["selling_price_per_quintal"],
        "gross_revenue": best["gross_revenue"],
        "transport_cost": best["transport_cost"],
        "estimated_net_profit": best["estimated_net_profit"],
        "profit_gain_over_local": profit_gain,
        "currency": "INR",
        "unit": "per quintal",
        "price_source": "teammate_agmarknet_dataset",
        "local_reference_mandi": local_baseline["mandi_name"],
        "transport_breakdown": breakdown,
        "comparison": comparison,
        "disclaimer": rec.get("disclaimer", ""),
    }
