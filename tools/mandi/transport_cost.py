"""
Teammate Module (Member 2): Transport Cost Calculator.
Exact calculation logic from agricultural_engine/mandi/transport_cost.py.
"""

from __future__ import annotations

import math


def default_cost_per_km_for_load(quantity_kg: float) -> float:
    """Default per-km vehicle charter rate in INR when the user leaves it unspecified."""
    if quantity_kg <= 800:
        return 15.0
    if quantity_kg <= 2500:
        return 22.0
    if quantity_kg <= 6000:
        return 31.0
    return 44.0


def vehicle_label_for_rate(cost_per_km: float) -> str:
    if cost_per_km <= 16.0:
        return "Auto / Mini-Loader"
    if cost_per_km <= 25.0:
        return "Tata Ace / Pickup"
    if cost_per_km <= 35.0:
        return "Eicher Light Truck"
    return "Heavy Agri Truck"


def calculate_transport_cost(
    distance_km,
    cost_per_km,
    round_trip=False,
):
    """
    Calculate estimated transportation cost.

    Args:
        distance_km: One-way road distance in kilometres.
        cost_per_km: Vehicle cost per kilometre in INR.
        round_trip: Whether the vehicle returns to its starting point.

    Returns:
        Estimated transport cost in INR.
    """
    if not isinstance(distance_km, (int, float)) or isinstance(distance_km, bool):
        raise ValueError("Distance must be numeric.")

    if not isinstance(cost_per_km, (int, float)) or isinstance(cost_per_km, bool):
        raise ValueError("Cost per km must be numeric.")

    if not math.isfinite(distance_km) or not math.isfinite(cost_per_km):
        raise ValueError("Distance and rate must be finite.")

    if distance_km < 0:
        raise ValueError("Distance cannot be negative.")

    if cost_per_km < 0:
        raise ValueError("Cost per km cannot be negative.")

    total_distance = distance_km * 2 if round_trip else distance_km
    return round(total_distance * cost_per_km, 2)
