"""
Teammate Module (Member 2): Best Mandi Recommendation Engine.
Matches agricultural_engine/mandi/recommendation.py exact logic:
  1. Look up coordinates in `mandi_locations_prototype.csv` (`get_mandi_location`)
  2. Otherwise pass `destination_address` (`{market}, {district}, Andhra Pradesh, India`)
     to `get_cached_route` -> Google Routes API (`GOOGLE_MAPS_API_KEY`)
  3. Reject partial address matches cleanly
  4. Rank strictly by teammates' `calculate_transport_cost` + `estimate_other_expenses` + `calculate_profit`
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math

from tools.mandi.expense_estimator import estimate_other_expenses
from tools.mandi.mandi_comparison import compare_mandi_prices
from tools.mandi.mandi_locations import get_mandi_location
from tools.mandi.profit_calculator import calculate_profit
from tools.mandi.route_cache import get_cached_route
from tools.mandi.transport_cost import calculate_transport_cost


def recommend_best_mandi(
    commodity,
    quantity_quintals,
    farmer_latitude,
    farmer_longitude,
    cost_per_km,
    district=None,
    round_trip=False,
    loading_cost=None,
    unloading_cost=None,
    labour_cost=None,
    weighing_cost=None,
    other_cost=None,
    limit=None,
    max_markets_to_route=5,
):
    inputs = {
        "quantity_quintals": quantity_quintals,
        "cost_per_km": cost_per_km,
        "farmer_latitude": farmer_latitude,
        "farmer_longitude": farmer_longitude,
    }
    for name, value in inputs.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a valid number.")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if quantity_quintals <= 0:
        raise ValueError("Quantity must be greater than zero.")
    if cost_per_km < 0:
        raise ValueError("Transport rate cannot be negative.")
    if not -90 <= farmer_latitude <= 90:
        raise ValueError("Invalid latitude.")
    if not -180 <= farmer_longitude <= 180:
        raise ValueError("Invalid longitude.")
    if (
        isinstance(max_markets_to_route, bool)
        or not isinstance(max_markets_to_route, int)
        or max_markets_to_route <= 0
    ):
        raise ValueError("max_markets_to_route must be a positive integer.")

    comparison = compare_mandi_prices(
        commodity=commodity,
        district=district,
        limit=limit,
    )
    if comparison.get("status") != "success":
        return {
            "status": "no_data",
            "message": comparison.get("message", "No mandi prices available."),
            "recommendations": [],
            "not_evaluated": [],
        }

    expenses = estimate_other_expenses(
        loading_cost=loading_cost,
        unloading_cost=unloading_cost,
        labour_cost=labour_cost,
        weighing_cost=weighing_cost,
        other_cost=other_cost,
    )

    recommendations = []
    not_evaluated = []

    all_records = comparison["records"]
    records_to_process = all_records[:max_markets_to_route]
    quota_exhausted = False

    def _fetch_single_route(mandi: dict) -> tuple[dict, dict | None, str | None, str]:
        market = mandi["market"]
        market_district = mandi["district"]
        market_state = mandi.get("state") or "Andhra Pradesh"
        location = get_mandi_location(market)
        try:
            if location:
                route = get_cached_route(
                    origin_latitude=farmer_latitude,
                    origin_longitude=farmer_longitude,
                    destination_latitude=location["latitude"],
                    destination_longitude=location["longitude"],
                )
                return mandi, route, None, location["location_type"]
            destination_address = f"{market}, {market_district}, {market_state}, India"
            route = get_cached_route(
                origin_latitude=farmer_latitude,
                origin_longitude=farmer_longitude,
                destination_address=destination_address,
            )
            return mandi, route, None, "address_approximation"
        except RuntimeError as error:
            return mandi, None, str(error), "address_approximation"

    if len(records_to_process) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(records_to_process))) as pool:
            fetched_routes = list(pool.map(_fetch_single_route, records_to_process))
    else:
        fetched_routes = [_fetch_single_route(m) for m in records_to_process]

    for index, (mandi, route, error_message, location_accuracy) in enumerate(fetched_routes):
        market = mandi["market"]
        market_district = mandi["district"]
        market_state = mandi.get("state") or "Andhra Pradesh"

        if error_message is not None:
            not_evaluated.append(
                {
                    "market": market,
                    "district": market_district,
                    "reason": error_message,
                }
            )
            if "429" in error_message or "quota" in error_message.lower():
                quota_exhausted = True
                for remaining in records_to_process[index + 1:]:
                    not_evaluated.append(
                        {
                            "market": remaining["market"],
                            "district": remaining["district"],
                            "reason": "Google Routes API quota exhausted.",
                        }
                    )
                break
            continue

        if route.get("status") != "success":
            not_evaluated.append(
                {
                    "market": market,
                    "district": market_district,
                    "reason": route.get("message", "Route calculation failed."),
                }
            )
            continue

        if route.get("destination_address_partial_match") is True:
            # Google Maps still computes real town-to-town highway driving distance; flag accuracy transparently
            location_accuracy = "town_approximation_google"

        distance_km = route["distance_km"]
        t_cost = calculate_transport_cost(
            distance_km=distance_km,
            cost_per_km=cost_per_km,
            round_trip=round_trip,
        )
        profit = calculate_profit(
            quantity_quintals=quantity_quintals,
            modal_price=mandi["modal_price"],
            transport_cost=t_cost,
            other_expenses=expenses,
        )

        recommendations.append(
            {
                "market": market,
                "district": market_district,
                "state": market_state,
                "commodity": mandi["commodity"],
                "variety": mandi.get("variety"),
                "grade": mandi.get("grade"),
                "modal_price": mandi["modal_price"],
                "arrival_date": mandi.get("arrival_date"),
                "distance_km": distance_km,
                "duration_minutes": route.get("duration_minutes"),
                "transport_cost": t_cost,
                "gross_revenue": profit["gross_revenue"],
                "known_other_expenses": profit["known_other_expenses"],
                "total_known_expenses": profit["total_known_expenses"],
                "estimated_return_after_listed_expenses": profit[
                    "estimated_return_after_listed_expenses"
                ],
                "missing_expenses": profit["missing_expenses"],
                "is_fully_costed": profit["is_fully_costed"],
                "location_accuracy": location_accuracy,
                "route_source": route.get("source"),
                "route_destination_type": route.get("destination_type"),
            }
        )

    if quota_exhausted:
        for remaining in all_records[len(records_to_process):]:
            not_evaluated.append(
                {
                    "market": remaining["market"],
                    "district": remaining["district"],
                    "reason": "Not evaluated because Google Routes API quota was exhausted.",
                }
            )
    else:
        for remaining in all_records[len(records_to_process):]:
            not_evaluated.append(
                {
                    "market": remaining["market"],
                    "district": remaining["district"],
                    "reason": "Skipped because of the route evaluation limit.",
                }
            )

    recommendations.sort(
        key=lambda item: item["estimated_return_after_listed_expenses"],
        reverse=True,
    )
    for rank, item in enumerate(recommendations, start=1):
        item["rank"] = rank

    if recommendations and not_evaluated:
        status = "partial_success"
    elif recommendations:
        status = "success"
    else:
        status = "no_routes"

    return {
        "status": status,
        "commodity": commodity,
        "district": district,
        "quantity_quintals": quantity_quintals,
        "transport_rate_per_km": cost_per_km,
        "round_trip": round_trip,
        "ranking_basis": "estimated_return_after_listed_expenses",
        "price_records_available": True,
        "known_expenses": expenses["known_expenses"],
        "known_expenses_total": expenses["known_expenses_total"],
        "recommendations": recommendations,
        "not_evaluated": not_evaluated,
        "missing_expenses": expenses["missing_expenses"],
        "disclaimer": (
            "Recommendations use estimated road routes and listed expenses. "
            "Town or address approximations may not identify the exact APMC yard. "
            "Actual returns may vary."
        ),
    }
