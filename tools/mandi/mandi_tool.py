"""Teammate Module (Member 2): Top-level Mandi Tool Entrypoint from agricultural_engine."""

from __future__ import annotations

from tools.mandi.mandi_comparison import compare_mandi_prices
from tools.mandi.recommendation import recommend_best_mandi
from tools.mandi.response_formatter import format_mandi_response

SUPPORTED_INTENTS = {
    "price_lookup",
    "price_comparison",
    "profit_recommendation",
}


def mandi_tool(
    intent,
    commodity,
    district=None,
    quantity_quintals=None,
    farmer_latitude=None,
    farmer_longitude=None,
    cost_per_km=None,
    round_trip=False,
    loading_cost=None,
    unloading_cost=None,
    labour_cost=None,
    weighing_cost=None,
    other_cost=None,
    limit=10,
    max_markets_to_route=5,
):
    if intent not in SUPPORTED_INTENTS:
        return format_mandi_response(
            intent=intent,
            commodity=commodity,
            status="invalid_input",
            message="Unsupported mandi intent.",
        )
    if not isinstance(commodity, str) or not commodity.strip():
        return format_mandi_response(
            intent=intent,
            commodity=commodity,
            status="invalid_input",
            message="A valid crop name is required.",
        )

    commodity = commodity.strip()
    try:
        comparison = compare_mandi_prices(commodity=commodity, district=district, limit=limit)
        if comparison.get("status") != "success":
            return format_mandi_response(
                intent=intent,
                commodity=commodity,
                status="no_data",
                result={"available": False, "requested_district": district},
                message="No matching crop records were found in the available mandi dataset.",
            )

        price_records = comparison.get("records", [])
        if not price_records:
            return format_mandi_response(
                intent=intent,
                commodity=commodity,
                status="no_data",
                result={"available": False},
                message="No mandi price records are available.",
            )

        if intent == "price_lookup":
            return format_mandi_response(
                intent=intent,
                commodity=commodity,
                status="success",
                result={
                    "commodity": commodity,
                    "district": district,
                    "total_markets": comparison.get("total_markets"),
                    "prices": price_records,
                },
                records=price_records,
                message="Mandi prices retrieved successfully.",
            )

        if intent == "price_comparison":
            return format_mandi_response(
                intent=intent,
                commodity=commodity,
                status="success",
                result={
                    "commodity": commodity,
                    "district": district,
                    "total_markets": comparison.get("total_markets"),
                    "ranking_basis": comparison.get("ranking_basis"),
                    "best_market": comparison.get("best_market"),
                    "markets": price_records,
                },
                records=price_records,
                message="Mandi price comparison completed.",
            )

        required_inputs = {
            "quantity_quintals": quantity_quintals,
            "farmer_latitude": farmer_latitude,
            "farmer_longitude": farmer_longitude,
            "cost_per_km": cost_per_km,
        }
        missing_inputs = [n for n, v in required_inputs.items() if v is None]
        if missing_inputs:
            return format_mandi_response(
                intent=intent,
                commodity=commodity,
                status="invalid_input",
                result={"missing_inputs": missing_inputs},
                records=price_records,
                message="More information is required before calculating estimated returns.",
            )

        recommendation = recommend_best_mandi(
            commodity=commodity,
            quantity_quintals=quantity_quintals,
            farmer_latitude=farmer_latitude,
            farmer_longitude=farmer_longitude,
            cost_per_km=cost_per_km,
            district=district,
            round_trip=round_trip,
            loading_cost=loading_cost,
            unloading_cost=unloading_cost,
            labour_cost=labour_cost,
            weighing_cost=weighing_cost,
            other_cost=other_cost,
            limit=limit,
            max_markets_to_route=max_markets_to_route,
        )
        recommendation["price_records"] = price_records
        return format_mandi_response(
            intent=intent,
            commodity=commodity,
            status=recommendation.get("status", "error"),
            result=recommendation,
            records=price_records,
            message=recommendation.get("message", "Mandi recommendation processing completed."),
        )
    except ValueError as error:
        return format_mandi_response(
            intent=intent,
            commodity=commodity,
            status="invalid_input",
            message=str(error),
        )
    except Exception:
        return format_mandi_response(
            intent=intent,
            commodity=commodity,
            status="error",
            message="An internal error occurred while processing mandi data.",
        )
