"""Comprehensive tests for Teammates' Uploaded Agricultural Engine (Mandi + Weather) Integration."""

from __future__ import annotations

from unittest.mock import patch

import requests
from fastapi.testclient import TestClient

from agent.tool_registry import get_tools_implementation_status
from api.app import app
from shared.schemas import BestMandiResult, MandiPricesResult, WeatherResult
from shared.validators import normalize_crop_name
from tools.mandi.expense_estimator import estimate_other_expenses
from tools.mandi.mandi_comparison import compare_mandi_prices
from tools.mandi.mandi_locations import get_mandi_location, resolve_location_details
from tools.mandi.mandi_prices import get_available_crops, get_mandi_prices, load_mandi_prices
from tools.mandi.mandi_tool import mandi_tool
from tools.mandi.profit_calculator import calculate_best_mandi, calculate_profit
from tools.mandi.recommendation import recommend_best_mandi
from tools.mandi.transport_cost import calculate_transport_cost
from tools.weather.weather_advisory import generate_weather_advisory
from tools.weather.weather_api import get_weather


def test_teammate_dataset_loaded_and_crop_aliases():
    df = load_mandi_prices()
    assert len(df) >= 200
    crops = get_available_crops()
    assert "Tomato" in crops
    assert "Paddy(Common)" in crops

    assert normalize_crop_name("టమాటా") == "Tomato"
    assert normalize_crop_name("mirapakaya") == "Chilli"

    comp = compare_mandi_prices("Tomato", limit=5)
    assert comp["status"] == "success"
    assert comp["records"][0]["modal_price"] >= comp["records"][-1]["modal_price"]

    # Vegetable not in AP subset seamlessly resolves from teammate's all-India dataset
    potato_res = get_mandi_prices("Potato", location="Guntur")
    MandiPricesResult(**potato_res)
    assert len(potato_res["prices"]) >= 1


def test_teammate_transport_expenses_and_profit_formulas():
    one_way = calculate_transport_cost(30, 25, round_trip=False)
    round_trip = calculate_transport_cost(30, 25, round_trip=True)
    assert one_way == 750.0
    assert round_trip == 1500.0

    expenses = estimate_other_expenses(loading_cost=200, unloading_cost=150, labour_cost=100)
    assert expenses["known_expenses_total"] == 450.0
    assert set(expenses["missing_expenses"]) == {"weighing", "other"}
    assert expenses["all_expenses_available"] is False

    prof = calculate_profit(quantity_quintals=20, modal_price=2400, transport_cost=750, other_expenses=expenses)
    assert prof["gross_revenue"] == 48000.0
    assert prof["total_known_expenses"] == 1200.0
    assert prof["estimated_return_after_listed_expenses"] == 46800.0


def test_teammate_recommendation_and_location_lookup():
    assert get_mandi_location("Bapatla APMC") is not None
    assert get_mandi_location("Bapatla") is not None
    loc = resolve_location_details("Guntur")
    assert abs(loc["lat"] - 16.3067) < 0.1

    with patch("tools.mandi.route_distance.requests.get", side_effect=requests.ConnectionError("offline")):
        rec = recommend_best_mandi(
            commodity="Tomato",
            quantity_quintals=5,
            farmer_latitude=16.3067,
            farmer_longitude=80.4365,
            cost_per_km=15,
            loading_cost=100,
            max_markets_to_route=5,
        )
        assert rec["status"] in ("success", "partial_success")
        assert len(rec["recommendations"]) >= 1
        assert rec["recommendations"][0]["rank"] == 1

        best = calculate_best_mandi("Tomato", 500.0, "Guntur", loading_cost=100.0)
        parsed = BestMandiResult(**best)
        assert parsed.price_source == "teammate_agmarknet_dataset"
        assert parsed.estimated_net_profit == round(parsed.gross_revenue - parsed.transport_cost, 2)


def test_teammate_mandi_tool_entrypoint():
    out = mandi_tool(intent="price_comparison", commodity="Paddy(Common)", limit=5)
    assert out["status"] == "success"
    assert len(out["result"]["markets"]) >= 1


def test_teammate_weather_advisory_and_tool():
    sample_raw = {
        "current": {"temperature_2m": 31.0, "relative_humidity_2m": 88.0, "wind_speed_10m": 32.0},
        "daily": {
            "temperature_2m_max": [36.5],
            "precipitation_probability_max": [85.0],
            "precipitation_sum": [20.0],
        },
    }
    adv = generate_weather_advisory(sample_raw)
    cats = {a["category"] for a in adv}
    assert {"rain", "high_temperature", "humidity", "wind"}.issubset(cats)

    with patch("tools.weather.weather_api.requests.get", side_effect=requests.ConnectionError("offline")):
        w = get_weather("Guntur")
        parsed = WeatherResult(**w)
        assert len(parsed.forecast) == 7


def test_integrated_mandi_weather_fastapi_and_all_tools_live():
    with (
        patch("tools.mandi.route_distance.requests.get", side_effect=requests.ConnectionError("offline")),
        patch("tools.weather.weather_api.requests.get", side_effect=requests.ConnectionError("offline")),
    ):
        client = TestClient(app)

        assert client.get("/api/mandi/crops").status_code == 200
        assert client.get("/api/mandi/locations").json()["count"] >= 40
        assert client.get("/api/mandi/prices", params={"crop": "Paddy", "location": "Guntur"}).status_code == 200

        best_resp = client.post(
            "/api/mandi/best",
            json={
                "crop": "Tomato",
                "quantity_kg": 500,
                "farmer_location": "Guntur",
                "cost_per_km": 15,
                "loading_cost": 100,
            },
        )
        assert best_resp.status_code == 200
        BestMandiResult(**best_resp.json()["data"])

        w_resp = client.get("/api/weather", params={"location": "Vijayawada"})
        assert w_resp.status_code == 200
        WeatherResult(**w_resp.json()["data"])

        status = get_tools_implementation_status()
        for tool_name, state in status.items():
            assert state == "live", f"{tool_name} was not live: {state}"
