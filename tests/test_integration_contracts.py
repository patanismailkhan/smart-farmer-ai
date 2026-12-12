"""
Integration Contract Tests for Member 2 (Mandi + Weather) and Member 3 (Schemes RAG).
Run after merging teammate PRs to verify function signatures and JSON return schemas.
"""

from __future__ import annotations

import inspect

from agent import demo_tools
from shared.schemas import (
    BestMandiResult,
    MandiPricesResult,
    SchemeSearchResult,
    WeatherResult,
)
from tools.mandi.mandi_prices import get_mandi_prices
from tools.mandi.profit_calculator import calculate_best_mandi
from tools.schemes.rag_pipeline import search_scheme
from tools.weather.weather_api import get_weather


def test_teammate_function_signatures_exist():
    assert "crop" in inspect.signature(get_mandi_prices).parameters
    assert {"crop", "quantity_kg", "farmer_location"}.issubset(
        inspect.signature(calculate_best_mandi).parameters
    )
    assert "location" in inspect.signature(get_weather).parameters
    assert "query" in inspect.signature(search_scheme).parameters


def test_contract_schemas_validate_demo_and_live_outputs():
    """Validate schemas against demo fixtures and against live tools when implemented."""
    MandiPricesResult(**demo_tools.sim_get_mandi_prices("Tomato", "Guntur"))
    BestMandiResult(**demo_tools.sim_calculate_best_mandi("Tomato", 500, "Guntur"))
    WeatherResult(**demo_tools.sim_get_weather("Guntur"))
    SchemeSearchResult(**demo_tools.sim_search_scheme("PM-KISAN"))

    # If Member 2 or Member 3 have implemented any live function, validate it too!
    checks = [
        (lambda: get_mandi_prices("Tomato", "Guntur"), MandiPricesResult),
        (lambda: calculate_best_mandi("Tomato", 500, "Guntur"), BestMandiResult),
        (lambda: get_weather("Guntur"), WeatherResult),
        (lambda: search_scheme("PM-KISAN"), SchemeSearchResult),
    ]
    for fn, model_cls in checks:
        try:
            res = fn()
            model_cls(**res)
        except NotImplementedError:
            pass
