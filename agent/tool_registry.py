"""
Member 1 Tool Registry — Central integration hub for all agricultural tools.

Member 2 owns:
  - tools.mandi.mandi_prices.get_mandi_prices
  - tools.mandi.profit_calculator.calculate_best_mandi
  - tools.weather.weather_api.get_weather

Member 3 owns:
  - tools.schemes.rag_pipeline.search_scheme
"""

from __future__ import annotations

import inspect
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from agent import demo_tools
from config.settings import get_settings
from shared.exceptions import ToolNotImplementedError
from shared.schemas import ToolCallTrace
from shared.validators import normalize_crop_name, validate_quantity_kg
from tools.mandi.mandi_prices import get_mandi_prices
from tools.mandi.profit_calculator import calculate_best_mandi
from tools.schemes.rag_pipeline import search_scheme
from tools.weather.weather_api import get_weather

logger = logging.getLogger(__name__)


AVAILABLE_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_mandi_prices": get_mandi_prices,
    "calculate_best_mandi": calculate_best_mandi,
    "get_weather": get_weather,
    "search_scheme": search_scheme,
}

DEMO_FALLBACK_TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "get_mandi_prices": demo_tools.sim_get_mandi_prices,
    "calculate_best_mandi": demo_tools.sim_calculate_best_mandi,
    "get_weather": demo_tools.sim_get_weather,
    "search_scheme": demo_tools.sim_search_scheme,
}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        name="get_mandi_prices",
        description="Get today's live crop/vegetable prices across nearby mandis for a given crop and Location A.",
        parameters={
            "type": "object",
            "properties": {
                "crop": {
                    "type": "string",
                    "description": "Vegetable or crop name (e.g., Tomato, Onion, Potato, Brinjal, Bhindi, Green Chilli, Cabbage, Paddy, Chilli, Cotton).",
                },
                "location": {
                    "type": "string",
                    "description": "Farmer location or district (e.g., Guntur, Vijayawada).",
                },
            },
            "required": ["crop"],
        },
    ),
    ToolSpec(
        name="calculate_best_mandi",
        description=(
            "Fetch today's live market prices, compute OSRM highway distances and full transport/handling charges, "
            "and rank cities to find where the farmer earns maximum net profit."
        ),
        parameters={
            "type": "object",
            "properties": {
                "crop": {
                    "type": "string",
                    "description": "Vegetable or crop name (e.g., Tomato, Onion, Potato, Brinjal, Chilli, Paddy).",
                },
                "quantity_kg": {
                    "type": "number",
                    "description": "Total harvest quantity in kilograms (e.g., 500).",
                },
                "farmer_location": {
                    "type": "string",
                    "description": "Farmer's current town or village / Location A (e.g., Guntur).",
                },
            },
            "required": ["crop", "quantity_kg", "farmer_location"],
        },
    ),
    ToolSpec(
        name="get_weather",
        description="Get current weather, 3-day rainfall forecast, and agricultural alerts for a location.",
        parameters={
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City, mandal, or district name."}
            },
            "required": ["location"],
        },
    ),
    ToolSpec(
        name="search_scheme",
        description=(
            "Search government agricultural schemes (PM-KISAN, PMFBY, Rythu Bharosa, KCC, PM-KUSUM) "
            "including benefits, eligibility, and required documents."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Farmer's question or scheme topic.",
                }
            },
            "required": ["query"],
        },
    ),
]


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Return tool schemas formatted for OpenAI / compatible function calling."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in TOOL_SPECS
    ]


def _invoke_with_fallback(
    tool_name: str,
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Call teammate live implementation; fall back to demo simulator only if allowed."""
    settings = get_settings()
    live_fn = AVAILABLE_TOOLS[tool_name]

    # Filter kwargs to match the target function signature cleanly
    sig = inspect.signature(live_fn)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}

    try:
        result = live_fn(**accepted)
        if not isinstance(result, dict):
            raise TypeError(f"Tool '{tool_name}' must return a dict, got {type(result).__name__}.")
        return result, "live"
    except (NotImplementedError, ToolNotImplementedError) as exc:
        if settings.allow_demo_fallback and tool_name in DEMO_FALLBACK_TOOLS:
            logger.info("Tool '%s' not implemented yet (%s); using demo simulator.", tool_name, exc)
            sim_fn = DEMO_FALLBACK_TOOLS[tool_name]
            sim_sig = inspect.signature(sim_fn)
            sim_kwargs = {k: v for k, v in kwargs.items() if k in sim_sig.parameters}
            return sim_fn(**sim_kwargs), "demo_simulator"
        raise


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    default_location: str = "Guntur",
) -> tuple[ToolCallTrace, list[str]]:
    """
    Validate arguments, execute the agricultural tool, and return a structured ToolCallTrace.
    """
    if tool_name not in AVAILABLE_TOOLS:
        trace = ToolCallTrace(
            tool_name=tool_name,
            arguments=arguments,
            success=False,
            error=f"Unknown tool '{tool_name}'.",
        )
        return trace, []

    start = time.perf_counter()
    warnings: list[str] = []
    clean_args = dict(arguments or {})

    try:
        if tool_name == "get_mandi_prices":
            clean_args["crop"] = normalize_crop_name(str(clean_args.get("crop", "Tomato")))
            clean_args["location"] = str(clean_args.get("location") or default_location).strip()

        elif tool_name == "calculate_best_mandi":
            clean_args["crop"] = normalize_crop_name(str(clean_args.get("crop", "Tomato")))
            clean_args["quantity_kg"] = validate_quantity_kg(
                float(clean_args.get("quantity_kg") or 500.0)
            )
            clean_args["farmer_location"] = str(
                clean_args.get("farmer_location") or default_location
            ).strip()

        elif tool_name == "get_weather":
            clean_args["location"] = str(clean_args.get("location") or default_location).strip()

        elif tool_name == "search_scheme":
            clean_args["query"] = str(clean_args.get("query") or "PM-KISAN").strip()

        result, source = _invoke_with_fallback(tool_name, clean_args)

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return (
            ToolCallTrace(
                tool_name=tool_name,
                arguments=clean_args,
                result=result,
                source=source,  # type: ignore[arg-type]
                duration_ms=elapsed_ms,
                success=True,
            ),
            warnings,
        )

    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.exception("Error executing tool '%s'", tool_name)
        return (
            ToolCallTrace(
                tool_name=tool_name,
                arguments=clean_args,
                result={},
                source="live",
                duration_ms=elapsed_ms,
                success=False,
                error=str(exc),
            ),
            warnings,
        )


def get_tools_implementation_status() -> dict[str, str]:
    """Probe which teammate tools are live vs still using stub/demo fallback."""
    status: dict[str, str] = {}
    sample_args = {
        "get_mandi_prices": {"crop": "Tomato", "location": "Guntur"},
        "calculate_best_mandi": {"crop": "Tomato", "quantity_kg": 100.0, "farmer_location": "Guntur"},
        "get_weather": {"location": "Guntur"},
        "search_scheme": {"query": "PM-KISAN"},
    }
    for name, fn in AVAILABLE_TOOLS.items():
        try:
            sig = inspect.signature(fn)
            args = {k: v for k, v in sample_args[name].items() if k in sig.parameters}
            fn(**args)
            status[name] = "live"
        except (NotImplementedError, ToolNotImplementedError):
            status[name] = "stub_demo_fallback"
        except Exception as exc:
            status[name] = f"live_error: {type(exc).__name__}"
    return status
