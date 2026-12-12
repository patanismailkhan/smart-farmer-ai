"""Teammate Module (Member 2): Weather Response Formatter from agricultural_engine."""

from __future__ import annotations

from datetime import datetime, timezone


def format_weather_response(
    status,
    latitude=None,
    longitude=None,
    result=None,
    advisories=None,
    message=None,
    source="Open-Meteo",
):
    return {
        "tool": "weather",
        "status": status,
        "intent": "weather_information",
        "location": (
            {"latitude": latitude, "longitude": longitude}
            if latitude is not None and longitude is not None
            else None
        ),
        "source": source,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "result": result or {},
        "advisories": advisories or [],
        "message": message,
        "llm_context": {
            "instruction": (
                "Use the supplied weather data and agricultural advisories "
                "to answer the farmer's question accurately."
            )
        },
    }
