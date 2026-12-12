"""Teammate Module (Member 2): Weather Tool Entrypoint from agricultural_engine."""

from __future__ import annotations

from tools.weather.weather_advisory import generate_weather_advisory
from tools.weather.weather_api import fetch_weather_by_coords
from tools.weather.weather_response_formatter import format_weather_response

SUPPORTED_INTENTS = {"current_weather", "weather_forecast", "farming_advisory"}


def weather_tool(intent: str, latitude: float, longitude: float) -> dict:
    if intent not in SUPPORTED_INTENTS:
        return format_weather_response(
            status="invalid_input",
            latitude=latitude,
            longitude=longitude,
            message="Unsupported weather intent.",
        )

    try:
        weather = fetch_weather_by_coords(latitude=latitude, longitude=longitude, forecast_days=7)
        current = weather["current"]
        daily = weather["daily"]
        advisories = generate_weather_advisory(weather)

        current_result = {
            "temperature_celsius": current.get("temperature_2m"),
            "feels_like_celsius": current.get("apparent_temperature"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "rain_mm": current.get("rain"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "weather_code": current.get("weather_code"),
            "observation_time": current.get("time"),
        }
        forecast_result = {
            "date": daily["time"][0],
            "maximum_temperature_celsius": daily["temperature_2m_max"][0],
            "minimum_temperature_celsius": daily["temperature_2m_min"][0],
            "rain_probability_percent": daily["precipitation_probability_max"][0],
            "expected_rainfall_mm": daily["precipitation_sum"][0],
            "weather_code": daily["weather_code"][0],
        }

        if intent == "current_weather":
            result = {"current_weather": current_result}
            selected_advisories = []
        elif intent == "weather_forecast":
            result = {"today_forecast": forecast_result}
            selected_advisories = []
        else:
            result = {"current_weather": current_result, "today_forecast": forecast_result}
            selected_advisories = advisories

        return format_weather_response(
            status="success",
            latitude=latitude,
            longitude=longitude,
            result=result,
            advisories=selected_advisories,
            message="Weather information retrieved successfully.",
        )
    except ValueError as error:
        return format_weather_response(status="invalid_input", latitude=latitude, longitude=longitude, message=str(error))
    except RuntimeError as error:
        return format_weather_response(status="error", latitude=latitude, longitude=longitude, message=str(error))
