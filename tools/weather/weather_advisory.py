"""Teammate Module (Member 2): Agricultural Weather Advisory Rules from agricultural_engine."""

from __future__ import annotations


def generate_weather_advisory(weather: dict) -> list[dict[str, str]]:
    current = weather["current"]
    daily = weather["daily"]

    humidity = current.get("relative_humidity_2m")
    wind_speed = current.get("wind_speed_10m")

    max_temperature = daily["temperature_2m_max"][0]
    rain_probability = daily["precipitation_probability_max"][0]
    expected_rainfall = daily["precipitation_sum"][0]

    advisories: list[dict[str, str]] = []

    def add_advisory(category: str, severity: str, message: str) -> None:
        advisories.append({"category": category, "severity": severity, "message": message})

    if rain_probability is not None and expected_rainfall is not None:
        if rain_probability >= 80 or expected_rainfall >= 15:
            add_advisory(
                "rain",
                "high",
                "High possibility of rain. Protect harvested crops and move produce to covered storage.",
            )
        elif rain_probability >= 60 or expected_rainfall >= 5:
            add_advisory(
                "rain",
                "medium",
                "Rain is possible. Avoid drying harvested crops in open areas.",
            )
        elif rain_probability >= 30:
            add_advisory(
                "rain",
                "low",
                "Monitor rainfall forecasts before outdoor agricultural activities.",
            )

    if max_temperature is not None and max_temperature >= 35:
        add_advisory(
            "high_temperature",
            "high",
            "High temperatures expected. Protect harvested produce from direct sunlight.",
        )

    if humidity is not None and humidity >= 85:
        add_advisory(
            "humidity",
            "medium",
            "High humidity. Keep stored grains dry and monitor for moisture and spoilage.",
        )

    if wind_speed is not None and wind_speed >= 30:
        add_advisory(
            "wind",
            "medium",
            "Strong winds detected. Secure drying produce and lightweight coverings.",
        )

    if not advisories:
        add_advisory(
            "general",
            "normal",
            "No major weather-related precautions identified by the basic advisory rules.",
        )

    return advisories
