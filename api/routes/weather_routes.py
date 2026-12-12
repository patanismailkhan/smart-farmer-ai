"""FastAPI endpoints for Teammates' Live Open-Meteo Weather & 7-Day Farm Advisories."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from tools.weather.weather_api import get_weather

router = APIRouter(prefix="/api/weather", tags=["Weather"])


@router.get("")
async def fetch_weather(location: str = "Guntur") -> dict:
    """Return current conditions, 7-day forecast, and agricultural advisories."""
    try:
        data = get_weather(location=location)
        return {"ok": True, "data": data}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
