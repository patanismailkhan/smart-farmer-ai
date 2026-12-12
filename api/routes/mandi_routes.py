"""FastAPI endpoints for Teammates' Uploaded Mandi Price & Profit Engine."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from tools.mandi.mandi_locations import CITY_CENTROIDS, MANDI_LOCATIONS
from tools.mandi.mandi_prices import get_available_crops, get_mandi_prices
from tools.mandi.profit_calculator import calculate_best_mandi

router = APIRouter(prefix="/api/mandi", tags=["Mandi Prices & Profit"])


class BestMandiRequest(BaseModel):
    crop: str = Field(..., min_length=1)
    quantity_kg: float = Field(..., gt=0)
    farmer_location: str = Field(default="Guntur", min_length=1)
    cost_per_km: Optional[float] = Field(default=None, ge=0)
    round_trip: bool = False
    loading_cost: Optional[float] = Field(default=None, ge=0)
    unloading_cost: Optional[float] = Field(default=None, ge=0)
    labour_cost: Optional[float] = Field(default=None, ge=0)
    weighing_cost: Optional[float] = Field(default=None, ge=0)
    other_cost: Optional[float] = Field(default=None, ge=0)


@router.get("/locations")
async def list_supported_mandis() -> dict:
    """List verified teammate mandi locations + farmer hub cities."""
    seen: set[str] = set()
    hubs = []
    for item in MANDI_LOCATIONS.values():
        key = item["market"].lower()
        if key in seen:
            continue
        seen.add(key)
        hubs.append(
            {
                "name": item["market"],
                "city": item["market"],
                "district": item["district"],
                "state": "Andhra Pradesh",
                "lat": item["latitude"],
                "lon": item["longitude"],
            }
        )
    for city, dist, st, lat, lon in CITY_CENTROIDS.values():
        if city.lower() in seen:
            continue
        seen.add(city.lower())
        hubs.append(
            {
                "name": city,
                "city": city,
                "district": dist,
                "state": st,
                "lat": lat,
                "lon": lon,
            }
        )
    return {"ok": True, "count": len(hubs), "locations": hubs}


@router.get("/crops")
async def list_available_commodities() -> dict:
    """Return available crop & vegetable commodities from the uploaded mandi dataset."""
    try:
        crops = get_available_crops()
        return {"ok": True, "count": len(crops), "crops": crops}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/prices")
async def live_mandi_prices(
    crop: str,
    location: str = "Guntur",
) -> dict:
    """Fetch crop prices across mandis using teammates' uploaded Agmarknet dataset."""
    try:
        data = get_mandi_prices(crop=crop, location=location)
        return {"ok": True, "data": data}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/best")
async def best_profit_mandi(payload: BestMandiRequest) -> dict:
    """Run teammates' uploaded profit, transport & route optimizer across mandis."""
    try:
        data = calculate_best_mandi(
            crop=payload.crop,
            quantity_kg=payload.quantity_kg,
            farmer_location=payload.farmer_location,
            cost_per_km=payload.cost_per_km,
            round_trip=payload.round_trip,
            loading_cost=payload.loading_cost,
            unloading_cost=payload.unloading_cost,
            labour_cost=payload.labour_cost,
            weighing_cost=payload.weighing_cost,
            other_cost=payload.other_cost,
        )
        return {"ok": True, "data": data}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
