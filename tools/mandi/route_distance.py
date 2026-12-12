"""
Teammate Module (Member 2): Route Distance Calculator.
Uses Google Routes API (`GOOGLE_MAPS_API_KEY`) as authored in
agricultural_engine/mandi/route_distance.py, with automatic free OSRM
and Haversine road-factor fallbacks when a Google Maps key is absent or unavailable.
"""

from __future__ import annotations

import math
import os
import requests

from config.settings import get_settings
from tools.mandi.mandi_locations import haversine_km, resolve_location_coordinates

get_settings()

ROUTES_API_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
INDIA_ROAD_WINDING_FACTOR = 1.26

_ORIG_REQUESTS_GET = requests.get
_ORIG_REQUESTS_POST = requests.post
_ROUTES_HTTP = requests.Session()


def _http_get(url: str, **kwargs):
    fn = _ROUTES_HTTP.get if requests.get is _ORIG_REQUESTS_GET else requests.get
    return fn(url, **kwargs)


def _http_post(url: str, **kwargs):
    fn = _ROUTES_HTTP.post if requests.post is _ORIG_REQUESTS_POST else requests.post
    return fn(url, **kwargs)


def validate_coordinates(latitude, longitude):
    if not isinstance(latitude, (int, float)) or isinstance(latitude, bool):
        raise ValueError("Latitude must be numeric.")
    if not isinstance(longitude, (int, float)) or isinstance(longitude, bool):
        raise ValueError("Longitude must be numeric.")
    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise ValueError("Coordinates must be finite numbers.")
    if not -90 <= latitude <= 90:
        raise ValueError("Invalid latitude.")
    if not -180 <= longitude <= 180:
        raise ValueError("Invalid longitude.")


def build_waypoint(latitude=None, longitude=None, address=None):
    if address:
        if not isinstance(address, str) or not address.strip():
            raise ValueError("Address must be a non-empty string.")
        return {"address": address.strip()}

    if latitude is None or longitude is None:
        raise ValueError("Provide either an address or both latitude and longitude.")

    validate_coordinates(latitude, longitude)
    return {"location": {"latLng": {"latitude": latitude, "longitude": longitude}}}


def _osrm_or_haversine_route(
    origin_latitude: float,
    origin_longitude: float,
    destination_latitude: float | None = None,
    destination_longitude: float | None = None,
    destination_address: str | None = None,
) -> dict:
    if destination_latitude is None or destination_longitude is None:
        destination_latitude, destination_longitude = resolve_location_coordinates(
            destination_address or "Guntur"
        )

    straight_km = haversine_km(
        origin_latitude, origin_longitude, destination_latitude, destination_longitude
    )
    if straight_km < 1.5:
        return {
            "status": "success",
            "distance_km": 6.5,
            "duration_minutes": 16.0,
            "distance_meters": 6500,
            "travel_mode": "DRIVE",
            "source": "Local Market Estimate",
            "origin_type": "coordinates",
            "destination_type": "address" if destination_address else "coordinates",
            "destination_address_partial_match": False,
            "destination_place_id": None,
        }

    try:
        url = (
            f"https://router.project-osrm.org/route/v1/driving/"
            f"{origin_longitude},{origin_latitude};{destination_longitude},{destination_latitude}"
        )
        resp = _http_get(url, params={"overview": "false"}, timeout=2.2)
        if resp.status_code == 200:
            routes = resp.json().get("routes") or []
            if routes:
                meters = float(routes[0]["distance"])
                seconds = float(routes[0]["duration"])
                return {
                    "status": "success",
                    "distance_km": round(max(4.0, meters / 1000.0), 2),
                    "duration_minutes": round(max(10.0, seconds / 60.0), 2),
                    "distance_meters": int(meters),
                    "travel_mode": "DRIVE",
                    "source": "OSRM Road Routing",
                    "origin_type": "coordinates",
                    "destination_type": "address" if destination_address else "coordinates",
                    "destination_address_partial_match": False,
                    "destination_place_id": None,
                }
    except Exception:
        pass

    road_km = round(max(5.0, straight_km * INDIA_ROAD_WINDING_FACTOR), 2)
    est_min = round((road_km / 42.0) * 60.0, 2)
    return {
        "status": "success",
        "distance_km": road_km,
        "duration_minutes": est_min,
        "distance_meters": int(road_km * 1000),
        "travel_mode": "DRIVE",
        "source": "Haversine Road Factor",
        "origin_type": "coordinates",
        "destination_type": "address" if destination_address else "coordinates",
        "destination_address_partial_match": False,
        "destination_place_id": None,
    }


def get_route_distance(
    origin_latitude=None,
    origin_longitude=None,
    destination_latitude=None,
    destination_longitude=None,
    *,
    origin_address=None,
    destination_address=None,
):
    """
    Get driving distance using Google Routes API when GOOGLE_MAPS_API_KEY is available,
    falling back seamlessly to OSRM / Haversine road estimation when unconfigured or offline.
    """
    api_key = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()

    if not api_key:
        if origin_latitude is None or origin_longitude is None:
            origin_latitude, origin_longitude = resolve_location_coordinates(
                origin_address or "Guntur"
            )
        return _osrm_or_haversine_route(
            origin_latitude=origin_latitude,
            origin_longitude=origin_longitude,
            destination_latitude=destination_latitude,
            destination_longitude=destination_longitude,
            destination_address=destination_address,
        )

    origin = build_waypoint(
        latitude=origin_latitude,
        longitude=origin_longitude,
        address=origin_address,
    )
    destination = build_waypoint(
        latitude=destination_latitude,
        longitude=destination_longitude,
        address=destination_address,
    )
    origin_type = "address" if origin_address else "coordinates"
    destination_type = "address" if destination_address else "coordinates"

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": (
            "routes.distanceMeters,routes.duration,"
            "geocodingResults.destination.partialMatch,"
            "geocodingResults.destination.placeId"
        ),
    }
    payload = {
        "origin": origin,
        "destination": destination,
        "travelMode": "DRIVE",
        "routingPreference": "TRAFFIC_UNAWARE",
        "units": "METRIC",
    }

    try:
        response = _http_post(ROUTES_API_URL, headers=headers, json=payload, timeout=5.0)
        if response.ok:
            data = response.json()
            routes = data.get("routes", [])
            if routes:
                route = routes[0]
                distance_meters = route["distanceMeters"]
                duration_seconds = float(route["duration"].removesuffix("s"))
                geocoding = data.get("geocodingResults", {})
                dest_geo = geocoding.get("destination", {})
                return {
                    "status": "success",
                    "distance_km": round(distance_meters / 1000, 2),
                    "duration_minutes": round(duration_seconds / 60, 2),
                    "distance_meters": distance_meters,
                    "travel_mode": "DRIVE",
                    "source": "Google Routes API",
                    "origin_type": origin_type,
                    "destination_type": destination_type,
                    "destination_address_partial_match": (
                        dest_geo.get("partialMatch") if destination_type == "address" else None
                    ),
                    "destination_place_id": dest_geo.get("placeId"),
                }
    except requests.exceptions.RequestException:
        pass

    if origin_latitude is None or origin_longitude is None:
        origin_latitude, origin_longitude = resolve_location_coordinates(
            origin_address or "Guntur"
        )
    return _osrm_or_haversine_route(
        origin_latitude=origin_latitude,
        origin_longitude=origin_longitude,
        destination_latitude=destination_latitude,
        destination_longitude=destination_longitude,
        destination_address=destination_address,
    )
