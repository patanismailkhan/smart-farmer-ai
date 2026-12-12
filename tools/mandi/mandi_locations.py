"""
Teammate Module (Member 2): Mandi Location Lookup & City Coordinate Resolver.
Reads `data/processed/mandi_locations_prototype.csv` from the uploaded
agricultural_engine package and resolves any farmer starting city (Location A).
"""

from __future__ import annotations

import csv
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

import requests

LOCATION_FILE = (
    Path(__file__).resolve().parent
    / "data"
    / "processed"
    / "mandi_locations_prototype.csv"
)

# Built-in fallback city/district centroids for instant offline Farmer Location A resolution
CITY_CENTROIDS: dict[str, tuple[str, str, str, float, float]] = {
    "guntur": ("Guntur", "Guntur", "Andhra Pradesh", 16.3067, 80.4365),
    "tenali": ("Tenali", "Guntur", "Andhra Pradesh", 16.2428, 80.6400),
    "bapatla": ("Bapatla", "Bapatla", "Andhra Pradesh", 15.9044, 80.4675),
    "chilakaluripet": ("Chilakaluripet", "Palnadu", "Andhra Pradesh", 16.0892, 80.1672),
    "narasaraopet": ("Narasaraopet", "Palnadu", "Andhra Pradesh", 16.2350, 80.0490),
    "duggirala": ("Duggirala", "Guntur", "Andhra Pradesh", 16.3228, 80.6258),
    "vijayawada": ("Vijayawada", "NTR", "Andhra Pradesh", 16.5062, 80.6480),
    "gudivada": ("Gudivada", "Krishna", "Andhra Pradesh", 16.4355, 80.9953),
    "ongole": ("Ongole", "Prakasam", "Andhra Pradesh", 15.5057, 80.0499),
    "nellore": ("Nellore", "SPSR Nellore", "Andhra Pradesh", 14.4426, 79.9865),
    "kurnool": ("Kurnool", "Kurnool", "Andhra Pradesh", 15.8281, 78.0373),
    "adoni": ("Adoni", "Kurnool", "Andhra Pradesh", 15.6279, 77.2750),
    "nandyal": ("Nandyal", "Nandyal", "Andhra Pradesh", 15.4777, 78.4836),
    "tirupati": ("Tirupati", "Tirupati", "Andhra Pradesh", 13.6288, 79.4192),
    "chittoor": ("Chittoor", "Chittoor", "Andhra Pradesh", 13.2172, 79.1003),
    "chittor": ("Chittoor", "Chittoor", "Andhra Pradesh", 13.2172, 79.1003),
    "madanapalle": ("Madanapalle", "Annamayya", "Andhra Pradesh", 13.5503, 78.5029),
    "madanapalli": ("Madanapalle", "Annamayya", "Andhra Pradesh", 13.5503, 78.5029),
    "annamayya": ("Rayachoti", "Annamayya", "Andhra Pradesh", 14.0580, 78.7510),
    "rayachoti": ("Rayachoti", "Annamayya", "Andhra Pradesh", 14.0580, 78.7510),
    "punganur": ("Punganur", "Annamayya", "Andhra Pradesh", 13.3676, 78.5731),
    "b.kothakota": ("B.Kothakota", "Annamayya", "Andhra Pradesh", 13.6580, 78.2910),
    "valmikipuram": ("Valmikipuram", "Annamayya", "Andhra Pradesh", 13.6660, 78.6660),
    "kalikiri": ("Kalikiri", "Annamayya", "Andhra Pradesh", 13.6410, 78.8030),
    "mulakalacheruvu": ("Mulakalacheruvu", "Annamayya", "Andhra Pradesh", 13.8065, 78.2683),
    "palamaner": ("Palamaner", "Chittoor", "Andhra Pradesh", 13.2000, 78.7500),
    "palnadu": ("Narasaraopet", "Palnadu", "Andhra Pradesh", 16.2350, 80.0490),
    "ntr": ("Vijayawada", "NTR", "Andhra Pradesh", 16.5062, 80.6480),
    "prakasam": ("Ongole", "Prakasam", "Andhra Pradesh", 15.5057, 80.0499),
    "spsr nellore": ("Nellore", "SPSR Nellore", "Andhra Pradesh", 14.4426, 79.9865),
    "ysr kadapa": ("Kadapa", "YSR", "Andhra Pradesh", 14.4673, 78.8242),
    "ysr": ("Kadapa", "YSR", "Andhra Pradesh", 14.4673, 78.8242),
    "srikakulam": ("Srikakulam", "Srikakulam", "Andhra Pradesh", 18.2949, 83.8938),
    "vizianagaram": ("Vizianagaram", "Vizianagaram", "Andhra Pradesh", 18.1067, 83.3956),
    "east godavari": ("Rajahmundry", "East Godavari", "Andhra Pradesh", 17.0005, 81.8040),
    "west godavari": ("Bhimavaram", "West Godavari", "Andhra Pradesh", 16.5449, 81.5212),
    "krishna": ("Gudivada", "Krishna", "Andhra Pradesh", 16.4355, 80.9953),
    "anantapur": ("Anantapur", "Anantapur", "Andhra Pradesh", 14.6819, 77.6006),
    "sri sathya sai": ("Puttaparthi", "Sri Sathya Sai", "Andhra Pradesh", 14.1650, 77.8117),
    "kadapa": ("Kadapa", "YSR", "Andhra Pradesh", 14.4673, 78.8242),
    "cuddapah": ("Kadapa", "YSR", "Andhra Pradesh", 14.4673, 78.8242),
    "rajahmundry": ("Rajahmundry", "East Godavari", "Andhra Pradesh", 17.0005, 81.8040),
    "kakinada": ("Kakinada", "Kakinada", "Andhra Pradesh", 16.9891, 82.2475),
    "eluru": ("Eluru", "Eluru", "Andhra Pradesh", 16.7107, 81.0952),
    "visakhapatnam": ("Visakhapatnam", "Visakhapatnam", "Andhra Pradesh", 17.6868, 83.2185),
    "anakapalli": ("Anakapalli", "Anakapally", "Andhra Pradesh", 17.6913, 83.0039),
    "hyderabad": ("Hyderabad", "Hyderabad", "Telangana", 17.3850, 78.4867),
    "warangal": ("Warangal", "Warangal", "Telangana", 17.9689, 79.5941),
    "khammam": ("Khammam", "Khammam", "Telangana", 17.2473, 80.1514),
    "karimnagar": ("Karimnagar", "Karimnagar", "Telangana", 18.4386, 79.1288),
    "nizamabad": ("Nizamabad", "Nizamabad", "Telangana", 18.6725, 78.0941),
    "bengaluru": ("Bengaluru", "Bengaluru Urban", "Karnataka", 12.9716, 77.5946),
    "chennai": ("Chennai", "Chennai", "Tamil Nadu", 13.0827, 80.2707),
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


def normalize_market_name(name: str) -> str:
    return " ".join((name or "").strip().lower().split())


def load_mandi_locations() -> dict[str, dict]:
    locations: dict[str, dict] = {}
    if not LOCATION_FILE.exists():
        return locations

    with open(LOCATION_FILE, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            try:
                market = row["market"].strip()
                locations[normalize_market_name(market)] = {
                    "market": market,
                    "district": row["district"],
                    "latitude": float(row["latitude"]),
                    "longitude": float(row["longitude"]),
                    "location_type": row["location_type"],
                    "settlement_type": row["settlement_type"],
                    "display_name": row["display_name"],
                    "verification_status": row["verification_status"],
                }
            except (ValueError, KeyError, TypeError):
                continue
    return locations


MANDI_LOCATIONS = load_mandi_locations()


def get_mandi_location(market_name: str) -> Optional[dict]:
    key = normalize_market_name(market_name)
    if key in MANDI_LOCATIONS:
        return MANDI_LOCATIONS[key]
    for suffix in (" apmc", " mandi", " market", " rbz"):
        if f"{key}{suffix}" in MANDI_LOCATIONS:
            return MANDI_LOCATIONS[f"{key}{suffix}"]
    return None


def get_missing_mandi_locations(market_names: list[str]) -> list[str]:
    return [market for market in market_names if get_mandi_location(market) is None]


@lru_cache(maxsize=256)
def resolve_location_details(location: str, district_hint: str = "") -> dict:
    """Resolve coordinates and administrative names for any farmer city or mandi."""
    raw = (location or "").strip()
    csv_hit = get_mandi_location(raw)
    if csv_hit:
        return {
            "city": csv_hit["market"],
            "district": csv_hit["district"],
            "state": "Andhra Pradesh",
            "lat": csv_hit["latitude"],
            "lon": csv_hit["longitude"],
            "location_type": csv_hit.get("location_type", "csv_geocoded"),
        }

    cleaned = re.sub(r"\([^)]*\)", "", raw).split(",")[0].strip().lower()
    cleaned_base = re.sub(r"\b(apmc|mandi|market|sub yard|sub-yard|amc|h/q angallu|yard|rbz)\b", "", cleaned).strip()

    comma_parts = [p.strip().lower() for p in re.sub(r"\([^)]*\)", "", raw).split(",") if p.strip()]
    search_tokens = [cleaned, cleaned_base, (district_hint or "").strip().lower(), *comma_parts]

    for key in search_tokens:
        if key and key in CITY_CENTROIDS:
            city, dist, st, lat, lon = CITY_CENTROIDS[key]
            return {
                "city": city,
                "district": dist,
                "state": st,
                "lat": lat,
                "lon": lon,
                "location_type": "city_centroid",
            }

    for token in (cleaned_base, raw.lower(), (district_hint or "").lower()):
        for key, val in CITY_CENTROIDS.items():
            if token and key in token:
                city, dist, st, lat, lon = val
                return {
                    "city": city,
                    "district": dist,
                    "state": st,
                    "lat": lat,
                    "lon": lon,
                    "location_type": "city_centroid",
                }

    for candidate in (raw, district_hint):
        if not candidate:
            continue
        try:
            resp = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": candidate, "count": 5, "language": "en", "format": "json"},
                timeout=3.0,
            )
            if resp.status_code == 200:
                results = resp.json().get("results") or []
                in_hits = [r for r in results if r.get("country_code") == "IN"]
                pick = in_hits[0] if in_hits else (results[0] if results else None)
                if pick:
                    return {
                        "city": str(pick.get("name", candidate)),
                        "district": str(pick.get("admin2") or pick.get("name") or candidate),
                        "state": str(pick.get("admin1") or "Andhra Pradesh"),
                        "lat": float(pick["latitude"]),
                        "lon": float(pick["longitude"]),
                        "location_type": "open_meteo_geocoding",
                    }
        except Exception:
            pass

    return {
        "city": raw or "Guntur",
        "district": district_hint or "Guntur",
        "state": "Andhra Pradesh",
        "lat": 16.3067,
        "lon": 80.4365,
        "location_type": "default_fallback",
    }


def resolve_location_coordinates(location: str, district_hint: str = "") -> tuple[float, float]:
    info = resolve_location_details(location, district_hint)
    return float(info["lat"]), float(info["lon"])
