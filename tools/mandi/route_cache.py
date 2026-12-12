"""
Teammate Module (Member 2): SQLite Route Distance Cache.
Reads & updates `data/processed/routes_cache.sqlite3` from agricultural_engine.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from tools.mandi.route_distance import get_route_distance

_CACHE_LOCK = threading.RLock()

CACHE_FILE = (
    Path(__file__).resolve().parent
    / "data"
    / "processed"
    / "routes_cache.sqlite3"
)

CACHE_TTL_SECONDS = 24 * 60 * 60


def initialize_cache():
    with _CACHE_LOCK:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(CACHE_FILE, timeout=15.0) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS route_cache (
                    cache_key TEXT PRIMARY KEY,
                    route_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )


def make_cache_key(route_arguments: dict) -> str:
    return json.dumps(route_arguments, sort_keys=True, separators=(",", ":"))


def get_cached_route(**route_arguments):
    initialize_cache()
    cache_key = make_cache_key(route_arguments)
    current_time = time.time()

    with _CACHE_LOCK:
        with sqlite3.connect(CACHE_FILE, timeout=15.0) as connection:
            row = connection.execute(
                """
                SELECT route_json, created_at
                FROM route_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()

            if row:
                route_json, created_at = row
                if current_time - created_at <= CACHE_TTL_SECONDS:
                    return json.loads(route_json)
                connection.execute("DELETE FROM route_cache WHERE cache_key = ?", (cache_key,))

    route = get_route_distance(**route_arguments)
    # Persist live road routes (Google / OSRM), never temporary offline/local fallbacks
    if route.get("status") == "success" and route.get("source") in ("Google Routes API", "OSRM Road Routing"):
        with _CACHE_LOCK:
            with sqlite3.connect(CACHE_FILE, timeout=15.0) as connection:
                connection.execute(
                    """
                    INSERT OR REPLACE INTO route_cache
                    (cache_key, route_json, created_at)
                    VALUES (?, ?, ?)
                    """,
                    (cache_key, json.dumps(route), current_time),
                )
    return route
