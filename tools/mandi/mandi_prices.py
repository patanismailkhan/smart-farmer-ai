"""
Teammate Module (Member 2): Mandi Price Loader & Comparator from agricultural_engine.
Strictly uses teammates' processed `data/processed/ap_mandi_prices.csv` dataset.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from shared.validators import normalize_crop_name

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_FILE = DATA_DIR / "processed" / "ap_mandi_prices.csv"
ALL_INDIA_DATA_FILE = DATA_DIR / "processed" / "mandi_prices_cleaned.csv"
SAMPLE_DATA_FILE = DATA_DIR / "mandi_prices.csv"

REQUIRED_COLUMNS = [
    "market",
    "district",
    "state",
    "commodity",
    "variety",
    "arrival_date",
    "min_price",
    "max_price",
    "modal_price",
]

# Maps short conversational English/Telugu/Tanglish terms to exact dataset commodity names
COMMODITY_DATASET_ALIASES: dict[str, tuple[str, ...]] = {
    "paddy": ("Paddy(Common)", "Paddy(Fine/Superfine/Grade A)", "Rice"),
    "chilli": ("Dry Chillies", "Chili Red"),
    "tomato": ("Tomato",),
    "onion": ("Onion",),
    "maize": ("Maize",),
    "cotton": ("Cotton",),
    "groundnut": ("Groundnut", "Ground Nut Seed"),
    "turmeric": ("Turmeric",),
    "banana": ("Banana",),
    "mango": ("Mango",),
    "lemon": ("Lemon", "Lime"),
    "jaggery": ("Gur(Jaggery)",),
}


def _clean_dataframe(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Mandi data file not found: {file_path}")

    df = pd.read_csv(file_path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    columns = REQUIRED_COLUMNS.copy()
    if "grade" in df.columns:
        columns.append("grade")
    df = df[columns].copy()

    text_columns = ["market", "district", "state", "commodity", "variety"]
    if "grade" in df.columns:
        text_columns.append("grade")

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip().replace("", pd.NA)

    price_columns = ["min_price", "max_price", "modal_price"]
    for column in price_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["arrival_date"] = pd.to_datetime(df["arrival_date"], errors="coerce")
    df = df.dropna(subset=text_columns + price_columns + ["arrival_date"])
    df = df[
        (df["min_price"] >= 0)
        & (df["max_price"] >= df["min_price"])
        & (df["modal_price"] >= df["min_price"])
        & (df["modal_price"] <= df["max_price"])
    ]
    return df.reset_index(drop=True)


@lru_cache(maxsize=4)
def _cached_load(file_path_str: str) -> pd.DataFrame:
    return _clean_dataframe(Path(file_path_str))


def load_mandi_prices(file_path=DATA_FILE) -> pd.DataFrame:
    """Load and validate processed mandi price records (teammate schema)."""
    return _cached_load(str(Path(file_path).resolve())).copy()


def _match_commodity(df: pd.DataFrame, commodity: str) -> pd.DataFrame:
    raw = commodity.strip()
    exact = df[df["commodity"].str.casefold() == raw.casefold()]
    if not exact.empty:
        return exact

    canonical = normalize_crop_name(raw)
    candidates = list(COMMODITY_DATASET_ALIASES.get(canonical.lower(), (canonical,)))
    if raw not in candidates:
        candidates.append(raw)

    for cand in candidates:
        hit = df[df["commodity"].str.casefold() == cand.casefold()]
        if not hit.empty:
            return hit

    return df[df["commodity"].str.contains(canonical, case=False, na=False, regex=False)]


def get_prices_by_crop(
    commodity: str,
    district: str | None = None,
    state: str | None = "Andhra Pradesh",
) -> pd.DataFrame:
    """Exact teammate `get_prices_by_crop` backed by uploaded `ap_mandi_prices.csv`."""
    if not isinstance(commodity, str) or not commodity.strip():
        raise ValueError("Please provide a valid commodity name.")

    df = load_mandi_prices(DATA_FILE)
    filtered = _match_commodity(df, commodity)
    if state and not filtered.empty:
        state_sub = filtered[filtered["state"].str.casefold() == state.strip().casefold()]
        if not state_sub.empty:
            filtered = state_sub

    if district and not filtered.empty:
        filtered = filtered[filtered["district"].str.casefold() == district.strip().casefold()]

    # Only fall back to all-India CSV if the crop does not exist anywhere in ap_mandi_prices.csv
    if filtered.empty and not district and ALL_INDIA_DATA_FILE.exists():
        all_df = load_mandi_prices(ALL_INDIA_DATA_FILE)
        all_hits = _match_commodity(all_df, commodity)
        if not all_hits.empty:
            nearby = all_hits[all_hits["state"].isin(["Telangana", "Karnataka", "Tamil Nadu"])]
            filtered = nearby if not nearby.empty else all_hits

    return filtered.reset_index(drop=True)


def get_available_crops() -> list[str]:
    """Return exact available commodity categories from teammates' `ap_mandi_prices.csv`."""
    df = load_mandi_prices(DATA_FILE)
    return sorted(df["commodity"].dropna().unique().tolist())


def get_available_markets(commodity: str, district: str | None = None) -> list[str]:
    df = get_prices_by_crop(commodity, district=district)
    return sorted(df["market"].dropna().unique().tolist())


def get_mandi_prices(crop: str, location: str = "Guntur") -> dict[str, Any]:
    """
    Contract adapter for `agent.tool_registry` (`shared.schemas.MandiPricesResult`)
    backed directly by teammates' `compare_mandi_prices`.
    """
    from tools.mandi.mandi_comparison import compare_mandi_prices

    canonical_crop = normalize_crop_name(crop)
    clean_location = (location or "Guntur").strip().title()

    comp = compare_mandi_prices(commodity=canonical_crop, district=None, limit=12)
    records = comp.get("records") or []

    prices = [
        {
            "mandi_name": str(r["market"]),
            "district": str(r["district"]),
            "state": str(r.get("state", "Andhra Pradesh")),
            "variety": str(r.get("variety", "")),
            "min_price": float(r["min_price"]),
            "max_price": float(r["max_price"]),
            "modal_price": float(r["modal_price"]),
            "price_change": "",
            "unit": "per quintal",
            "arrival_date": str(r.get("arrival_date", "")),
        }
        for r in records
    ]

    return {
        "crop": canonical_crop,
        "location": clean_location,
        "currency": "INR",
        "unit": "per quintal",
        "prices": prices,
        "source": "teammate_agmarknet_dataset",
    }
