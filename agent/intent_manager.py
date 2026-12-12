"""Intent and entity extraction supporting English, Telugu, and Tanglish queries."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from config.constants import CROP_ALIASES

KNOWN_LOCATIONS = {
    "guntur", "vijayawada", "tenali", "ongole", "hyderabad", "warangal",
    "khammam", "kurnool", "kakinada", "adilabad", "tirupati", "nellore",
    "గుంటూరు", "విజయవాడ", "తెనాలి", "వరంగల్", "హైదరాబాద్",
}

LOCATION_TRANSLATION = {
    "గుంటూరు": "Guntur",
    "విజయవాడ": "Vijayawada",
    "తెనాలి": "Tenali",
    "వరంగల్": "Warangal",
    "హైదరాబాద్": "Hyderabad",
}


@dataclass
class ExtractedIntent:
    intent: str
    suggested_tools: list[str] = field(default_factory=list)
    crop: Optional[str] = None
    quantity_kg: Optional[float] = None
    location: Optional[str] = None


def extract_crop(text: str) -> Optional[str]:
    lower = text.lower()
    # Check longest aliases first with word boundaries for ASCII so 'price' never matches 'rice'
    for alias, canonical in sorted(CROP_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True):
        if alias.isascii():
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                return canonical
        elif alias in text:
            return canonical
    return None


def extract_quantity_kg(text: str) -> Optional[float]:
    lower = text.lower()
    # Match quintals / tons / kg
    quintal_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:quintals?|qtl|క్వింటాళ్ల|క్వింటాల్)", lower)
    if quintal_match:
        return float(quintal_match.group(1)) * 100.0

    ton_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:tons?|tonnes?|టన్ను)", lower)
    if ton_match:
        return float(ton_match.group(1)) * 1000.0

    kg_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:kg|kgs|kilograms?|కిలోలు|కిలో)", lower)
    if kg_match:
        return float(kg_match.group(1))

    return None


def extract_location(text: str) -> Optional[str]:
    lower = text.lower()
    for loc in sorted(KNOWN_LOCATIONS, key=len, reverse=True):
        if loc.isascii():
            if re.search(rf"\b{re.escape(loc)}\b", lower):
                return LOCATION_TRANSLATION.get(loc, loc.title())
        elif loc in text:
            return LOCATION_TRANSLATION.get(loc, loc.title())
    return None


def analyze_intent(text: str) -> ExtractedIntent:
    """
    Identify farmer intent, entities, and recommended tool sequence.
    Used for telemetry, card formatting, and local fallback orchestration.
    """
    lower = text.lower()
    crop = extract_crop(text)
    quantity_kg = extract_quantity_kg(text)
    location = extract_location(text)

    mentions_weather = any(
        w in lower or w in text
        for w in ("weather", "rain", "varsham", "forecast", "temperature", "వాతావరణం", "వర్షం")
    )

    # Profit / Best mandi comparison
    profit_words = (
        "profit", "best mandi", "which mandi", "max", "maximum", "compare",
        "comparison", "transport", "sell", "labham", "లాభం", "ఎక్కడ అమ్మితే", "ఏ మండి",
    )
    if any(w in lower or w in text for w in profit_words):
        return ExtractedIntent(
            intent="best_mandi_profit",
            suggested_tools=["calculate_best_mandi", "get_mandi_prices"],
            crop=crop,
            quantity_kg=quantity_kg,
            location=location,
        )

    # Mandi price check (only when prices/rates/market are explicitly asked)
    price_words = ("price", "rate", "mandi", "dhara", "market", "ధర", "రేటు", "మండి")
    if any(w in lower or w in text for w in price_words):
        return ExtractedIntent(
            intent="mandi_prices",
            suggested_tools=["get_mandi_prices"],
            crop=crop,
            quantity_kg=quantity_kg,
            location=location,
        )

    # Weather only
    if mentions_weather:
        return ExtractedIntent(
            intent="weather",
            suggested_tools=["get_weather"],
            crop=crop,
            quantity_kg=quantity_kg,
            location=location,
        )

    # Government schemes
    scheme_words = (
        "scheme", "schemes", "gov", "government", "pm-kisan", "pm kisan", "kisan",
        "rythu", "bharosa", "subsidy", "insurance", "pmfby", "kusum", "loan", "kcc",
        "eligible", "eligibility", "pathakam", "పథకం", "రైతు భరోసా", "బీమా", "సబ్సిడీ",
    )
    if any(w in lower or w in text for w in scheme_words):
        return ExtractedIntent(
            intent="government_schemes",
            suggested_tools=["search_scheme"],
            crop=crop,
            quantity_kg=quantity_kg,
            location=location,
        )

    return ExtractedIntent(
        intent="general",
        suggested_tools=[],
        crop=crop,
        quantity_kg=quantity_kg,
        location=location,
    )
