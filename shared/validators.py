"""Input normalization and quantity validators shared across modules."""

from __future__ import annotations

from config.constants import CROP_ALIASES


def normalize_crop_name(crop: str) -> str:
    """Normalize English, Telugu, or Tanglish crop names to canonical English."""
    cleaned = crop.strip()
    if not cleaned:
        raise ValueError("Crop name cannot be empty.")
    lower = cleaned.lower()
    if lower in CROP_ALIASES:
        return CROP_ALIASES[lower]
    if cleaned in CROP_ALIASES:
        return CROP_ALIASES[cleaned]
    return cleaned.title()


def validate_quantity_kg(quantity_kg: float) -> float:
    """Validate crop quantity in kilograms."""
    if quantity_kg <= 0:
        raise ValueError("Quantity in kg must be greater than 0.")
    if quantity_kg > 1_000_000:
        raise ValueError("Quantity exceeds realistic single-shipment limit (1,000,000 kg).")
    return float(quantity_kg)
