"""
Canonical JSON / Pydantic input-output contracts for agricultural tools
and the Voice + AI Agent pipeline.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ==========================================
# 1. Mandi & Profit Contracts (Member 2)
# ==========================================


class MandiPriceItem(BaseModel):
    mandi_name: str
    district: str = ""
    state: str = ""
    variety: str = ""
    min_price: float = 0.0
    max_price: float = 0.0
    modal_price: float
    price_change: str = ""
    unit: str = "per quintal"
    arrival_date: str = ""


class MandiPricesResult(BaseModel):
    crop: str
    location: str
    currency: str = "INR"
    unit: str = "per quintal"
    prices: list[MandiPriceItem] = Field(default_factory=list)
    source: str = "live"


class MandiProfitComparisonItem(BaseModel):
    mandi_name: str
    district: str = ""
    state: str = ""
    arrival_date: str = ""
    price_change: str = ""
    distance_km: float
    travel_duration_min: float = 0.0
    distance_source: str = "osrm_live"
    vehicle_type: str = ""
    selling_price_per_quintal: float
    gross_revenue: float
    transport_cost: float
    estimated_net_profit: float


class BestMandiResult(BaseModel):
    crop: str
    quantity_kg: float
    farmer_location: str
    recommended_mandi: str
    distance_km: float = 0.0
    selling_price: float
    gross_revenue: float = 0.0
    transport_cost: float
    estimated_net_profit: float
    profit_gain_over_local: float = 0.0
    currency: str = "INR"
    unit: str = "per quintal"
    price_source: str = "live"
    local_reference_mandi: str = ""
    transport_breakdown: dict[str, Any] = Field(default_factory=dict)
    comparison: list[MandiProfitComparisonItem] = Field(default_factory=list)


# ==========================================
# 2. Weather Contracts (Member 2)
# ==========================================


class WeatherForecastDay(BaseModel):
    date: str
    condition: str
    temp_min_c: float
    temp_max_c: float
    rain_probability_pct: float = 0.0
    rainfall_mm: float = 0.0


class WeatherResult(BaseModel):
    location: str
    current_temp_c: float
    humidity_pct: float
    condition: str
    wind_speed_kmh: float = 0.0
    rain_expected: bool = False
    rainfall_mm_24h: float = 0.0
    forecast: list[WeatherForecastDay] = Field(default_factory=list)
    agricultural_alerts: list[str] = Field(default_factory=list)


# ==========================================
# 3. Government Schemes Contracts (Member 3)
# ==========================================


class SchemeItem(BaseModel):
    scheme_name: str
    summary: str
    benefit: str = ""
    eligibility: str = ""
    required_documents: list[str] = Field(default_factory=list)
    application_url: str = ""
    relevance_score: float = 0.0


class SchemeSearchResult(BaseModel):
    query: str
    schemes: list[SchemeItem] = Field(default_factory=list)
    answer_summary: str = ""
    is_eligible_hint: Optional[str] = None


# ==========================================
# 4. Agent & Voice Output Contract (Member 1)
# ==========================================


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    source: Literal["live", "demo_simulator"] = "live"
    duration_ms: float = 0.0
    success: bool = True
    error: Optional[str] = None


class AgentResponse(BaseModel):
    """Unified output carrying simultaneous text + voice + structured UI data."""

    session_id: str
    user_text: str
    detected_language: Literal["te", "en"] = "en"
    language_label: str = "English"
    language_confidence: float = 1.0
    intent: str = "general"
    interview_slot: Optional[str] = None

    # Simultaneous text display (always populated!)
    response_text: str
    response_text_telugu: Optional[str] = None
    response_text_english: Optional[str] = None

    # Voice synthesis output
    audio_file_path: Optional[str] = None
    audio_url: Optional[str] = None
    tts_voice: Optional[str] = None

    # Explainability & live tool transparency
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    structured_cards: list[dict[str, Any]] = Field(default_factory=list)
    safety_warnings: list[str] = Field(default_factory=list)
    llm_provider: str = "local_fallback"
    latency_ms: float = 0.0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
