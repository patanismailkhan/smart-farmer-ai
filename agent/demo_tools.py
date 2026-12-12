"""
Member 1 Integration Simulator (Demo Fallback Only).

Used ONLY when ALLOW_DEMO_FALLBACK=true and a Member 2 / Member 3 tool stub
still raises NotImplementedError. Once Member 2 and Member 3 push their real
implementations into tools/, tool_registry.py automatically invokes their live code.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from shared.validators import normalize_crop_name, validate_quantity_kg

# Simulated realistic mandi dataset (prices in INR per quintal = 100 kg)
_MANDI_PRICE_DB: dict[str, dict[str, dict[str, Any]]] = {
    "Tomato": {
        "Guntur": {"min": 2000, "max": 2400, "modal": 2200, "district": "Guntur", "km": 8},
        "Tenali": {"min": 2150, "max": 2550, "modal": 2350, "district": "Guntur", "km": 26},
        "Vijayawada": {"min": 2400, "max": 2900, "modal": 2680, "district": "NTR", "km": 38},
        "Ongole": {"min": 2250, "max": 2650, "modal": 2450, "district": "Prakasam", "km": 108},
        "Hyderabad": {"min": 2650, "max": 3100, "modal": 2880, "district": "Hyderabad", "km": 270},
    },
    "Paddy": {
        "Guntur": {"min": 2180, "max": 2340, "modal": 2260, "district": "Guntur", "km": 10},
        "Tenali": {"min": 2220, "max": 2420, "modal": 2340, "district": "Guntur", "km": 25},
        "Vijayawada": {"min": 2280, "max": 2480, "modal": 2390, "district": "NTR", "km": 38},
        "Kakinada": {"min": 2320, "max": 2540, "modal": 2450, "district": "Kakinada", "km": 210},
    },
    "Chilli": {
        "Guntur": {"min": 14500, "max": 17200, "modal": 16100, "district": "Guntur", "km": 10},
        "Tenali": {"min": 14100, "max": 16400, "modal": 15400, "district": "Guntur", "km": 26},
        "Warangal": {"min": 14800, "max": 17500, "modal": 16450, "district": "Warangal", "km": 235},
        "Khammam": {"min": 14400, "max": 16900, "modal": 15800, "district": "Khammam", "km": 140},
    },
    "Cotton": {
        "Guntur": {"min": 6800, "max": 7400, "modal": 7150, "district": "Guntur", "km": 10},
        "Warangal": {"min": 7000, "max": 7650, "modal": 7380, "district": "Warangal", "km": 235},
        "Adilabad": {"min": 7100, "max": 7800, "modal": 7520, "district": "Adilabad", "km": 460},
        "Kurnool": {"min": 6900, "max": 7500, "modal": 7250, "district": "Kurnool", "km": 290},
    },
    "Onion": {
        "Guntur": {"min": 2100, "max": 2500, "modal": 2320, "district": "Guntur", "km": 10},
        "Vijayawada": {"min": 2300, "max": 2750, "modal": 2540, "district": "NTR", "km": 38},
        "Kurnool": {"min": 2050, "max": 2450, "modal": 2250, "district": "Kurnool", "km": 290},
    },
}


def sim_get_mandi_prices(crop: str, location: str = "Guntur") -> dict[str, Any]:
    canonical_crop = normalize_crop_name(crop)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    mandi_map = _MANDI_PRICE_DB.get(canonical_crop)

    if not mandi_map:
        # Generic reasonable fallback for unlisted crops
        mandi_map = {
            location.title(): {"min": 2400, "max": 2800, "modal": 2600, "district": location.title(), "km": 12},
            "Vijayawada": {"min": 2550, "max": 2950, "modal": 2780, "district": "NTR", "km": 40},
            "Tenali": {"min": 2450, "max": 2850, "modal": 2650, "district": "Guntur", "km": 28},
        }

    prices = [
        {
            "mandi_name": f"{name} Mandi",
            "district": info["district"],
            "min_price": float(info["min"]),
            "max_price": float(info["max"]),
            "modal_price": float(info["modal"]),
            "unit": "per quintal",
            "arrival_date": today,
        }
        for name, info in mandi_map.items()
    ]
    prices.sort(key=lambda p: p["modal_price"], reverse=True)

    return {
        "crop": canonical_crop,
        "location": location.title(),
        "currency": "INR",
        "unit": "per quintal",
        "prices": prices,
        "source": "demo_simulator",
    }


def sim_calculate_best_mandi(
    crop: str,
    quantity_kg: float = 500.0,
    farmer_location: str = "Guntur",
) -> dict[str, Any]:
    canonical_crop = normalize_crop_name(crop)
    qty_kg = validate_quantity_kg(quantity_kg)
    quintals = qty_kg / 100.0

    mandi_map = _MANDI_PRICE_DB.get(canonical_crop, _MANDI_PRICE_DB["Tomato"])
    comparisons: list[dict[str, Any]] = []

    for mandi_name, info in mandi_map.items():
        # Adjust distance slightly if farmer_location matches mandi
        base_km = float(info["km"])
        distance_km = 6.0 if mandi_name.lower() == farmer_location.strip().lower() else base_km
        price_per_q = float(info["modal"])
        gross_revenue = round(price_per_q * quintals, 2)
        # Transport formula: base loading ₹250 + ₹18/km scaled for load
        load_factor = max(1.0, quintals / 10.0)
        transport_cost = round((250.0 + distance_km * 18.0) * load_factor, 2)
        net_profit = round(gross_revenue - transport_cost, 2)

        comparisons.append(
            {
                "mandi_name": f"{mandi_name} Mandi",
                "distance_km": distance_km,
                "selling_price_per_quintal": price_per_q,
                "gross_revenue": gross_revenue,
                "transport_cost": transport_cost,
                "estimated_net_profit": net_profit,
            }
        )

    comparisons.sort(key=lambda c: c["estimated_net_profit"], reverse=True)
    best = comparisons[0]
    local_net = comparisons[-1]["estimated_net_profit"]

    return {
        "crop": canonical_crop,
        "quantity_kg": qty_kg,
        "farmer_location": farmer_location.title(),
        "recommended_mandi": best["mandi_name"],
        "distance_km": best["distance_km"],
        "selling_price": best["selling_price_per_quintal"],
        "gross_revenue": best["gross_revenue"],
        "transport_cost": best["transport_cost"],
        "estimated_net_profit": best["estimated_net_profit"],
        "profit_gain_over_local": round(best["estimated_net_profit"] - local_net, 2),
        "currency": "INR",
        "unit": "per quintal",
        "comparison": comparisons,
    }


def sim_get_weather(location: str = "Guntur") -> dict[str, Any]:
    loc = location.strip().title() or "Guntur"
    now = datetime.now(timezone.utc)
    rain_heavy = loc.lower() in {"vijayawada", "kakinada", "guntur", "warangal"}

    forecast = [
        {
            "date": (now + timedelta(days=1)).strftime("%Y-%m-%d"),
            "condition": "Heavy Rain Expected" if rain_heavy else "Partly Cloudy",
            "temp_min_c": 23.0,
            "temp_max_c": 30.0 if rain_heavy else 33.0,
            "rain_probability_pct": 80.0 if rain_heavy else 25.0,
            "rainfall_mm": 28.5 if rain_heavy else 2.0,
        },
        {
            "date": (now + timedelta(days=2)).strftime("%Y-%m-%d"),
            "condition": "Light Showers" if rain_heavy else "Clear & Sunny",
            "temp_min_c": 24.0,
            "temp_max_c": 31.0,
            "rain_probability_pct": 55.0 if rain_heavy else 10.0,
            "rainfall_mm": 9.0 if rain_heavy else 0.0,
        },
        {
            "date": (now + timedelta(days=3)).strftime("%Y-%m-%d"),
            "condition": "Partly Cloudy",
            "temp_min_c": 24.5,
            "temp_max_c": 32.5,
            "rain_probability_pct": 20.0,
            "rainfall_mm": 0.0,
        },
    ]

    alerts = (
        [
            "Heavy rainfall expected within 24 hours — postpone irrigation and pesticide spraying.",
            "Ensure field drainage channels are clear to prevent waterlogging.",
        ]
        if rain_heavy
        else ["Moderate heat during afternoon — irrigate early morning or evening."]
    )

    return {
        "location": loc,
        "current_temp_c": 29.5 if rain_heavy else 33.0,
        "humidity_pct": 78.0 if rain_heavy else 54.0,
        "condition": "Cloudy with Rain Chances" if rain_heavy else "Clear Sky",
        "wind_speed_kmh": 16.0,
        "rain_expected": rain_heavy,
        "rainfall_mm_24h": 28.5 if rain_heavy else 2.0,
        "forecast": forecast,
        "agricultural_alerts": alerts,
    }


_SCHEMES_KB = [
    {
        "scheme_name": "PM-KISAN (Pradhan Mantri Kisan Samman Nidhi)",
        "keywords": {"pm-kisan", "pm kisan", "kisan", "6000", "income", "samman", "nidhi"},
        "summary": "Direct income support of ₹6,000 per year to eligible landholding farmer families in three ₹2,000 installments.",
        "benefit": "₹6,000/year transferred directly to Aadhaar-seeded bank account.",
        "eligibility": "Small and marginal landholding farmer families with valid cultivable land records and completed e-KYC.",
        "required_documents": ["Aadhaar Card", "Land Passbook / Pattadar", "Bank Account with DBT enabled", "Mobile Number"],
        "application_url": "https://pmkisan.gov.in/",
    },
    {
        "scheme_name": "PMFBY (Pradhan Mantri Fasal Bima Yojana)",
        "keywords": {"pmfby", "fasal", "bima", "insurance", "crop insurance", "damage", "rain"},
        "summary": "Comprehensive crop insurance covering yield loss from drought, flood, pests, and unseasonal rain.",
        "benefit": "Low farmer premium (2% Kharif, 1.5% Rabi, 5% commercial/horticulture crops) with full sum insured protection.",
        "eligibility": "All loanee and non-loanee farmers cultivating notified crops in notified areas.",
        "required_documents": ["Aadhaar Card", "Land Records / Tenant Agreement", "Sowing Certificate", "Bank Passbook"],
        "application_url": "https://pmfby.gov.in/",
    },
    {
        "scheme_name": "Rythu Bharosa / Annadata Sukhibhava",
        "keywords": {"rythu", "bharosa", "annadata", "sukhibhava", "andhra", "telangana", "investment"},
        "summary": "State farmer investment support providing annual financial assistance per acre/farmer family before sowing seasons.",
        "benefit": "Annual cultivation assistance credited directly to farmer accounts (combined with PM-KISAN support).",
        "eligibility": "Registered resident farmers and eligible tenant cultivators with e-Crop verification.",
        "required_documents": ["Aadhaar Card", "Pattadar Passbook / CCRC Card", "e-Crop Registration"],
        "application_url": "https://karshak.ap.gov.in/",
    },
    {
        "scheme_name": "PM-KUSUM (Solar Pump & Irrigation Subsidy)",
        "keywords": {"kusum", "solar", "pump", "motor", "irrigation", "subsidy"},
        "summary": "Provides up to 60% subsidy for standalone solar agricultural water pumps and solarization of grid-connected pumps.",
        "benefit": "30% Central + 30% State subsidy (farmer pays ~10% upfront, rest via bank loan).",
        "eligibility": "Individual farmers, farmer groups, and FPOs with valid agricultural land and water source.",
        "required_documents": ["Aadhaar Card", "Land Ownership Proof", "Bank Passbook", "Water Source Declaration"],
        "application_url": "https://pmkusum.mnre.gov.in/",
    },
    {
        "scheme_name": "Kisan Credit Card (KCC)",
        "keywords": {"kcc", "credit", "loan", "interest", "bank"},
        "summary": "Short-term affordable crop loans at subsidized 4% effective interest rate on timely repayment.",
        "benefit": "Revolving credit limit for seeds, fertilizers, and post-harvest expenses with interest subvention.",
        "eligibility": "Owner cultivators, tenant farmers, oral lessees, and SHGs.",
        "required_documents": ["Aadhaar Card", "PAN / Voter ID", "Land Records", "Passport Photos"],
        "application_url": "https://www.myscheme.gov.in/",
    },
]


def sim_search_scheme(query: str) -> dict[str, Any]:
    q_lower = query.lower()
    scored: list[tuple[float, dict[str, Any]]] = []
    for item in _SCHEMES_KB:
        hits = sum(1 for kw in item["keywords"] if kw in q_lower)
        score = min(0.98, 0.45 + 0.2 * hits) if hits > 0 else 0.25
        scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    top = scored[:3]

    schemes = [
        {
            "scheme_name": item["scheme_name"],
            "summary": item["summary"],
            "benefit": item["benefit"],
            "eligibility": item["eligibility"],
            "required_documents": item["required_documents"],
            "application_url": item["application_url"],
            "relevance_score": round(score, 2),
        }
        for score, item in top
    ]

    return {
        "query": query,
        "schemes": schemes,
        "answer_summary": schemes[0]["summary"] if schemes else "",
        "is_eligible_hint": schemes[0]["eligibility"] if schemes else None,
    }
