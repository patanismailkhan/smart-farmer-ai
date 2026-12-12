"""
Conversational 1-by-1 Government Schemes Eligibility Interview Manager.
Collects only needed eligibility criteria via chat/voice one question at a time,
stores them inside session memory (`FarmerContext.eligibility_profile`), and
recommends eligible schemes + documents once all answers are gathered.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from agent.conversation_memory import SessionState
from agent.intent_manager import ExtractedIntent
from shared.schemas import ToolCallTrace
from tools.schemes.scheme_recommendation import FarmerProfile, check_farmer_eligibility

SLOT_ORDER: tuple[str, ...] = (
    "is_tenant_farmer",
    "land_acres",
    "age",
    "has_irrigation_source",
    "income_tax_payer",
)

QUESTIONS: dict[str, dict[str, str]] = {
    "is_tenant_farmer": {
        "en": "To check which government schemes match you, first tell me: do you farm on your own land, or are you a tenant / leased farmer (CCRC card)?",
        "te": "మీకు ఏ ప్రభుత్వ పథకాలు వస్తాయో తెలుసుకోవడానికి, ముందుగా చెప్పండి: మీరు సొంత భూమిలో సాగు చేస్తున్నారా, లేదా కౌలు రైతునా?",
    },
    "land_acres": {
        "en": "Got it. How many acres of farmland do you cultivate? (Say 0 if landless)",
        "te": "సరే. మీరు మొత్తం ఎన్ని ఎకరాల భూమిలో సాగు చేస్తున్నారు? (భూమి లేకపోతే 0 అని చెప్పండి)",
    },
    "age": {
        "en": "What is your age in years? (Used to check farmer pension eligibility)",
        "te": "మీ వయసు ఎన్ని సంవత్సరాలు? (రైతు పెన్షన్ పథకాల అర్హత కోసం)",
    },
    "has_irrigation_source": {
        "en": "Do you have a borewell, canal, or water source on your farm? (Yes or No)",
        "te": "మీ పొలంలో బోరు, బావి లేదా కాలువ నీటి వసతి ఉందా? (అవును లేదా లేదు)",
    },
    "income_tax_payer": {
        "en": "Last question: do you or your family pay income tax or work in a government job? (Yes or No)",
        "te": "చివరి ప్రశ్న: మీరు లేదా మీ కుటుంబ సభ్యులు ఆదాయపు పన్ను (Income Tax) కడతారా లేదా ప్రభుత్వ ఉద్యోగంలో ఉన్నారా? (అవును లేదా లేదు)",
    },
}

WORD_NUMBERS: dict[str, float] = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0, "five": 5.0,
    "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "ఒక": 1.0, "ఒకటి": 1.0, "రెండు": 2.0, "మూడు": 3.0, "నాలుగు": 4.0,
    "ఐదు": 5.0, "ఆరు": 6.0, "ఏడు": 7.0, "ఎనిమిది": 8.0, "తొమ్మిది": 9.0, "పది": 10.0,
    "రెండున్నర": 2.5, "ఒకటిన్నర": 1.5,
    "oka": 1.0, "okati": 1.0, "rendu": 2.0, "moodu": 3.0, "naalugu": 4.0, "aidu": 5.0,
}

YES_WORDS = (
    "yes", "yeah", "yep", "sure", "have", "having", "got", "true", "do",
    "avunu", "undi", "undhi", "kadtamu", "కడతాము", "అవును", "ఉంది", "ఉన్నది",
)
NO_WORDS = (
    "no", "nope", "none", "not", "don't", "dont", "never", "false",
    "ledu", "ledhu", "kaadu", "kadu", "లేదు", "కాదు", "లేము",
)


def _contains_any(text: str, words: tuple[str, ...]) -> bool:
    low = text.lower()
    for w in words:
        if w.isascii():
            if re.search(rf"\b{re.escape(w)}\b", low):
                return True
        elif w in text:
            return True
    return False


def _extract_number(text: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)", text)
    if m:
        return float(m.group(1))
    low = text.lower()
    for token, val in WORD_NUMBERS.items():
        if token in low or token in text:
            return val
    return None


def is_general_eligibility_trigger(text: str) -> bool:
    """
    Trigger 1-by-1 interview when farmer asks which schemes they qualify for
    overall (e.g. 'Which schemes am I eligible for?', 'Check my eligibility'),
    without breaking specific single-scheme informational queries like 'Am I eligible for PM-KISAN?'.
    """
    low = text.lower()
    reset_phrases = (
        "which scheme", "which schemes", "what scheme", "what schemes",
        "check my eligibility", "scheme eligibility", "schemes eligibility",
        "check which scheme", "eligible for schemes", "schemes i am eligible",
        "recommend schemes", "find schemes for me", "recheck eligibility",
        "update my eligibility", "step-by-step", "step by step",
        "ఏ పథకాలు", "ఏ ప్రభుత్వ పథకాలు", "నాకు ఏ పథకాలు", "నా అర్హత",
        "em schemes", "e schemes", "naaku em schemes", "schemes vastayi", "arthatha",
    )
    specific_scheme_only = any(
        s in low for s in ("pm-kisan", "pm kisan", "pmfby", "kusum", "kisan credit", "kcc", "pension", "drip")
    ) and not any(p in low for p in ("which scheme", "check my", "eligible schemes", "recommend"))
    if specific_scheme_only:
        return False
    return any(p in low or p in text for p in reset_phrases)


def extract_eligibility_updates(text: str, pending_slot: Optional[str]) -> dict[str, Any]:
    """Parse one or more eligibility criteria naturally from user speech/text."""
    low = text.lower()
    updates: dict[str, Any] = {}

    # 1. Tenant vs Landowner hints
    if any(k in low or k in text for k in ("tenant", "lease", "leased", "ccrc", "rented", "kaulu", "కౌలు")):
        updates["is_tenant_farmer"] = True
    elif any(k in low or k in text for k in ("own land", "owner", "landowner", "pattadar", "sontha", "సొంత భూమి", "సొంతం")):
        updates["is_tenant_farmer"] = False

    # 2. Land acres mentioned explicitly (e.g., "2.5 acres" / "3 ekaraalu")
    acre_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:acres?|acre|ekara|ekaralu|ఎకరాలు|ఎకరం)", low)
    if acre_m:
        updates["land_acres"] = round(float(acre_m.group(1)), 2)

    # 3. Age mentioned explicitly (e.g., "35 years old", "age 40", "నా వయసు 38")
    age_m = re.search(
        r"(?:age\s*(?:is)?\s*(\d{2})|(\d{2})\s*(?:years?\s*old|yrs?|సంవత్సరాలు|ఏళ్లు)|వయసు\s*(\d{2}))",
        low,
    )
    if age_m:
        val = int(next(g for g in age_m.groups() if g is not None))
        if 18 <= val <= 99:
            updates["age"] = val

    # 4. Pending-slot contextual parsing for concise direct answers ("yes", "no", "35", "2.5")
    if pending_slot == "is_tenant_farmer" and "is_tenant_farmer" not in updates:
        if _contains_any(text, YES_WORDS) and "own" not in low:
            # Answering "Are you own land or tenant?" -> if user just says "no", treat as own unless clarified
            pass
        if _contains_any(text, ("no", "kaadu", "కాదు", "own")):
            updates["is_tenant_farmer"] = False

    elif pending_slot == "land_acres" and "land_acres" not in updates:
        if _contains_any(text, ("no land", "landless", "bhoomi ledu", "భూమి లేదు")):
            updates["land_acres"] = 0.0
        else:
            num = _extract_number(text)
            if num is not None and 0.0 <= num <= 500.0:
                updates["land_acres"] = round(float(num), 2)

    elif pending_slot == "age" and "age" not in updates:
        num = _extract_number(text)
        if num is not None and 15 <= int(round(num)) <= 100:
            updates["age"] = int(round(num))

    elif pending_slot == "has_irrigation_source" and "has_irrigation_source" not in updates:
        if any(w in low or w in text for w in ("bore", "well", "canal", "drip", "బోరు", "బావి", "కాలువ")):
            updates["has_irrigation_source"] = not _contains_any(text, NO_WORDS)
        elif _contains_any(text, YES_WORDS):
            updates["has_irrigation_source"] = True
        elif _contains_any(text, NO_WORDS):
            updates["has_irrigation_source"] = False

    elif pending_slot == "income_tax_payer" and "income_tax_payer" not in updates:
        if _contains_any(text, NO_WORDS):
            updates["income_tax_payer"] = False
        elif _contains_any(text, YES_WORDS):
            updates["income_tax_payer"] = True

    return updates


def _missing_slots(profile: dict[str, Any]) -> list[str]:
    return [slot for slot in SLOT_ORDER if profile.get(slot) is None]


def maybe_handle_scheme_interview(
    user_text: str,
    language: str,
    session: SessionState,
    intent_info: ExtractedIntent,
) -> Optional[dict[str, Any]]:
    """
    Manage the 1-by-1 Government Schemes Eligibility Interview cleanly.
    Returns None if this turn is NOT part of the eligibility interview.
    """
    ctx = session.context
    lower = user_text.lower()

    wants_restart = any(
        k in lower or k in user_text
        for k in ("recheck eligibility", "reset eligibility", "update my details", "check again", "మళ్ళీ చెక్")
    )
    if wants_restart:
        for k in ctx.eligibility_profile:
            ctx.eligibility_profile[k] = None
        ctx.interview_active = True
        ctx.pending_slot = None

    triggered = is_general_eligibility_trigger(user_text)

    # Allow farmer to seamlessly jump out of an interview if they ask about market prices or weather
    unrelated_active_intent = intent_info.intent in (
        "best_mandi_profit", "mandi_prices", "weather"
    )
    if ctx.interview_active and unrelated_active_intent and not triggered:
        ctx.interview_active = False
        ctx.pending_slot = None
        return None

    if not ctx.interview_active and not triggered:
        return None

    # Record any newly provided facts directly into session memory
    updates = extract_eligibility_updates(user_text, ctx.pending_slot if ctx.interview_active else None)
    for k, v in updates.items():
        ctx.eligibility_profile[k] = v

    missing = _missing_slots(ctx.eligibility_profile)

    # Ask the next missing question ONE BY ONE
    if missing:
        next_slot = missing[0]
        ctx.interview_active = True
        ctx.pending_slot = next_slot
        question_te = QUESTIONS[next_slot]["te"]
        question_en = QUESTIONS[next_slot]["en"]
        step_num = (len(SLOT_ORDER) - len(missing)) + 1
        prefix_en = f"[Question {step_num}/{len(SLOT_ORDER)}] " if updates or ctx.pending_slot else ""
        prefix_te = f"[ప్రశ్న {step_num}/{len(SLOT_ORDER)}] " if updates or ctx.pending_slot else ""
        return {
            "response_text": (prefix_te + question_te) if language == "te" else (prefix_en + question_en),
            "response_text_telugu": prefix_te + question_te,
            "response_text_english": prefix_en + question_en,
            "tool_calls": [],
            "intent": "schemes_eligibility_interview",
            "interview_slot": next_slot,
        }

    # All 5 eligibility answers collected and stored in memory -> evaluate personalized schemes!
    ctx.interview_active = False
    ctx.pending_slot = None

    p = ctx.eligibility_profile
    farmer = FarmerProfile(
        land_acres=float(p["land_acres"]),
        is_tenant_farmer=bool(p["is_tenant_farmer"]),
        age=int(p["age"]),
        has_irrigation_source=bool(p["has_irrigation_source"]),
        income_tax_payer=bool(p["income_tax_payer"]),
        crop_type=ctx.last_crop or "Paddy",
    )
    eval_res = check_farmer_eligibility(farmer)

    eligible_items = [e for e in eval_res["evaluations"] if e["status"] == "Eligible"]
    conditional_items = [e for e in eval_res["evaluations"] if e["status"] == "Conditional"]
    names_en = ", ".join(e["scheme_name"] for e in eligible_items[:5]) or "None"
    docs_str = ", ".join(eval_res["unified_document_checklist"])

    land_type_en = "Tenant farmer" if farmer.is_tenant_farmer else "Landowner"
    land_type_te = "కౌలు రైతు" if farmer.is_tenant_farmer else "సొంత భూమి రైతు"

    en_reply = (
        f"Based on your saved profile ({land_type_en}, {farmer.land_acres} acres, Age {farmer.age}): "
        f"You are directly eligible for {eval_res['eligible_count']} schemes ({names_en})"
        + (f" plus {eval_res['conditional_count']} conditional schemes" if conditional_items else "")
        + f". Estimated annual cash support is ₹{eval_res['estimated_annual_direct_income_inr']:,.0f}, "
        f"with up to ₹{eval_res['estimated_subsidy_and_credit_potential_inr']:,.0f} in subsidies and low-interest credit. "
        f"Keep these documents ready: {docs_str}."
    )

    te_reply = (
        f"మీ వివరాల ప్రకారం ({land_type_te}, {farmer.land_acres} ఎకరాలు, వయసు {farmer.age}): "
        f"మీకు నేరుగా {eval_res['eligible_count']} పథకాలు ({names_en}) వర్తిస్తాయి. "
        f"సంవత్సరానికి సుమారు ₹{eval_res['estimated_annual_direct_income_inr']:,.0f} నేరుగా నగదు సహాయం "
        f"మరియు ₹{eval_res['estimated_subsidy_and_credit_potential_inr']:,.0f} వరకు సబ్సిడీ / రుణ అవకాశం ఉంది. "
        f"అవసరమైన పత్రాలు: {docs_str}."
    )

    trace = ToolCallTrace(
        tool_name="check_farmer_eligibility",
        arguments={
            "land_acres": farmer.land_acres,
            "is_tenant_farmer": farmer.is_tenant_farmer,
            "age": farmer.age,
            "has_irrigation_source": farmer.has_irrigation_source,
            "income_tax_payer": farmer.income_tax_payer,
        },
        result=eval_res,
        source="live",
        duration_ms=2.0,
        success=True,
    )
    return {
        "response_text": te_reply if language == "te" else en_reply,
        "response_text_telugu": te_reply,
        "response_text_english": en_reply,
        "tool_calls": [trace],
        "intent": "schemes_eligibility_recommendation",
        "interview_slot": None,
    }
