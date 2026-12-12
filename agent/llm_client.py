"""
Real Multi-Provider LLM AI Agent (Gemini REST v1beta, Groq, OpenAI, and Local Ollama).

Features:
  - True open-ended ChatGPT/Gemini intelligence (NOT a rule-based if/else chatbot).
  - Dynamic live model discovery for both Gemini and Groq (avoids 404 retired models).
  - Low-latency thinking configuration (MINIMAL / 0 budget) for ~1.5-3.5s responses.
  - Automatic provider failover (Gemini -> Groq -> OpenAI -> Ollama) when in auto mode.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from agent.conversation_memory import SessionState
from agent.intent_manager import ExtractedIntent, analyze_intent
from agent.scheme_interview import maybe_handle_scheme_interview
from agent.system_prompt import SYSTEM_PROMPT, build_turn_instructions
from agent.tool_registry import TOOL_SPECS, execute_tool, get_openai_tool_schemas
from config.api_keys import (
    detect_ollama_model,
    get_active_llm_provider,
    has_gemini_key,
    has_groq_key,
    has_openai_key,
)
from config.settings import get_settings
from shared.exceptions import LLMConfigurationError
from shared.schemas import ToolCallTrace

logger = logging.getLogger(__name__)

_GEMINI_MODELS_CACHE: dict[str, list[str]] = {}
_GROQ_MODELS_CACHE: dict[str, list[str]] = {}
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_PROVIDER_COOLDOWN_UNTIL: dict[str, float] = {}

_ORIG_REQUESTS_GET = requests.get
_ORIG_REQUESTS_POST = requests.post
_HTTP_SESSION = requests.Session()


def _http_get(url: str, **kwargs):
    fn = _HTTP_SESSION.get if requests.get is _ORIG_REQUESTS_GET else requests.get
    return fn(url, **kwargs)


def _http_post(url: str, **kwargs):
    fn = _HTTP_SESSION.post if requests.post is _ORIG_REQUESTS_POST else requests.post
    return fn(url, **kwargs)


def is_provider_in_cooldown(provider: str) -> bool:
    return time.monotonic() < _PROVIDER_COOLDOWN_UNTIL.get(provider, 0.0)


def mark_provider_cooldown(provider: str, seconds: float = 300.0) -> None:
    _PROVIDER_COOLDOWN_UNTIL[provider] = time.monotonic() + seconds


def is_model_in_cooldown(model_name: str) -> bool:
    return time.monotonic() < _MODEL_COOLDOWN_UNTIL.get(model_name, 0.0)


def mark_model_cooldown(model_name: str, seconds: float = 300.0) -> None:
    _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + seconds

_EXCLUDED_GEMINI_KEYWORDS = (
    "tts",
    "image",
    "imagen",
    "veo",
    "embedding",
    "aqa",
    "robotics",
    "computer-use",
    "deep-research",
    "native-audio",
    "live",
    "nano-banana",
    "omni",
    "gemini-1.0",
    "gemini-1.5",
)

_PREFERRED_GEMINI_ORDER = (
    "gemini-3-flash-preview",
    "gemini-3.5-flash-lite",
    "gemini-3-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
)

_PREFERRED_GROQ_ORDER = (
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
)

_EXCLUDED_GROQ_KEYWORDS = ("whisper", "orpheus", "prompt-guard", "safeguard")


def build_gemini_thinking_config(model_name: str) -> dict[str, Any]:
    """Minimize reasoning overhead so Gemini responds quickly in voice conversations."""
    low = model_name.lower()
    if "gemini-3" in low:
        return {"thinkingLevel": "MINIMAL"}
    if "gemini-2.5" in low:
        return {"thinkingBudget": 0}
    return {}


def discover_gemini_models(api_key: str, preferred_model: str = "") -> list[str]:
    """
    Query Gemini v1beta ListModels for the active API key and return ranked
    generateContent chat models, avoiding retired/unsupported model IDs.
    """
    clean_key = api_key.strip()
    if clean_key in _GEMINI_MODELS_CACHE and _GEMINI_MODELS_CACHE[clean_key]:
        cached = list(_GEMINI_MODELS_CACHE[clean_key])
        if preferred_model and preferred_model in cached and preferred_model not in ("gemini-2.5-flash",):
            cached.remove(preferred_model)
            cached.insert(0, preferred_model)
        return cached

    discovered: list[str] = []
    try:
        resp = _http_get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": clean_key, "pageSize": 100},
            timeout=5.0,
        )
        if resp.status_code == 200:
            for item in resp.json().get("models") or []:
                methods = item.get("supportedGenerationMethods") or []
                if "generateContent" not in methods:
                    continue
                name = str(item.get("name") or "").removeprefix("models/").strip()
                if not name:
                    continue
                low = name.lower()
                if any(bad in low for bad in _EXCLUDED_GEMINI_KEYWORDS):
                    continue
                discovered.append(name)
    except Exception as exc:
        logger.warning("Gemini ListModels lookup failed (%s); using fallback list.", exc)

    if not discovered:
        defaults = [m for m in (*_PREFERRED_GEMINI_ORDER, preferred_model) if m]
        return list(dict.fromkeys(defaults))

    ranked: list[str] = []
    for pref in _PREFERRED_GEMINI_ORDER:
        if pref in discovered and pref not in ranked:
            ranked.append(pref)
    if preferred_model and preferred_model in discovered and preferred_model not in ranked:
        ranked.insert(0, preferred_model)
    for name in sorted(discovered, reverse=True):
        if "gemini" in name.lower() and name not in ranked:
            ranked.append(name)
    for name in discovered:
        if name not in ranked:
            ranked.append(name)

    _GEMINI_MODELS_CACHE[clean_key] = ranked
    return list(ranked)


def discover_groq_models(api_key: str, preferred_model: str = "") -> list[str]:
    """Query Groq /openai/v1/models and return ranked chat models active on the key."""
    clean_key = api_key.strip()
    if clean_key in _GROQ_MODELS_CACHE and _GROQ_MODELS_CACHE[clean_key]:
        return list(_GROQ_MODELS_CACHE[clean_key])

    discovered: list[str] = []
    try:
        resp = _http_get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {clean_key}"},
            timeout=4.0,
        )
        if resp.status_code == 200:
            for item in resp.json().get("data") or []:
                mid = str(item.get("id") or "").strip()
                if not mid:
                    continue
                if any(bad in mid.lower() for bad in _EXCLUDED_GROQ_KEYWORDS):
                    continue
                discovered.append(mid)
    except Exception as exc:
        logger.warning("Groq model list lookup failed (%s); using fallback list.", exc)

    if not discovered:
        defaults = [m for m in (preferred_model, *_PREFERRED_GROQ_ORDER) if m]
        return list(dict.fromkeys(defaults))

    ranked: list[str] = []
    if preferred_model and preferred_model in discovered:
        ranked.append(preferred_model)
    for pref in _PREFERRED_GROQ_ORDER:
        if pref in discovered and pref not in ranked:
            ranked.append(pref)
    for mid in discovered:
        if mid not in ranked:
            ranked.append(mid)

    _GROQ_MODELS_CACHE[clean_key] = ranked
    return list(ranked)


def warmup_llm_models() -> None:
    """Pre-warm Groq & Gemini discovered model lists at server start so first chat turn skips discovery overhead."""
    try:
        s = get_settings()
        if s.groq_api_key.strip():
            discover_groq_models(s.groq_api_key, preferred_model=s.groq_model)
        if s.gemini_api_key.strip():
            discover_gemini_models(s.gemini_api_key, preferred_model=s.gemini_model)
    except Exception:
        pass


def _get_gemini_function_declarations() -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        }
        for spec in TOOL_SPECS
    ]


@dataclass
class LLMTurnResult:
    response_text: str
    response_text_telugu: str
    response_text_english: str
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    safety_warnings: list[str] = field(default_factory=list)
    provider: str = "unconfigured"
    intent: str = "general"
    interview_slot: str | None = None


class LLMClient:
    """Unified LLM orchestrator supporting Gemini, Groq, OpenAI, and Ollama."""

    def run_turn(
        self,
        user_text: str,
        language: str,
        session: SessionState,
    ) -> LLMTurnResult:
        intent_info = analyze_intent(user_text)

        # Stateful 1-by-1 Government Schemes Eligibility Interview backed by Session Memory
        interview_res = maybe_handle_scheme_interview(user_text, language, session, intent_info)
        if interview_res is not None:
            return LLMTurnResult(
                response_text=interview_res["response_text"],
                response_text_telugu=interview_res["response_text_telugu"],
                response_text_english=interview_res["response_text_english"],
                tool_calls=interview_res["tool_calls"],
                safety_warnings=[],
                provider="scheme_eligibility_interview",
                intent=interview_res["intent"],
                interview_slot=interview_res.get("interview_slot"),
            )

        settings = get_settings()
        pref = settings.llm_provider

        if pref == "offline_tool_router":
            return self._run_offline_test_router(user_text, language, session, intent_info)

        active = get_active_llm_provider()
        if active == "unconfigured":
            raise LLMConfigurationError(
                "No LLM provider configured. Set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY "
                "in .env (or in the Streamlit sidebar), or start a local Ollama server."
            )

        # Build provider attempt list (single explicit provider, or smart failover chain in auto mode)
        candidates: list[str]
        if pref in ("gemini", "groq", "openai", "ollama"):
            candidates = [pref]
        else:
            candidates = []
            if has_groq_key() and not is_provider_in_cooldown("groq"):
                candidates.append("groq")
            if has_gemini_key() and not is_provider_in_cooldown("gemini"):
                candidates.append("gemini")
            if has_openai_key() and not is_provider_in_cooldown("openai"):
                candidates.append("openai")
            if detect_ollama_model():
                candidates.append("ollama")
            # If all configured providers are temporarily cooled down, retry them in order
            if not candidates:
                if has_groq_key():
                    candidates.append("groq")
                if has_gemini_key():
                    candidates.append("gemini")
                if has_openai_key():
                    candidates.append("openai")

        errors: list[str] = []
        for provider in candidates:
            try:
                if provider == "gemini":
                    return self._run_gemini(user_text, language, session, intent_info)
                if provider == "groq":
                    return self._run_groq(user_text, language, session, intent_info)
                if provider == "openai":
                    return self._run_openai_compatible(
                        base_url="https://api.openai.com/v1/chat/completions",
                        api_key=settings.openai_api_key.strip(),
                        model=settings.openai_model,
                        provider_label=f"openai:{settings.openai_model}",
                        user_text=user_text,
                        language=language,
                        session=session,
                        intent_info=intent_info,
                    )
                if provider == "ollama":
                    model_name = detect_ollama_model()
                    return self._run_openai_compatible(
                        base_url=f"{settings.ollama_base_url.rstrip('/')}/v1/chat/completions",
                        api_key="ollama",
                        model=model_name,
                        provider_label=f"ollama:{model_name}",
                        user_text=user_text,
                        language=language,
                        session=session,
                        intent_info=intent_info,
                    )
            except Exception as exc:
                logger.warning("Provider '%s' failed (%s); trying next if available.", provider, exc)
                errors.append(f"{provider}: {exc}")

        raise RuntimeError(" | ".join(errors))

    def _run_gemini_single_model(
        self,
        api_key: str,
        model_name: str,
        user_text: str,
        language: str,
        session: SessionState,
        intent_info: ExtractedIntent,
    ) -> LLMTurnResult:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        contents: list[dict[str, Any]] = []
        for turn in session.history[-6:]:
            role = "model" if turn.role == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": turn.text}]})
        lang_suffix = " [Reply in Telugu script]" if language == "te" else " [Reply in English]"
        contents.append({"role": "user", "parts": [{"text": user_text + lang_suffix}]})

        sys_text = (
            SYSTEM_PROMPT
            + "\n\n"
            + build_turn_instructions(
                language,
                session.context.farmer_location,
                session.context.eligibility_profile,
            )
        )
        declarations = _get_gemini_function_declarations()
        use_tools = "gemma" not in model_name.lower()
        thinking_cfg = build_gemini_thinking_config(model_name)

        tool_traces: list[ToolCallTrace] = []
        warnings: list[str] = []

        for _ in range(5):
            gen_cfg: dict[str, Any] = {"temperature": 0.35, "maxOutputTokens": 420}
            if thinking_cfg:
                gen_cfg["thinkingConfig"] = thinking_cfg

            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": sys_text}]},
                "contents": contents,
                "generationConfig": gen_cfg,
            }
            if use_tools:
                payload["tools"] = [{"functionDeclarations": declarations}]

            resp = _http_post(
                url,
                params={"key": api_key},
                json=payload,
                timeout=15.0,
            )
            if resp.status_code == 400 and "thinking" in resp.text.lower() and "thinkingConfig" in gen_cfg:
                gen_cfg.pop("thinkingConfig", None)
                resp = _http_post(url, params={"key": api_key}, json=payload, timeout=15.0)
            if resp.status_code == 400 and use_tools and "function" in resp.text.lower():
                use_tools = False
                payload.pop("tools", None)
                resp = _http_post(url, params={"key": api_key}, json=payload, timeout=15.0)

            if resp.status_code >= 400:
                try:
                    err_msg = resp.json().get("error", {}).get("message") or resp.text
                except Exception:
                    err_msg = resp.text
                raise requests.HTTPError(
                    f"HTTP {resp.status_code} ({model_name}): {err_msg}",
                    response=resp,
                )

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Empty Gemini response from {model_name}: {data}")

            content = candidates[0].get("content") or {}
            parts = content.get("parts") or []
            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]

            if not fn_calls:
                text_chunks = [
                    str(p.get("text", ""))
                    for p in parts
                    if "text" in p and not p.get("thought")
                ]
                answer = "".join(text_chunks).strip()
                if not answer and tool_traces:
                    answer = json.dumps(tool_traces[-1].result, ensure_ascii=False)
                return LLMTurnResult(
                    response_text=answer,
                    response_text_telugu=answer if language == "te" else "",
                    response_text_english=answer if language == "en" else "",
                    tool_calls=tool_traces,
                    safety_warnings=warnings,
                    provider=f"gemini:{model_name}",
                    intent=intent_info.intent,
                )

            contents.append({"role": "model", "parts": parts})
            fn_response_parts: list[dict[str, Any]] = []
            for fc in fn_calls:
                fn_name = str(fc.get("name") or "")
                fn_args = fc.get("args") or {}
                trace, w = execute_tool(
                    fn_name,
                    fn_args,
                    default_location=session.context.farmer_location,
                )
                tool_traces.append(trace)
                warnings.extend(w)
                fn_response_parts.append(
                    {
                        "functionResponse": {
                            "name": fn_name,
                            "response": {"result": trace.result},
                        }
                    }
                )
            contents.append({"role": "user", "parts": fn_response_parts})

        raise RuntimeError(f"Gemini tool-calling loop exceeded max iterations on {model_name}.")

    def _run_gemini(
        self,
        user_text: str,
        language: str,
        session: SessionState,
        intent_info: ExtractedIntent,
    ) -> LLMTurnResult:
        settings = get_settings()
        api_key = settings.gemini_api_key.strip()
        candidate_models = [
            m for m in discover_gemini_models(api_key, preferred_model=settings.gemini_model)
            if not is_model_in_cooldown(m)
        ]
        if not candidate_models:
            mark_provider_cooldown("gemini", 180.0)
            raise RuntimeError("All Gemini models temporarily in cooldown (429/503).")

        errors: list[str] = []
        for model_name in candidate_models[:3]:
            try:
                return self._run_gemini_single_model(
                    api_key=api_key,
                    model_name=model_name,
                    user_text=user_text,
                    language=language,
                    session=session,
                    intent_info=intent_info,
                )
            except Exception as exc:
                err_s = str(exc)
                errors.append(err_s)
                logger.warning("Gemini model '%s' failed: %s", model_name, err_s)
                if "404" in err_s and api_key in _GEMINI_MODELS_CACHE:
                    _GEMINI_MODELS_CACHE[api_key] = [
                        m for m in _GEMINI_MODELS_CACHE[api_key] if m != model_name
                    ]
                if "429" in err_s:
                    mark_model_cooldown(model_name, 300.0)
                elif "503" in err_s:
                    mark_model_cooldown(model_name, 60.0)
                low = err_s.lower()
                if "api key not valid" in low or "permission_denied" in low or "401" in low or "403" in low:
                    mark_provider_cooldown("gemini", 600.0)
                    raise RuntimeError(err_s) from exc

        if all("429" in e or "503" in e or "404" in e for e in errors):
            mark_provider_cooldown("gemini", 180.0)
        raise RuntimeError(" | ".join(errors[:3]))

    def _run_groq(
        self,
        user_text: str,
        language: str,
        session: SessionState,
        intent_info: ExtractedIntent,
    ) -> LLMTurnResult:
        settings = get_settings()
        api_key = settings.groq_api_key.strip()
        models = discover_groq_models(api_key, preferred_model=settings.groq_model)
        errors: list[str] = []
        for model_name in models[:3]:
            try:
                return self._run_openai_compatible(
                    base_url="https://api.groq.com/openai/v1/chat/completions",
                    api_key=api_key,
                    model=model_name,
                    provider_label=f"groq:{model_name}",
                    user_text=user_text,
                    language=language,
                    session=session,
                    intent_info=intent_info,
                )
            except Exception as exc:
                errors.append(f"{model_name}: {exc}")
                if "404" in str(exc) and api_key in _GROQ_MODELS_CACHE:
                    _GROQ_MODELS_CACHE[api_key] = [
                        m for m in _GROQ_MODELS_CACHE[api_key] if m != model_name
                    ]
        raise RuntimeError(" | ".join(errors[:3]))

    def _run_openai_compatible(
        self,
        base_url: str,
        api_key: str,
        model: str,
        provider_label: str,
        user_text: str,
        language: str,
        session: SessionState,
        intent_info: ExtractedIntent,
    ) -> LLMTurnResult:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
                + "\n\n"
                + build_turn_instructions(
                    language,
                    session.context.farmer_location,
                    session.context.eligibility_profile,
                ),
            },
        ]
        for turn in session.history[-6:]:
            messages.append({"role": turn.role, "content": turn.text})
        lang_suffix = " [Reply strictly in Telugu script]" if language == "te" else " [Reply strictly in English]"
        messages.append({"role": "user", "content": user_text + lang_suffix})

        tool_traces: list[ToolCallTrace] = []
        warnings: list[str] = []
        tools = get_openai_tool_schemas()

        for step in range(5):
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.35,
                "max_tokens": 420,
            }
            if "gpt-oss" in model.lower():
                payload["reasoning_effort"] = "low"
            if step == 0 or tool_traces:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"

            r = _http_post(base_url, headers=headers, json=payload, timeout=15.0)
            if r.status_code == 400 and "tools" in payload and "ollama" in provider_label:
                payload.pop("tools", None)
                payload.pop("tool_choice", None)
                r = _http_post(base_url, headers=headers, json=payload, timeout=15.0)
            r.raise_for_status()

            choice = r.json()["choices"][0]["message"]
            messages.append(choice)

            tool_calls = choice.get("tool_calls") or []
            if not tool_calls:
                answer = (choice.get("content") or "").strip()
                return LLMTurnResult(
                    response_text=answer,
                    response_text_telugu=answer if language == "te" else "",
                    response_text_english=answer if language == "en" else "",
                    tool_calls=tool_traces,
                    safety_warnings=warnings,
                    provider=provider_label,
                    intent=intent_info.intent,
                )

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                fn_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                trace, w = execute_tool(
                    fn_name,
                    fn_args,
                    default_location=session.context.farmer_location,
                )
                tool_traces.append(trace)
                warnings.extend(w)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(trace.result, ensure_ascii=False),
                    }
                )

        raise RuntimeError(f"{provider_label} tool-calling loop exceeded max iterations.")

    def _run_offline_test_router(
        self,
        user_text: str,
        language: str,
        session: SessionState,
        intent_info: ExtractedIntent,
    ) -> LLMTurnResult:
        """Used ONLY when LLM_PROVIDER='offline_tool_router' in offline automated tests."""
        crop = intent_info.crop or session.context.last_crop or "Tomato"
        quantity_kg = intent_info.quantity_kg or session.context.last_quantity_kg or 500.0
        location = intent_info.location or session.context.farmer_location or "Guntur"

        traces: list[ToolCallTrace] = []
        warnings: list[str] = []

        def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
            trace, w = execute_tool(name, args, default_location=location)
            traces.append(trace)
            warnings.extend(w)
            return trace.result

        intent = intent_info.intent
        if intent == "best_mandi_profit":
            best = _call(
                "calculate_best_mandi",
                {"crop": crop, "quantity_kg": quantity_kg, "farmer_location": location},
            )
            _call("get_mandi_prices", {"crop": crop, "location": location})
            en_text = (
                f"Best mandi for {best['quantity_kg']:.0f} kg {best['crop']}: {best['recommended_mandi']} "
                f"(net profit ₹{best['estimated_net_profit']:.0f})."
            )
            te_text = f"{best['crop']} గరిష్ట నికర లాభం {best['recommended_mandi']} లో ₹{best['estimated_net_profit']:.0f}."
        elif intent == "mandi_prices":
            data = _call("get_mandi_prices", {"crop": crop, "location": location})
            top = (data.get("prices") or [{}])[0]
            en_text = f"Today's {data['crop']} price at {top.get('mandi_name', 'Mandi')}: ₹{top.get('modal_price', 0):.0f} per quintal."
            te_text = f"ఈరోజు {data['crop']} ధర {top.get('mandi_name', 'Mandi')} లో ₹{top.get('modal_price', 0):.0f}."
        elif intent == "weather":
            w_data = _call("get_weather", {"location": location})
            en_text = f"Weather in {w_data['location']}: {w_data['condition']}, {w_data['current_temp_c']}°C."
            te_text = f"{w_data['location']} వాతావరణం: {w_data['condition']}, {w_data['current_temp_c']}°C."
        elif intent == "government_schemes":
            s_data = _call("search_scheme", {"query": user_text})
            top = (s_data.get("schemes") or [{}])[0]
            en_text = f"{top.get('scheme_name', 'Scheme')}: {top.get('summary', '')}"
            te_text = f"{top.get('scheme_name', 'Scheme')}: {top.get('summary', '')}"
        else:
            en_text = "Offline tool router active."
            te_text = "ఆఫ్‌లైన్ టూల్ రౌటర్."

        return LLMTurnResult(
            response_text=te_text if language == "te" else en_text,
            response_text_telugu=te_text,
            response_text_english=en_text,
            tool_calls=traces,
            safety_warnings=warnings,
            provider="offline_tool_router",
            intent=intent,
        )
