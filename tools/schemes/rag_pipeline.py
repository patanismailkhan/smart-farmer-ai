"""
Member 3 Module: High-Performance Government Schemes RAG Pipeline.

Provides:
  1. `search_scheme(query)` -> exact `shared.schemas.SchemeSearchResult` dict (<10 ms)
     used automatically by Member 1's AI Agent (`agent/tool_registry.py`).
  2. `ask_scheme_rag(query, farmer_profile, language, use_llm)` -> full Retrieval-Augmented
     Generation Q&A with chunk citations, LLM grounding, and eligibility integration.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import requests

from config.api_keys import detect_ollama_model, has_gemini_key, has_groq_key, has_openai_key
from config.settings import get_settings
from tools.schemes.scheme_recommendation import FarmerProfile, check_farmer_eligibility, evaluate_eligibility_hint
from tools.schemes.scheme_retriever import retrieve_chunks, retrieve_schemes_grouped


def search_scheme(query: str) -> dict[str, Any]:
    """
    Retrieve relevant government schemes via hybrid vector + BM25 RAG over `knowledge_base/`.
    Conforms strictly to `shared.schemas.SchemeSearchResult`.
    """
    clean_query = (query or "PM-KISAN").strip()
    grouped = retrieve_schemes_grouped(clean_query, top_k=3)

    schemes: list[dict[str, Any]] = []
    for meta, score, evidence_chunks in grouped:
        best_chunk_snippet = evidence_chunks[0]["text"] if evidence_chunks else meta["summary"]
        schemes.append(
            {
                "scheme_name": meta["scheme_name"],
                "summary": meta["summary"] or best_chunk_snippet,
                "benefit": meta["benefit"],
                "eligibility": meta["eligibility"],
                "required_documents": meta["required_documents"],
                "application_url": meta["application_url"],
                "relevance_score": round(float(score), 2),
            }
        )

    top_meta = grouped[0][0] if grouped else {}
    top_chunks = grouped[0][2] if grouped else []
    answer_summary = (
        top_chunks[0]["text"] if top_chunks else (schemes[0]["summary"] if schemes else "No matching scheme found.")
    )
    elig_hint = evaluate_eligibility_hint(clean_query, top_meta) if top_meta else None

    return {
        "query": clean_query,
        "schemes": schemes,
        "answer_summary": answer_summary,
        "is_eligible_hint": elig_hint,
    }


def _synthesize_grounded_llm_answer(
    query: str,
    context_blocks: list[str],
    language: str,
) -> tuple[str, str]:
    """
    Use available fast LLM (Groq -> Gemini -> OpenAI -> Ollama) to synthesize a
    concise, strictly citation-grounded answer from retrieved RAG chunks.
    """
    settings = get_settings()
    lang_label = "Telugu script (తెలుగు)" if language == "te" else "English"
    sys_prompt = (
        "You are an accurate Agricultural Government Schemes RAG Assistant.\n"
        "Answer the farmer's question strictly using ONLY the retrieved official scheme context below.\n"
        "Cite sources inline in brackets like [PM-KISAN § Eligibility & Exclusions].\n"
        "If the context does not contain a specific detail, say so clearly rather than guessing.\n"
        f"Respond concisely and clearly in {lang_label}."
    )
    user_prompt = (
        "Retrieved Official Knowledge Base Context:\n"
        + "\n\n".join(context_blocks)
        + f"\n\nFarmer Question: {query}"
    )

    if has_groq_key():
        try:
            from agent.llm_client import discover_groq_models

            api_key = settings.groq_api_key.strip()
            models = discover_groq_models(api_key, preferred_model=settings.groq_model)
            model_id = models[0]
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            }
            if "gpt-oss" in model_id.lower():
                payload["reasoning_effort"] = "low"
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=15.0,
            )
            if r.status_code == 200:
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if txt:
                    return txt, f"groq:{model_id}"
        except Exception:
            pass

    if has_gemini_key():
        try:
            from agent.llm_client import build_gemini_thinking_config, discover_gemini_models

            api_key = settings.gemini_api_key.strip()
            for model_name in discover_gemini_models(api_key)[:2]:
                gen_cfg: dict[str, Any] = {"temperature": 0.2}
                tc = build_gemini_thinking_config(model_name)
                if tc:
                    gen_cfg["thinkingConfig"] = tc
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                    params={"key": api_key},
                    json={
                        "systemInstruction": {"parts": [{"text": sys_prompt}]},
                        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                        "generationConfig": gen_cfg,
                    },
                    timeout=15.0,
                )
                if r.status_code == 200:
                    parts = ((r.json().get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
                    txt = "".join(str(p.get("text", "")) for p in parts if not p.get("thought")).strip()
                    if txt:
                        return txt, f"gemini:{model_name}"
        except Exception:
            pass

    if has_openai_key():
        try:
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openai_api_key.strip()}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.openai_model,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                },
                timeout=15.0,
            )
            if r.status_code == 200:
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if txt:
                    return txt, f"openai:{settings.openai_model}"
        except Exception:
            pass

    ollama_model = detect_ollama_model()
    if ollama_model:
        try:
            r = requests.post(
                f"{settings.ollama_base_url.rstrip('/')}/v1/chat/completions",
                headers={"Authorization": "Bearer ollama", "Content-Type": "application/json"},
                json={
                    "model": ollama_model,
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                },
                timeout=15.0,
            )
            if r.status_code == 200:
                txt = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if txt:
                    return txt, f"ollama:{ollama_model}"
        except Exception:
            pass

    return "", "extractive_grounded"


def ask_scheme_rag(
    query: str,
    farmer_profile: Optional[FarmerProfile] = None,
    language: str = "en",
    use_llm: bool = True,
    top_k: int = 5,
) -> dict[str, Any]:
    """
    Full Retrieval-Augmented Generation pipeline with chunk citations,
    optional farmer-profile eligibility filtering, and timing telemetry.
    """
    started = time.perf_counter()
    clean_query = (query or "").strip()
    if not clean_query:
        raise ValueError("RAG query cannot be empty.")

    t_ret0 = time.perf_counter()
    chunks = retrieve_chunks(clean_query, top_k=top_k)
    scheme_res = search_scheme(clean_query)
    retrieval_ms = round((time.perf_counter() - t_ret0) * 1000.0, 2)

    citations: list[str] = []
    context_blocks: list[str] = []
    for ch in chunks:
        cite = f"[{ch['scheme_name']} § {ch['section']}]"
        if cite not in citations:
            citations.append(cite)
        context_blocks.append(f"{cite}\n{ch['text']}")

    if farmer_profile is not None:
        elig = check_farmer_eligibility(farmer_profile)
        eligible_names = [e["scheme_name"] for e in elig["evaluations"] if e["status"] == "Eligible"]
        context_blocks.append(
            f"[Farmer Profile Assessment] Land={farmer_profile.land_acres} acres, "
            f"Tenant={farmer_profile.is_tenant_farmer}, Age={farmer_profile.age}, "
            f"Eligible schemes: {', '.join(eligible_names)}"
        )

    answer = ""
    gen_mode = "extractive_grounded"
    if use_llm and context_blocks:
        answer, gen_mode = _synthesize_grounded_llm_answer(clean_query, context_blocks, language)

    if not answer:
        # Clean deterministic grounded answer directly from top evidence chunks
        top_snippets = [f"• **{ch['scheme_name']} ({ch['section']})**: {ch['text'].split(':', 1)[-1].split('(Keywords:')[0].strip()}" for ch in chunks[:3]]
        answer = "\n\n".join(top_snippets)
        if scheme_res.get("is_eligible_hint"):
            answer += f"\n\n**Eligibility Note:** {scheme_res['is_eligible_hint']}"

    total_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "query": clean_query,
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": chunks,
        "schemes": scheme_res["schemes"],
        "is_eligible_hint": scheme_res.get("is_eligible_hint"),
        "retrieval_ms": retrieval_ms,
        "total_ms": total_ms,
        "generation_mode": gen_mode,
    }
