"""
Smart Farmer AI — Unified Voice, Live Mandi Profit & Government Schemes Hub (Streamlit).

Integrates all 3 core systems seamlessly in one fast workspace:
  1. Voice & AI Hub: Telugu / English / Tanglish STT -> Open-ended LLM + Live Tool Calling
     -> Simultaneous Text + Structured Comparison Cards + Auto Text-to-Speech
  2. Live Mandi Prices & Max-Profit City Calculator: Today's live market rates (NaPanta / Agmarknet)
     + Live OSRM road distances + Itemized vehicle/handling charges -> Ranked Net Profit
  3. Government Farmer Schemes RAG: Hybrid Dense + BM25 vector search + Personalized Eligibility
     + Spoken/Written Bilingual Explanations
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import streamlit as st

from agent.main_agent import SmartFarmerAgent
from agent.tool_registry import get_tools_implementation_status
from config.api_keys import get_active_llm_provider
from config.settings import get_settings, save_env_key
from shared.exceptions import LLMConfigurationError
from tools.mandi.profit_calculator import calculate_best_mandi
from tools.schemes.rag_pipeline import ask_scheme_rag
from tools.schemes.scheme_recommendation import FarmerProfile, check_farmer_eligibility
from tools.schemes.scheme_retriever import list_all_schemes
from voice.language_detection import detect_language
from voice.speech_to_text import transcribe_audio
from voice.text_to_speech import synthesize_speech

st.set_page_config(
    page_title="Smart Farmer AI — Voice, Live Prices & Schemes",
    page_icon="🌾",
    layout="wide",
)

# Initialize session state cleanly
if "agent" not in st.session_state:
    st.session_state.agent = SmartFarmerAgent()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_audio_digest" not in st.session_state:
    st.session_state.last_audio_digest = None
if "session_id" not in st.session_state:
    st.session_state.session_id = "streamlit_user"
if "rag_history" not in st.session_state:
    st.session_state.rag_history = []
if "mandi_profit_result" not in st.session_state:
    st.session_state.mandi_profit_result = None


@st.cache_data(ttl=180)
def _cached_tool_status() -> dict[str, str]:
    return get_tools_implementation_status()


def _source_label(source: str) -> str:
    labels = {
        "teammate_agmarknet_dataset": "Uploaded Agmarknet Dataset + Route Optimizer",
        "napanta_live": "LIVE Today (NaPanta / APMC)",
        "agmarknet_ogd_live": "LIVE Today (Agmarknet OGD)",
        "offline_daily_benchmark": "Offline Daily Benchmark",
    }
    return labels.get(source, source)


def _render_structured_cards(cards: list[dict[str, Any]]) -> None:
    """Render live profit comparison tables, market rates, and scheme citations inside chat."""
    for card in cards or []:
        ctype = card.get("type")
        data = card.get("data") or {}
        if ctype == "best_mandi" and data:
            with st.container(border=True):
                st.markdown(
                    f"**Best Profit Route: {data.get('recommended_mandi', '')}** "
                    f"(`{_source_label(str(data.get('price_source', 'live')))}`)"
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Best Selling City", str(data.get("recommended_mandi", "-")))
                c2.metric("Est. Net Profit", f"₹{float(data.get('estimated_net_profit', 0)):,.0f}")
                c3.metric("Road Distance", f"{float(data.get('distance_km', 0)):.1f} km")
                c4.metric("Gain vs Local", f"+₹{float(data.get('profit_gain_over_local', 0)):,.0f}")
                rows = data.get("comparison") or []
                if rows:
                    st.dataframe(
                        [
                            {
                                "City / Mandi": r["mandi_name"],
                                "Date": r.get("arrival_date", ""),
                                "Dist (km)": r["distance_km"],
                                "Rate (₹/qtl)": r["selling_price_per_quintal"],
                                "Travel Cost (₹)": r["transport_cost"],
                                "Net Profit (₹)": r["estimated_net_profit"],
                            }
                            for r in rows
                        ],
                        width="stretch",
                        hide_index=True,
                    )
        elif ctype == "mandi_prices" and data.get("prices"):
            with st.container(border=True):
                st.markdown(
                    f"**Live Market Rates — {data.get('crop', '')}** "
                    f"(`{_source_label(str(data.get('source', 'live')))}`)"
                )
                st.dataframe(
                    [
                        {
                            "Mandi": p["mandi_name"],
                            "District": p.get("district", ""),
                            "Variety": p.get("variety", ""),
                            "Min (₹/qtl)": p.get("min_price", 0),
                            "Modal (₹/qtl)": p["modal_price"],
                            "Max (₹/qtl)": p.get("max_price", 0),
                            "Date": p.get("arrival_date", ""),
                        }
                        for p in data["prices"][:8]
                    ],
                    width="stretch",
                    hide_index=True,
                )
        elif ctype == "schemes" and data.get("schemes"):
            with st.container(border=True):
                st.markdown("**Matched Government Farmer Schemes (RAG)**")
                for s in data["schemes"][:3]:
                    portal = s.get("application_url") or ""
                    line = f"- **{s.get('scheme_name', '')}**: {s.get('benefit', '')}"
                    if portal:
                        line += f" ([Apply Portal]({portal}))"
                    st.markdown(line)


# ==========================================
# Sidebar: Shared Farmer Context, AI & Profile
# ==========================================
with st.sidebar:
    st.header("Farmer Context & Settings")
    active_provider = get_active_llm_provider()
    if active_provider == "unconfigured":
        st.warning("AI Brain not active yet. Add a Gemini or Groq key below.")
    else:
        st.success(f"AI Active: {active_provider.upper()} (auto-failover)")

    lang_choice = st.selectbox(
        "Voice & Reply Language",
        options=[
            "Auto (Telugu / English / Tanglish)",
            "Tanglish (Telugu + English)",
            "Telugu (తెలుగు)",
            "English",
        ],
        index=0,
    )
    stt_lang = (
        "tanglish"
        if lang_choice.startswith("Tanglish")
        else ("te" if lang_choice.startswith("Telugu") else ("en" if lang_choice == "English" else None))
    )
    lang_hint = "te" if stt_lang in ("te", "tanglish") else ("en" if stt_lang == "en" else None)
    effective_lang = "te" if lang_hint == "te" else "en"

    farmer_location = st.text_input("Current City (Location A)", value="Guntur")
    speak_reply = st.checkbox("Speak Answers Aloud (TTS)", value=True)

    with st.expander("Farm Profile (Used for Schemes Eligibility)", expanded=False):
        is_tenant = st.checkbox("Tenant Farmer (CCRC / Lease)", value=False)
        land_acres = st.number_input("Cultivable Land (Acres)", min_value=0.0, max_value=100.0, value=2.5, step=0.5)
        farmer_age = st.slider("Farmer Age", min_value=18, max_value=85, value=35)
        has_water = st.checkbox("Has Borewell / Canal Water", value=True)
        tax_payer = st.checkbox("Income Tax Payer", value=False)

    profile = FarmerProfile(
        land_acres=land_acres,
        is_tenant_farmer=is_tenant,
        age=farmer_age,
        has_irrigation_source=has_water,
        income_tax_payer=tax_payer,
    )

    with st.expander("API Keys (.env)", expanded=(active_provider == "unconfigured")):
        gemini_in = st.text_input("Gemini API Key", type="password", placeholder="Keep existing")
        groq_in = st.text_input("Groq API Key", type="password", placeholder="Keep existing")
        openai_in = st.text_input("OpenAI API Key", type="password", placeholder="Keep existing")
        if st.button("Save & Activate AI"):
            saved_any = False
            if gemini_in.strip():
                save_env_key("GEMINI_API_KEY", gemini_in.strip())
                saved_any = True
            if groq_in.strip():
                save_env_key("GROQ_API_KEY", groq_in.strip())
                saved_any = True
            if openai_in.strip():
                save_env_key("OPENAI_API_KEY", openai_in.strip())
                saved_any = True
            if saved_any:
                save_env_key("LLM_PROVIDER", "auto")
                st.success("Saved to .env!")
                st.rerun()
            else:
                st.info("Enter a new key above to update.")

    with st.expander("Integrated Tool Status"):
        tool_status = _cached_tool_status()
        for t_name, t_state in tool_status.items():
            badge = "LIVE" if t_state == "live" else "Demo Simulator"
            st.write(f"- `{t_name}`: **{badge}**")
        if st.button("Refresh Tool Check"):
            _cached_tool_status.clear()
            st.rerun()

    if st.button("Clear Voice Chat"):
        st.session_state.agent.memory.clear_session(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()


# ==========================================
# Unified Header & Module Navigation
# ==========================================
st.title("🌾 Smart Farmer AI — Unified Assistant")
st.caption(
    "Integrated 3-Pillar Platform: Multilingual Voice AI (Telugu / English / Tanglish) · "
    "Live Daily Mandi Prices & Max-Profit Routing · Hybrid Schemes RAG"
)

active_module = st.radio(
    "Workspace",
    options=[
        "🎙️ Voice & AI Hub",
        "💰 Live Mandi Prices & Max Profit",
        "🏛️ Farmer Schemes RAG",
    ],
    horizontal=True,
    label_visibility="collapsed",
)


# ==========================================
# MODULE 1: Voice & AI Hub
# ==========================================
def _handle_user_query(
    user_text: str,
    explicit_lang: str | None = None,
    stt_meta: str | None = None,
) -> None:
    st.session_state.messages.append({"role": "user", "text": user_text, "stt_meta": stt_meta})
    with st.chat_message("user"):
        if stt_meta:
            st.caption(stt_meta)
        st.markdown(user_text)

    with st.chat_message("assistant"):
        with st.spinner("Thinking & querying live agricultural tools..."):
            try:
                resp = st.session_state.agent.process_text(
                    text=user_text,
                    session_id=st.session_state.session_id,
                    language_hint=explicit_lang or lang_hint,  # type: ignore[arg-type]
                    farmer_location=farmer_location or "Guntur",
                    include_audio=False,
                )
            except LLMConfigurationError as exc:
                err_msg = str(exc)
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "text": err_msg})
                return
            except Exception as exc:
                err_msg = f"Error processing request: {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "text": err_msg})
                return

            st.markdown(resp.response_text)
            if resp.structured_cards:
                _render_structured_cards(resp.structured_cards)

            tool_names = [f"{t.tool_name} ({t.source})" for t in resp.tool_calls]
            meta_line = f"{resp.language_label} · {resp.llm_provider} · {resp.latency_ms:.0f} ms"
            if tool_names:
                meta_line += " · Tools: " + ", ".join(tool_names)
            st.caption(meta_line)

            serialized_tools = [t.model_dump() for t in resp.tool_calls]
            if serialized_tools:
                with st.expander("Tool Integration Trace"):
                    for tc in serialized_tools:
                        st.json(tc)

            audio_bytes = None
            if speak_reply:
                with st.spinner("Generating voice audio..."):
                    tts_res = synthesize_speech(resp.response_text, language=resp.detected_language)
                if tts_res.success and tts_res.audio_path and Path(tts_res.audio_path).exists():
                    audio_bytes = Path(tts_res.audio_path).read_bytes()
                    st.audio(audio_bytes, format="audio/mp3", autoplay=True)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "text": resp.response_text,
                    "meta": meta_line,
                    "cards": resp.structured_cards,
                    "tool_calls": serialized_tools,
                    "audio_bytes": audio_bytes,
                }
            )


if active_module == "🎙️ Voice & AI Hub":
    sample_prompts = [
        f"Where should I sell 500 kg Tomato from {farmer_location or 'Guntur'} for maximum profit?",
        f"Today's live Onion prices near {farmer_location or 'Guntur'}",
        "Am I eligible for PM-KISAN and Rythu Bharosa schemes?",
        "టమాటా పంటలో ఆకు ముడత నివారణకు ఏమి చేయాలి?",
    ]
    p_cols = st.columns(4)
    clicked_prompt = None
    for idx, sp in enumerate(sample_prompts):
        if p_cols[idx].button(sp[:38] + "...", key=f"voice_sample_{idx}", width="stretch"):
            clicked_prompt = sp

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("stt_meta"):
                st.caption(msg["stt_meta"])
            st.markdown(msg["text"])
            if msg.get("cards"):
                _render_structured_cards(msg["cards"])
            if msg.get("meta"):
                st.caption(msg["meta"])
            if msg.get("tool_calls"):
                with st.expander("Tool Integration Trace"):
                    for tc in msg["tool_calls"]:
                        st.json(tc)
            if msg.get("audio_bytes"):
                st.audio(msg["audio_bytes"], format="audio/mp3", autoplay=False)

    recorded_audio = st.audio_input("🎤 Speak in Telugu, English, or Tanglish")
    if recorded_audio is not None:
        raw_bytes = recorded_audio.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if raw_bytes and digest != st.session_state.last_audio_digest:
            st.session_state.last_audio_digest = digest
            settings = get_settings()
            temp_wav = settings.audio_cache_dir / f"mic_{digest[:10]}.wav"
            temp_wav.write_bytes(raw_bytes)
            try:
                t_stt = time.perf_counter()
                with st.spinner("Recognizing Telugu / English / Tanglish speech..."):
                    stt = transcribe_audio(temp_wav, language=stt_lang)
                stt_sec = time.perf_counter() - t_stt

                if not stt.text:
                    st.warning("Could not recognize clear speech. Please speak closer to the microphone.")
                else:
                    detected = detect_language(
                        stt.text,
                        stt_language=stt.language,
                        stt_probability=stt.language_probability,
                        language_hint=lang_hint,  # type: ignore[arg-type]
                    )
                    stt_info = f"🎙️ Recognized in {stt_sec:.1f}s ({detected.label}, {stt.backend})"
                    _handle_user_query(stt.text, explicit_lang=detected.code, stt_meta=stt_info)
            finally:
                if temp_wav.exists():
                    temp_wav.unlink(missing_ok=True)

    if clicked_prompt:
        _handle_user_query(clicked_prompt)

    typed_query = st.chat_input("Ask about live mandi prices, max profit, schemes, weather, or farming...")
    if typed_query:
        _handle_user_query(typed_query)


# ==========================================
# MODULE 2: Live Mandi Prices & Max Profit
# ==========================================
elif active_module == "💰 Live Mandi Prices & Max Profit":
    st.subheader("Live Daily Vegetable & Crop Market Optimizer")
    st.caption(
        "Fetches today's real market prices (NaPanta / Agmarknet), measures highway road distances from your "
        "Location A (OSRM), deducts vehicle freight, hamali, tolls & weighing charges, and identifies the highest-profit city."
    )

    veg_options = [
        "Tomato", "Onion", "Potato", "Brinjal", "Bhindi",
        "Green Chilli", "Cabbage", "Cauliflower", "Bitter Gourd",
        "Bottle Gourd", "Banana", "Carrot", "Chilli", "Paddy",
        "Cotton", "Maize", "Groundnut", "Turmeric", "Custom...",
    ]
    c1, c2, c3, c4 = st.columns([2, 2, 1.5, 1.5])
    selected_veg = c1.selectbox("Vegetable / Crop", options=veg_options, index=0)
    if selected_veg == "Custom...":
        crop_input = c1.text_input("Enter Crop Name (Telugu/Tanglish/English)", value="Tomato")
    else:
        crop_input = selected_veg
    origin_input = c2.text_input("Your Starting City (Location A)", value=farmer_location or "Guntur")
    qty_input = c3.number_input("Harvest Quantity (kg)", min_value=50.0, max_value=50000.0, value=500.0, step=50.0)
    round_trip_in = c4.checkbox("Include Return Trip Cost", value=False, help="Double road distance when paying two-way charter")

    calc_clicked = st.button("🚀 Calculate Best City & Max Net Profit", type="primary", width="stretch")
    if calc_clicked or st.session_state.mandi_profit_result is None:
        with st.spinner(f"Running teammates' price & route engine for {crop_input} from {origin_input}..."):
            try:
                st.session_state.mandi_profit_result = calculate_best_mandi(
                    crop=crop_input,
                    quantity_kg=float(qty_input),
                    farmer_location=origin_input,
                    round_trip=bool(round_trip_in),
                )
            except Exception as exc:
                st.error(f"Could not compute mandi profit: {exc}")

    res = st.session_state.mandi_profit_result
    if res:
        st.success(
            f"Top Profit Choice for **{res['quantity_kg']:.0f} kg {res['crop']}** from **{res['farmer_location']}**: "
            f"**{res['recommended_mandi']}** (`{_source_label(res['price_source'])}`)"
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best City to Sell", res["recommended_mandi"], f"{res['distance_km']:.1f} km away")
        k2.metric(
            "Estimated Net Profit",
            f"₹{res['estimated_net_profit']:,.0f}",
            f"+₹{res['profit_gain_over_local']:,.0f} vs nearest",
        )
        k3.metric("Modal Price", f"₹{res['selling_price']:,.0f} / qtl", f"Gross ₹{res['gross_revenue']:,.0f}")
        k4.metric("Total Listed Expenses", f"₹{res['transport_cost']:,.0f}", f"Local: {res.get('local_reference_mandi', '-')}")

        tb = res.get("transport_breakdown") or {}
        if tb:
            with st.expander(f"Itemized Travelling & Expense Breakdown ({tb.get('vehicle_type', 'Transport')})", expanded=True):
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Vehicle & Drive", f"{tb.get('travel_duration_min', 0):.0f} min", tb.get("vehicle_type", ""))
                b2.metric("Road Freight", f"₹{tb.get('freight_cost', 0):,.0f}", f"₹{tb.get('cost_per_km', 0):.0f}/km")
                b3.metric("Loading/Weighing", f"₹{tb.get('loading_unloading_cost', 0) + tb.get('mandi_weighing_fee', 0):,.0f}")
                b4.metric("Other / Labour", f"₹{tb.get('labour_cost', 0) + tb.get('other_cost', 0):,.0f}")

        comp = res.get("comparison") or []
        if comp:
            st.markdown("### Nearby Market Comparison (Ranked Highest Net Profit First)")
            st.dataframe(
                [
                    {
                        "Rank": i + 1,
                        "City / Mandi": r["mandi_name"],
                        "District": r.get("district", ""),
                        "State": r.get("state", ""),
                        "Reported Date": r.get("arrival_date", ""),
                        "Daily Change": r.get("price_change", ""),
                        "Distance (km)": r["distance_km"],
                        "Drive (min)": r.get("travel_duration_min", 0),
                        "Route Source": r.get("distance_source", ""),
                        "Modal Price (₹/qtl)": r["selling_price_per_quintal"],
                        "Gross Revenue (₹)": r["gross_revenue"],
                        "Travel Charges (₹)": r["transport_cost"],
                        "Est. Net Profit (₹)": r["estimated_net_profit"],
                    }
                    for i, r in enumerate(comp)
                ],
                width="stretch",
                hide_index=True,
            )

            chart_rows = [
                {
                    "City": r["mandi_name"],
                    "Net Profit (₹)": r["estimated_net_profit"],
                    "Travel Charges (₹)": r["transport_cost"],
                }
                for r in comp[:8]
            ]
            st.markdown("### Net Profit vs Travelling Charges by City")
            st.bar_chart(chart_rows, x="City", y=["Net Profit (₹)", "Travel Charges (₹)"])

        # Voice bridge for Price Optimization
        if st.button("🔊 Speak Profit Summary Aloud (Voice Integration)", width="stretch"):
            if effective_lang == "te":
                summary_line = (
                    f"{res['farmer_location']} నుండి {res['quantity_kg']:.0f} కిలోల {res['crop']} అమ్మితే "
                    f"{res['recommended_mandi']} లో గరిష్టంగా {res['estimated_net_profit']:.0f} రూపాయల నికర లాభం వస్తుంది. "
                    f"దూరం {res['distance_km']:.1f} కిలోమీటర్లు, రవాణా ఖర్చు {res['transport_cost']:.0f} రూపాయలు."
                )
            else:
                summary_line = (
                    f"For {res['quantity_kg']:.0f} kg of {res['crop']} from {res['farmer_location']}, "
                    f"selling at {res['recommended_mandi']} earns the highest net profit of "
                    f"{res['estimated_net_profit']:.0f} rupees after {res['transport_cost']:.0f} rupees "
                    f"in travel and handling charges over {res['distance_km']:.1f} kilometers."
                )
            st.info(summary_line)
            tts_out = synthesize_speech(summary_line, language=effective_lang)
            if tts_out.success and tts_out.audio_path and Path(tts_out.audio_path).exists():
                st.audio(Path(tts_out.audio_path).read_bytes(), format="audio/mp3", autoplay=True)


# ==========================================
# MODULE 3: Farmer Schemes RAG & Eligibility
# ==========================================
elif active_module == "🏛️ Farmer Schemes RAG":
    st.subheader("Government Farmer Schemes — Hybrid Vector RAG & Eligibility")
    tab_rag, tab_elig, tab_compare = st.tabs([
        "🔍 Ask Schemes RAG",
        "✅ Eligibility & Benefit Finder",
        "📋 All 10 Schemes",
    ])

    with tab_rag:
        use_llm_rag = st.checkbox("Synthesize Grounded LLM Answer", value=True, key="unified_rag_llm")
        quick_cols = st.columns(4)
        sample_qs = [
            "Am I eligible for PM-KISAN and what documents are needed?",
            "కౌలు రైతులకు ఏ ప్రభుత్వ పథకాలు వస్తాయి?",
            "How much subsidy is given for solar water pumps under PM-KUSUM?",
            "Within how many hours should I report PMFBY rain crop damage?",
        ]
        selected_q = None
        for idx, sq in enumerate(sample_qs):
            if quick_cols[idx].button(sq[:38] + "...", key=f"rag_sq_{idx}", width="stretch"):
                selected_q = sq

        for idx, item in enumerate(st.session_state.rag_history):
            with st.chat_message("user"):
                st.markdown(item["query"])
            with st.chat_message("assistant"):
                st.markdown(item["answer"])
                st.caption(
                    f"Mode: `{item['generation_mode']}` · Retrieval: `{item['retrieval_ms']} ms` · Total: `{item['total_ms']} ms`"
                )
                if item["citations"]:
                    st.caption("Sources: " + " | ".join(item["citations"]))

        user_q = st.chat_input("Ask any question about farmer government schemes...", key="rag_chat_input")
        query_to_run = selected_q or user_q
        if query_to_run:
            with st.chat_message("user"):
                st.markdown(query_to_run)
            with st.chat_message("assistant"):
                with st.spinner("Searching scheme knowledge base & generating answer..."):
                    rag_res = ask_scheme_rag(
                        query=query_to_run,
                        farmer_profile=profile,
                        language=effective_lang,
                        use_llm=use_llm_rag,
                    )
                st.markdown(rag_res["answer"])
                st.caption(
                    f"Mode: `{rag_res['generation_mode']}` · Retrieval: `{rag_res['retrieval_ms']} ms` · Total: `{rag_res['total_ms']} ms`"
                )
                if rag_res["citations"]:
                    st.caption("Sources: " + " | ".join(rag_res["citations"]))
                if speak_reply:
                    tts_rag = synthesize_speech(rag_res["answer"], language=effective_lang)
                    if tts_rag.success and tts_rag.audio_path and Path(tts_rag.audio_path).exists():
                        st.audio(Path(tts_rag.audio_path).read_bytes(), format="audio/mp3", autoplay=True)

                st.session_state.rag_history.append(
                    {
                        "query": query_to_run,
                        "answer": rag_res["answer"],
                        "citations": rag_res["citations"],
                        "retrieval_ms": rag_res["retrieval_ms"],
                        "total_ms": rag_res["total_ms"],
                        "generation_mode": rag_res["generation_mode"],
                    }
                )

    with tab_elig:
        elig = check_farmer_eligibility(profile)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Eligible Schemes", elig["eligible_count"])
        m2.metric("Conditional", elig["conditional_count"])
        m3.metric("Direct Income / Yr", f"₹{elig['estimated_annual_direct_income_inr']:,.0f}")
        m4.metric("Subsidy & Credit Cap", f"₹{elig['estimated_subsidy_and_credit_potential_inr']:,.0f}")
        st.info("Unified Master Document Checklist: **" + " · ".join(elig["unified_document_checklist"]) + "**")
        st.dataframe(
            [
                {
                    "Scheme": e["scheme_name"],
                    "Status": e["status"],
                    "Category": e["category"],
                    "Benefit": e["benefit"],
                    "Evaluation Reason": e["reason"],
                    "Portal": e["application_url"],
                }
                for e in elig["evaluations"]
            ],
            width="stretch",
            hide_index=True,
        )

    with tab_compare:
        all_schemes = list_all_schemes()
        st.dataframe(
            [
                {
                    "Scheme": s["scheme_name"],
                    "Category": s["category"],
                    "Tenant Eligible": "Yes" if s["tenant_eligible"] else "No",
                    "Age Limit": f"{s['min_age']}-{s['max_age']}",
                    "Key Benefit": s["benefit"],
                    "Helpline": s["helpline"],
                    "Official Portal": s["application_url"],
                }
                for s in all_schemes
            ],
            width="stretch",
            hide_index=True,
        )
