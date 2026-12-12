"""
Smart Farmer AI — High-Performance Government Schemes RAG Explorer (Streamlit).

Features:
  1. Ask Schemes RAG (English, Telugu, Tanglish) with citation-backed answers & latency telemetry
  2. Personalized Farmer Eligibility Checker & Benefit Stacking Calculator + Unified Document Checklist
  3. Complete 10-Scheme Comparison Table
"""

from __future__ import annotations

import streamlit as st

from tools.schemes.rag_pipeline import ask_scheme_rag
from tools.schemes.scheme_recommendation import FarmerProfile, check_farmer_eligibility
from tools.schemes.scheme_retriever import list_all_schemes

st.set_page_config(page_title="Farmer Schemes RAG System", page_icon="🏛️", layout="wide")

st.title("🏛️ Smart Farmer Government Schemes — RAG Assistant")
st.caption("Hybrid Dense + BM25 Vector RAG · Bilingual (English / Telugu) · Personalized Eligibility & Document Checklist")

# Sidebar: Farmer Profile & RAG Settings
with st.sidebar:
    st.header("RAG & Farmer Profile")
    reply_lang = st.selectbox("Answer Language", ["English", "Telugu (తెలుగు)"], index=0)
    lang_code = "te" if reply_lang.startswith("Telugu") else "en"
    use_llm = st.checkbox("Synthesize Grounded LLM Answer", value=True)

    st.divider()
    st.subheader("Your Farm Profile")
    is_tenant = st.checkbox("Tenant Farmer (CCRC / Lease)", value=False)
    land_acres = st.number_input("Cultivable Land (Acres)", min_value=0.0, max_value=100.0, value=2.5, step=0.5)
    farmer_age = st.slider("Farmer Age", min_value=18, max_value=85, value=35)
    has_water = st.checkbox("Has Borewell / Canal Water Source", value=True)
    tax_payer = st.checkbox("Income Tax Payer", value=False)

profile = FarmerProfile(
    land_acres=land_acres,
    is_tenant_farmer=is_tenant,
    age=farmer_age,
    has_irrigation_source=has_water,
    income_tax_payer=tax_payer,
)

tab_rag, tab_elig, tab_compare = st.tabs([
    "🔍 Ask Schemes RAG",
    "✅ Eligibility & Benefit Finder",
    "📋 All 10 Schemes",
])

with tab_rag:
    st.subheader("Ask About Any Farmer Scheme, Subsidy, Loan, or Document")
    quick_cols = st.columns(4)
    sample_qs = [
        "Am I eligible for PM-KISAN and what documents are needed?",
        "కౌలు రైతులకు ఏ ప్రభుత్వ పథకాలు వస్తాయి?",
        "How much subsidy is given for solar water pumps under PM-KUSUM?",
        "Within how many hours should I report PMFBY rain crop damage?",
    ]
    selected_q = None
    for idx, sq in enumerate(sample_qs):
        if quick_cols[idx].button(sq[:38] + "...", key=f"sq_{idx}", use_container_width=True):
            selected_q = sq

    user_q = st.chat_input("Ask any question about government farmer schemes...")
    query_to_run = selected_q or user_q

    if "rag_history" not in st.session_state:
        st.session_state.rag_history = []

    for item in st.session_state.rag_history:
        with st.chat_message("user"):
            st.markdown(item["query"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            st.caption(
                f"Mode: `{item['generation_mode']}` · Retrieval: `{item['retrieval_ms']} ms` · Total: `{item['total_ms']} ms`"
            )
            if item["citations"]:
                st.caption("Sources: " + " | ".join(item["citations"]))

    if query_to_run:
        with st.chat_message("user"):
            st.markdown(query_to_run)
        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base & generating grounded answer..."):
                rag_res = ask_scheme_rag(
                    query=query_to_run,
                    farmer_profile=profile,
                    language=lang_code,
                    use_llm=use_llm,
                )
            st.markdown(rag_res["answer"])
            st.caption(
                f"Mode: `{rag_res['generation_mode']}` · Retrieval: `{rag_res['retrieval_ms']} ms` · Total: `{rag_res['total_ms']} ms`"
            )
            if rag_res["citations"]:
                st.caption("Sources: " + " | ".join(rag_res["citations"]))

            with st.expander("Inspect Retrieved Evidence Chunks & Hybrid Scores"):
                for ch in rag_res["retrieved_chunks"]:
                    st.markdown(
                        f"**{ch['scheme_name']} — {ch['section']}** "
                        f"(Score: `{ch['score']}` | Dense: `{ch['dense_score']}` | BM25: `{ch['bm25_score']}`)"
                    )
                    st.write(ch["text"])
                    st.divider()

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
    st.subheader("Personalized Eligibility & Stackable Benefit Calculator")
    elig = check_farmer_eligibility(profile)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Eligible Schemes", elig["eligible_count"])
    m2.metric("Conditional", elig["conditional_count"])
    m3.metric("Direct Income / Yr", f"₹{elig['estimated_annual_direct_income_inr']:,.0f}")
    m4.metric("Subsidy & Credit Cap", f"₹{elig['estimated_subsidy_and_credit_potential_inr']:,.0f}")

    st.markdown("### Unified Master Document Checklist (For All Eligible Schemes)")
    st.info("Keep these documents ready once to apply across all eligible programs: **" + " · ".join(elig["unified_document_checklist"]) + "**")

    st.markdown("### Scheme-by-Scheme Evaluation")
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
        use_container_width=True,
        hide_index=True,
    )

with tab_compare:
    st.subheader("Complete Indexed Knowledge Base (10 Schemes)")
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
        use_container_width=True,
        hide_index=True,
    )
