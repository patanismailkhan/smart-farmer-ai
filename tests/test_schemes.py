"""Comprehensive tests for the High-Performance Farmer Schemes Hybrid RAG System."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from agent.tool_registry import get_tools_implementation_status
from api.app import app
from shared.schemas import SchemeSearchResult
from tools.schemes.rag_pipeline import ask_scheme_rag, search_scheme
from tools.schemes.scheme_recommendation import FarmerProfile, check_farmer_eligibility
from tools.schemes.scheme_retriever import list_all_schemes, retrieve_chunks
from tools.schemes.vector_store import ChunkDocument, HybridVectorStore


def test_knowledge_base_has_10_schemes():
    schemes = list_all_schemes()
    assert len(schemes) >= 10
    ids = {s["scheme_id"] for s in schemes}
    assert {"pm_kisan", "pmfby", "rythu_bharosa_annadata", "pm_kusum", "kisan_credit_card"}.issubset(ids)


def test_hybrid_vector_store_cache_roundtrip(tmp_path: Path):
    store = HybridVectorStore()
    chunks = [
        ChunkDocument(
            chunk_id="c1",
            scheme_id="pm_kisan",
            scheme_name="PM-KISAN",
            section="Benefits",
            text="PM-KISAN provides ₹6,000 per year in three installments.",
        ),
        ChunkDocument(
            chunk_id="c2",
            scheme_id="pm_kusum",
            scheme_name="PM-KUSUM",
            section="Benefits",
            text="PM-KUSUM offers 60% subsidy for solar water pumps.",
        ),
    ]
    store.add_chunks(chunks, fingerprint="fp_abc")
    store.save_cache(tmp_path)

    reloaded = HybridVectorStore()
    assert reloaded.load_cache(tmp_path, expected_fingerprint="fp_abc") is True
    assert reloaded.load_cache(tmp_path, expected_fingerprint="wrong_fp") is False
    hits = reloaded.hybrid_search("solar water pump subsidy", top_k=1)
    assert hits[0].chunk.scheme_id == "pm_kusum"


def test_bilingual_chunk_retrieval_accuracy_and_speed():
    # Warm the index once, then benchmark retrieval latency
    retrieve_chunks("PM-KISAN", top_k=3)

    queries = [
        ("Am I eligible for PM-KISAN and what documents are required?", "pm_kisan"),
        ("Within how many hours must rain crop damage be reported in PMFBY?", "pmfby"),
        ("60 percent subsidy for solar agricultural water pump borewell", "pm_kusum"),
        ("4% effective interest crop loan up to 3 lakh", "kisan_credit_card"),
        ("drip irrigation 55% to 90% subsidy tomato chilli", "pmksy_micro_irrigation"),
        ("3000 per month farmer pension age 18 to 40", "pm_kmy_pension"),
        ("కౌలు రైతులకు రైతు భరోసా పథకం వస్తుందా?", "rythu_bharosa_annadata"),
        ("సోలార్ పంపు సబ్సిడీ వివరాలు", "pm_kusum"),
    ]
    t0 = time.perf_counter()
    for q, expected_id in queries:
        res = search_scheme(q)
        parsed = SchemeSearchResult(**res)
        assert len(parsed.schemes) >= 1
        top_schemes = [s.scheme_name for s in parsed.schemes]
        chunks = retrieve_chunks(q, top_k=3)
        matched_ids = {c["scheme_id"] for c in chunks}
        assert expected_id in matched_ids or any(expected_id.replace("_", "-") in n.lower() for n in top_schemes), (
            f"Query {q!r} expected {expected_id}, got chunks={matched_ids}, schemes={top_schemes}"
        )
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / len(queries)
    assert avg_ms < 100.0, f"RAG retrieval averaged {avg_ms:.1f} ms (expected < 100 ms)"


def test_farmer_eligibility_landowner_vs_tenant_vs_age():
    # Small landowner age 35 -> eligible for PM-KISAN and PM-KMY pension
    owner = check_farmer_eligibility(FarmerProfile(land_acres=2.5, is_tenant_farmer=False, age=35))
    owner_status = {e["scheme_id"]: e["status"] for e in owner["evaluations"]}
    assert owner_status["pm_kisan"] == "Eligible"
    assert owner_status["pm_kmy_pension"] == "Eligible"
    assert owner["estimated_annual_direct_income_inr"] >= 20000
    assert "Aadhaar Card" in owner["unified_document_checklist"]

    # Tenant farmer -> excluded from PM-KISAN & PM-KMY, eligible for Rythu Bharosa, PMFBY, KCC
    tenant = check_farmer_eligibility(FarmerProfile(land_acres=2.0, is_tenant_farmer=True, age=32))
    tenant_status = {e["scheme_id"]: e["status"] for e in tenant["evaluations"]}
    assert tenant_status["pm_kisan"] == "Not Eligible"
    assert tenant_status["pm_kmy_pension"] == "Not Eligible"
    assert tenant_status["rythu_bharosa_annadata"] == "Eligible"
    assert tenant_status["pmfby"] == "Eligible"
    assert tenant_status["kisan_credit_card"] == "Eligible"

    # Older landowner (age 55) or taxpayer -> excluded from pension / PM-KISAN
    senior_tax = check_farmer_eligibility(FarmerProfile(land_acres=3.0, age=55, income_tax_payer=True))
    st_status = {e["scheme_id"]: e["status"] for e in senior_tax["evaluations"]}
    assert st_status["pm_kisan"] == "Not Eligible"
    assert st_status["pm_kmy_pension"] == "Not Eligible"


def test_ask_scheme_rag_extractive_and_tool_live_status():
    rag = ask_scheme_rag(
        "What documents are needed for PM-KISAN?",
        farmer_profile=FarmerProfile(land_acres=2.0, is_tenant_farmer=False, age=30),
        language="en",
        use_llm=False,
    )
    assert rag["generation_mode"] == "extractive_grounded"
    assert "Aadhaar" in rag["answer"]
    assert len(rag["citations"]) >= 1
    assert rag["retrieval_ms"] < 150.0

    # Member 1 tool registry should automatically detect search_scheme as LIVE!
    status = get_tools_implementation_status()
    assert status["search_scheme"] == "live"


def test_schemes_fastapi_endpoints():
    client = TestClient(app)

    r_list = client.get("/api/schemes/list")
    assert r_list.status_code == 200
    assert r_list.json()["count"] >= 10

    r_elig = client.post(
        "/api/schemes/eligibility",
        json={"land_acres": 2.0, "is_tenant_farmer": True, "age": 30},
    )
    assert r_elig.status_code == 200
    assert r_elig.json()["data"]["eligible_count"] >= 5

    r_ask = client.post(
        "/api/schemes/ask",
        json={"query": "What is Kisan Credit Card effective interest rate?", "use_llm": False},
    )
    assert r_ask.status_code == 200
    assert "4%" in r_ask.json()["data"]["answer"]
