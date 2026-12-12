"""End-to-end tests for Member 1 AI Agent, Multi-Tool Orchestration, Safety & FastAPI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent.main_agent import SmartFarmerAgent
from api.app import app
from shared.exceptions import LLMConfigurationError


@pytest.fixture
def agent(monkeypatch) -> SmartFarmerAgent:
    monkeypatch.setenv("LLM_PROVIDER", "offline_tool_router")
    return SmartFarmerAgent()


def test_mandi_price_query(agent: SmartFarmerAgent):
    resp = agent.process_text("What is today's tomato price?", session_id="t1", include_audio=False)
    assert resp.detected_language == "en"
    assert any(t.tool_name == "get_mandi_prices" and t.success for t in resp.tool_calls)
    assert resp.response_text
    assert resp.response_text_telugu
    assert resp.response_text_english
    assert any(c["type"] == "mandi_prices" for c in resp.structured_cards)


def test_max_profit_mandi_query(agent: SmartFarmerAgent):
    resp = agent.process_text(
        "Which mandi gives maximum profit for 500 kg tomato from Guntur?",
        session_id="t2",
        include_audio=False,
    )
    assert any(t.tool_name == "calculate_best_mandi" and t.success for t in resp.tool_calls)
    best_card = next(c for c in resp.structured_cards if c["type"] == "best_mandi")
    comparison = best_card["data"]["comparison"]
    assert len(comparison) >= 2
    assert comparison[0]["estimated_net_profit"] >= comparison[1]["estimated_net_profit"]
    assert "net profit" in resp.response_text_english.lower()


def test_weather_query(agent: SmartFarmerAgent):
    resp = agent.process_text("Will it rain tomorrow in Vijayawada?", session_id="t3", include_audio=False)
    assert any(t.tool_name == "get_weather" and t.success for t in resp.tool_calls)
    assert any(c["type"] == "weather" for c in resp.structured_cards)


def test_gov_schemes_query(agent: SmartFarmerAgent):
    resp = agent.process_text("Am I eligible for PM-KISAN scheme?", session_id="t4", include_audio=False)
    assert any(t.tool_name == "search_scheme" and t.success for t in resp.tool_calls)
    assert "PM-KISAN" in resp.response_text_english


def test_follow_up_conversation_memory(agent: SmartFarmerAgent):
    agent.process_text("What is chilli price in Guntur?", session_id="t_mem", include_audio=False)
    follow_up = agent.process_text(
        "Which mandi gives maximum profit for 300 kg?",
        session_id="t_mem",
        include_audio=False,
    )
    best_trace = next(t for t in follow_up.tool_calls if t.tool_name == "calculate_best_mandi")
    assert best_trace.result["crop"] == "Chilli"
    assert best_trace.result["quantity_kg"] == 300.0


def test_fastapi_endpoints(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "offline_tool_router")
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert "calculate_best_mandi" in body["tools_registered"]
    assert set(body["tools_implementation_status"].keys()) == {
        "get_mandi_prices",
        "calculate_best_mandi",
        "get_weather",
        "search_scheme",
    }

    query_res = client.post(
        "/api/agent/query",
        json={
            "text": "Which mandi gives maximum profit for 400 kg paddy from Guntur?",
            "session_id": "api_test",
            "include_audio": False,
        },
    )
    assert query_res.status_code == 200
    data = query_res.json()["data"]
    assert data["response_text_telugu"]
    assert data["response_text_english"]
    assert any(t["tool_name"] == "calculate_best_mandi" for t in data["tool_calls"])

    # Confirm IoT routes are cleanly removed
    assert client.get("/api/iot/status/field_1").status_code == 404


def test_port_auto_fallback_when_port_is_busy():
    import socket
    from main import resolve_available_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen(1)
        busy_port = occupied.getsockname()[1]

        chosen = resolve_available_port("127.0.0.1", busy_port, allow_auto_fallback=True)
        assert chosen > busy_port


def test_dev_ssl_cert_generation(tmp_path):
    from main import ensure_dev_ssl_cert

    cert_file, key_file = ensure_dev_ssl_cert(cert_dir=tmp_path)
    assert cert_file.exists() and cert_file.read_text(encoding="utf-8").startswith("-----BEGIN CERTIFICATE-----")
    assert key_file.exists() and "PRIVATE KEY" in key_file.read_text(encoding="utf-8")

    # Second call reuses existing cached cert/key cleanly
    cert2, key2 = ensure_dev_ssl_cert(cert_dir=tmp_path)
    assert cert2 == cert_file and key2 == key_file


def test_real_llm_required_when_unconfigured(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9")
    real_agent = SmartFarmerAgent()
    with pytest.raises(LLMConfigurationError):
        real_agent.process_text("Why do tomato leaves curl?", session_id="no_key", include_audio=False)


def test_open_ended_llm_answering_and_tool_calling(monkeypatch):
    from agent.llm_client import _GROQ_MODELS_CACHE

    _GROQ_MODELS_CACHE.clear()
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-test")

    class _FakeResp:
        status_code = 200

        def __init__(self, payload: dict):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    monkeypatch.setattr(
        "agent.llm_client.requests.get",
        lambda *args, **kwargs: _FakeResp({"data": [{"id": "openai/gpt-oss-20b"}]}),
    )
    monkeypatch.setattr(
        "agent.llm_client.requests.post",
        lambda *args, **kwargs: _FakeResp(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": (
                                "Leaf curl in tomato is commonly caused by whitefly-transmitted Tomato Leaf Curl Virus (ToLCV). "
                                "Remove infected plants early and use yellow sticky traps or neem oil sprays."
                            ),
                        }
                    }
                ]
            }
        ),
    )
    llm_agent = SmartFarmerAgent()
    resp = llm_agent.process_text(
        "Why are my tomato plant leaves curling and how do I treat it?",
        session_id="open_ended",
        include_audio=False,
    )
    assert "whitefly" in resp.response_text.lower()
    assert resp.llm_provider == "groq:openai/gpt-oss-20b"


def test_gemini_rest_discovery_tool_calling_and_fallback(monkeypatch):
    from agent.llm_client import _GEMINI_MODELS_CACHE

    _GEMINI_MODELS_CACHE.clear()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-retired-model")

    class _MockHttpResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    def _mock_get(url, **kwargs):
        return _MockHttpResp(
            200,
            {
                "models": [
                    {
                        "name": "models/gemini-2.5-flash-tts",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/gemini-3-flash-preview",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                ]
            },
        )

    post_calls = []

    def _mock_post(url, **kwargs):
        post_calls.append(url)
        if len(post_calls) == 1:
            return _MockHttpResp(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "get_mandi_prices",
                                            "args": {"crop": "Tomato", "location": "Guntur"},
                                        }
                                    }
                                ]
                            }
                        }
                    ]
                },
            )
        return _MockHttpResp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thinking...", "thought": True},
                                {"text": "Today's Tomato modal price at Vijayawada Mandi is ₹2680 per quintal."},
                            ]
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr("agent.llm_client.requests.get", _mock_get)
    monkeypatch.setattr("agent.llm_client.requests.post", _mock_post)

    gemini_agent = SmartFarmerAgent()
    resp = gemini_agent.process_text("What is tomato rate today?", session_id="gem_test", include_audio=False)
    assert resp.llm_provider == "gemini:gemini-3-flash-preview"
    assert "internal thinking" not in resp.response_text
    assert "2680" in resp.response_text
    assert any(t.tool_name == "get_mandi_prices" and t.success for t in resp.tool_calls)


def test_step_by_step_scheme_eligibility_interview_and_memory(agent: SmartFarmerAgent):
    sid = "elig_interview_test"
    # Turn 1: Trigger overall eligibility check -> asks Q1 (own vs tenant)
    r1 = agent.process_text("Check which government schemes I am eligible for", session_id=sid, include_audio=False)
    assert r1.intent == "schemes_eligibility_interview"
    assert r1.interview_slot == "is_tenant_farmer"
    assert "tenant" in r1.response_text.lower()

    # Turn 2: Answer own land -> stores in memory & asks Q2 (land acres)
    r2 = agent.process_text("Own land", session_id=sid, include_audio=False)
    assert r2.interview_slot == "land_acres"
    assert "acres" in r2.response_text.lower()

    # Turn 3: Answer acres -> asks Q3 (age)
    r3 = agent.process_text("2.5 acres", session_id=sid, include_audio=False)
    assert r3.interview_slot == "age"
    assert "age" in r3.response_text.lower()

    # Turn 4: Answer age -> asks Q4 (irrigation water)
    r4 = agent.process_text("35 years", session_id=sid, include_audio=False)
    assert r4.interview_slot == "has_irrigation_source"
    assert "water" in r4.response_text.lower() or "borewell" in r4.response_text.lower()

    # Turn 5: Answer water -> asks Q5 (income tax)
    r5 = agent.process_text("Yes, Borewell", session_id=sid, include_audio=False)
    assert r5.interview_slot == "income_tax_payer"
    assert "tax" in r5.response_text.lower()

    # Turn 6: Answer tax = No -> stores in memory and outputs personalized schemes recommendation!
    r6 = agent.process_text("No, Not a tax payer", session_id=sid, include_audio=False)
    assert r6.intent == "schemes_eligibility_recommendation"
    assert r6.interview_slot is None
    assert any(c["type"] == "schemes_eligibility" for c in r6.structured_cards)
    assert "PM-KISAN" in r6.response_text_english
    stored = agent.memory.get_or_create(sid).context.eligibility_profile
    assert stored == {
        "is_tenant_farmer": False,
        "land_acres": 2.5,
        "age": 35,
        "has_irrigation_source": True,
        "income_tax_payer": False,
    }

    # Verify Telugu quick-reply chip strings cleanly complete all 5 slots as well
    sid_te = "elig_te_chips"
    t1 = agent.process_text("నాకు ఏ ప్రభుత్వ పథకాలు వస్తాయో వరుసగా అడిగి చెప్పండి", session_id=sid_te, language_hint="te", include_audio=False)
    assert t1.interview_slot == "is_tenant_farmer"
    t2 = agent.process_text("కౌలు రైతు (CCRC)", session_id=sid_te, language_hint="te", include_audio=False)
    assert t2.interview_slot == "land_acres"
    t3 = agent.process_text("0 ఎకరాలు (భూమి లేదు)", session_id=sid_te, language_hint="te", include_audio=False)
    assert t3.interview_slot == "age"
    t4 = agent.process_text("45 సంవత్సరాలు", session_id=sid_te, language_hint="te", include_audio=False)
    assert t4.interview_slot == "has_irrigation_source"
    t5 = agent.process_text("నీటి వసతి లేదు", session_id=sid_te, language_hint="te", include_audio=False)
    assert t5.interview_slot == "income_tax_payer"
    t6 = agent.process_text("లేదు, కట్టము", session_id=sid_te, language_hint="te", include_audio=False)
    assert t6.intent == "schemes_eligibility_recommendation"
    assert t6.interview_slot is None
    assert agent.memory.get_or_create(sid_te).context.eligibility_profile == {
        "is_tenant_farmer": True,
        "land_acres": 0.0,
        "age": 45,
        "has_irrigation_source": False,
        "income_tax_payer": False,
    }

