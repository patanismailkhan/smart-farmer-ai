# Smart Farmer AI — Team Integration Guide

This repository is structured so **Member 1**, **Member 2**, and **Member 3** can work in parallel on separate Git branches with **zero merge conflicts**.

## Branch Ownership

| Member | Branch | Owned Folders |
|---|---|---|
| **Member 1 (Voice + AI Agent + Integration Lead)** | `feature/voice-agent` | `voice/`, `agent/`, `api/`, `ui/`, `config/`, `shared/`, `main.py` |
| **Member 2 (Mandi + Weather + Profit)** | `feature/mandi-weather` | `tools/mandi/`, `tools/weather/` |
| **Member 3 (Gov Schemes RAG)** | `feature/schemes` | `tools/schemes/`, `knowledge_base/` |

---

## How Automatic Integration Works

Member 1's `agent/tool_registry.py` imports the 4 agreed functions directly:

1. `tools.mandi.mandi_prices.get_mandi_prices(crop: str, location: str = "Guntur") -> dict`
2. `tools.mandi.profit_calculator.calculate_best_mandi(crop: str, quantity_kg: float, farmer_location: str) -> dict`
3. `tools.weather.weather_api.get_weather(location: str) -> dict`
4. `tools.schemes.rag_pipeline.search_scheme(query: str) -> dict`

### Zero-Friction Plug-In Rules
- **Do NOT rename** those 4 functions or move those 4 files.
- **Return plain Python `dict`s** matching the Pydantic models in `shared/schemas.py`.
- While a teammate's function still raises `NotImplementedError`, Member 1's `ALLOW_DEMO_FALLBACK=true` setting seamlessly uses `agent/demo_tools.py` so the voice assistant can still be tested end-to-end.
- As soon as Member 2 or Member 3 replaces `raise NotImplementedError(...)` with real logic, `tool_registry.py` **automatically** executes the live function and switches that tool's badge from `stub_demo_fallback` to `live`!
- Before final demo/deployment, set `ALLOW_DEMO_FALLBACK=false` in `.env`.

---

## Quick Verification After Merging a Teammate's PR

Run the integration contract test suite:

```bash
python -m pytest tests/test_integration_contracts.py -v
```

Or check live tool status via API:

```bash
GET http://127.0.0.1:8000/api/health
```
Look at `tools_implementation_status` to verify which tools are `"live"`.
