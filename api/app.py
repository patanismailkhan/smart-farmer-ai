"""FastAPI entrypoint serving the REST API and the Voice + Text Web UI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agent.tool_registry import TOOL_SPECS, get_tools_implementation_status
from api.routes.agent_routes import router as agent_router
from api.routes.mandi_routes import router as mandi_router
from api.routes.schemes_routes import router as schemes_router
from api.routes.voice_routes import router as voice_router
from api.routes.weather_routes import router as weather_router
from config.api_keys import get_active_llm_provider, masked_key_status
from config.settings import get_settings
from shared.api_models import HealthResponse

UI_INDEX = Path(__file__).resolve().parent.parent / "ui" / "index.html"


class FarmerProfilePayload(BaseModel):
    farmer_name: str = "Ramesh"
    village_city: str = "Guntur"
    land_acres: float = 2.5
    primary_crop: str = "Paddy(Common)"
    is_tenant_farmer: bool = False
    has_irrigation_source: bool = True


def create_app() -> FastAPI:
    settings = get_settings()
    settings.ensure_directories()

    app = FastAPI(
        title="Smart Farmer AI — Voice-First Agricultural Assistant",
        description="Voice + AI Agent coordinating Mandi Prices, Weather Forecasts, and Government Schemes.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(voice_router)
    app.include_router(agent_router)
    app.include_router(schemes_router)
    app.include_router(mandi_router)
    app.include_router(weather_router)

    PROFILE_FILE = settings.base_dir / "data" / "farmer_profile.json"

    @app.get("/api/profile", tags=["Farmer Profile"])
    async def get_farmer_profile() -> dict:
        if PROFILE_FILE.exists():
            try:
                return {"ok": True, "profile": json.loads(PROFILE_FILE.read_text(encoding="utf-8"))}
            except Exception:
                pass
        return {"ok": True, "profile": FarmerProfilePayload().model_dump()}

    @app.post("/api/profile", tags=["Farmer Profile"])
    async def save_farmer_profile(payload: FarmerProfilePayload) -> dict:
        PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
        PROFILE_FILE.write_text(json.dumps(payload.model_dump(), indent=2), encoding="utf-8")
        return {"ok": True, "profile": payload.model_dump()}

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    async def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            llm_provider=get_active_llm_provider(),
            demo_fallback_enabled=settings.allow_demo_fallback,
            tools_registered=[spec.name for spec in TOOL_SPECS],
            tools_implementation_status=get_tools_implementation_status(),
            api_keys=masked_key_status(),
        )

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        if UI_INDEX.exists():
            return FileResponse(str(UI_INDEX))
        return {"message": "Smart Farmer AI API is running. Visit /docs for OpenAPI."}

    return app


app = create_app()
