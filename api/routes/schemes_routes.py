"""FastAPI endpoints for the Government Schemes RAG System."""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from tools.schemes.rag_pipeline import ask_scheme_rag, search_scheme
from tools.schemes.scheme_recommendation import FarmerProfile, check_farmer_eligibility
from tools.schemes.scheme_retriever import list_all_schemes

router = APIRouter(prefix="/api/schemes", tags=["Schemes RAG"])


class SchemeRAGRequest(BaseModel):
    query: str = Field(..., min_length=1)
    language: Literal["en", "te"] = "en"
    use_llm: bool = True
    land_acres: Optional[float] = None
    is_tenant_farmer: bool = False
    age: int = 35


class EligibilityRequest(BaseModel):
    land_acres: float = 2.0
    is_tenant_farmer: bool = False
    age: int = 35
    has_irrigation_source: bool = True
    income_tax_payer: bool = False
    crop_type: str = "Tomato"


@router.get("/list")
async def get_all_schemes() -> dict:
    schemes = list_all_schemes()
    return {"ok": True, "count": len(schemes), "schemes": schemes}


@router.get("/search")
async def quick_search_scheme(query: str) -> dict:
    return {"ok": True, "data": search_scheme(query)}


@router.post("/ask")
async def ask_rag(payload: SchemeRAGRequest) -> dict:
    profile = (
        FarmerProfile(
            land_acres=payload.land_acres,
            is_tenant_farmer=payload.is_tenant_farmer,
            age=payload.age,
        )
        if payload.land_acres is not None
        else None
    )
    try:
        res = ask_scheme_rag(
            query=payload.query,
            farmer_profile=profile,
            language=payload.language,
            use_llm=payload.use_llm,
        )
        return {"ok": True, "data": res}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/eligibility")
async def check_eligibility(payload: EligibilityRequest) -> dict:
    profile = FarmerProfile(
        land_acres=payload.land_acres,
        is_tenant_farmer=payload.is_tenant_farmer,
        age=payload.age,
        has_irrigation_source=payload.has_irrigation_source,
        income_tax_payer=payload.income_tax_payer,
        crop_type=payload.crop_type,
    )
    return {"ok": True, "data": check_farmer_eligibility(profile)}
