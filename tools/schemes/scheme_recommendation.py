"""
Member 3 Module: Personalized Farmer Eligibility Checker, Benefit Stacking & Document Checklist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from tools.schemes.scheme_retriever import list_all_schemes


@dataclass
class FarmerProfile:
    land_acres: float = 2.0
    is_tenant_farmer: bool = False
    age: int = 35
    has_irrigation_source: bool = True
    income_tax_payer: bool = False
    crop_type: str = "Tomato"


def check_farmer_eligibility(profile: FarmerProfile) -> dict[str, Any]:
    """
    Evaluate all schemes in the knowledge base against a farmer's exact profile,
    returning eligible schemes, conditional schemes, excluded schemes, total stackable
    cash/subsidy value, and a deduplicated master document checklist.
    """
    schemes = list_all_schemes()
    results: list[dict[str, Any]] = []
    total_direct_benefit_inr = 0.0
    total_subsidy_credit_cap_inr = 0.0
    eligible_docs: list[str] = []
    seen_docs: set[str] = set()

    for s in schemes:
        sid = s["scheme_id"]
        status = "Eligible"
        reason = s["eligibility"]

        # Apply explicit policy rules from the knowledge base
        if sid == "pm_kisan":
            if profile.is_tenant_farmer:
                status = "Not Eligible"
                reason = "PM-KISAN requires own land title in revenue records (tenant cultivators qualify for Rythu Bharosa / Annadata Sukhibhava instead)."
            elif profile.income_tax_payer:
                status = "Not Eligible"
                reason = "Income tax payers are excluded under PM-KISAN guidelines."
            elif profile.land_acres <= 0:
                status = "Not Eligible"
                reason = "Requires cultivable agricultural land ownership."

        elif sid == "pm_kmy_pension":
            if profile.is_tenant_farmer:
                status = "Not Eligible"
                reason = "Requires land ownership up to 2 hectares (5 acres)."
            elif profile.land_acres > 5.0:
                status = "Not Eligible"
                reason = f"Landholding ({profile.land_acres} acres) exceeds 5 acres (2 hectares) small/marginal limit."
            elif not (18 <= profile.age <= 40):
                status = "Not Eligible"
                reason = f"Entry age must be between 18 and 40 years (farmer age is {profile.age})."
            elif profile.income_tax_payer:
                status = "Not Eligible"
                reason = "Higher-income taxpayers are excluded."

        elif sid in ("pm_kusum", "pmksy_micro_irrigation"):
            if not profile.has_irrigation_source:
                status = "Conditional"
                reason = "Requires a verified borewell, open well, or canal water source."
            elif sid == "pm_kusum" and profile.is_tenant_farmer:
                status = "Conditional"
                reason = "Standalone solar pump subsidy generally requires landowner consent/patta."

        elif sid == "kisan_credit_card":
            if profile.age > 75:
                status = "Conditional"
                reason = "Banks generally cap primary KCC age at 75 years (co-borrower may be needed)."

        if status == "Eligible":
            val = float(s.get("max_annual_value_inr", 0) or 0)
            if sid in ("pm_kisan", "rythu_bharosa_annadata"):
                total_direct_benefit_inr += val
            else:
                total_subsidy_credit_cap_inr += val

            for doc in s.get("required_documents", []):
                norm = doc.strip()
                if norm and norm.lower() not in seen_docs:
                    seen_docs.add(norm.lower())
                    eligible_docs.append(norm)

        results.append(
            {
                "scheme_id": sid,
                "scheme_name": s["scheme_name"],
                "category": s["category"],
                "status": status,
                "reason": reason,
                "benefit": s["benefit"],
                "application_url": s["application_url"],
                "required_documents": s["required_documents"],
            }
        )

    order = {"Eligible": 0, "Conditional": 1, "Not Eligible": 2}
    results.sort(key=lambda r: (order.get(r["status"], 3), r["scheme_name"]))

    return {
        "eligible_count": sum(1 for r in results if r["status"] == "Eligible"),
        "conditional_count": sum(1 for r in results if r["status"] == "Conditional"),
        "not_eligible_count": sum(1 for r in results if r["status"] == "Not Eligible"),
        "estimated_annual_direct_income_inr": total_direct_benefit_inr,
        "estimated_subsidy_and_credit_potential_inr": total_subsidy_credit_cap_inr,
        "unified_document_checklist": eligible_docs,
        "evaluations": results,
    }


def evaluate_eligibility_hint(query: str, top_scheme: dict[str, Any]) -> Optional[str]:
    """Generate tailored eligibility advice based on clues in the farmer's query."""
    q = (query or "").lower()
    name = str(top_scheme.get("scheme_name", ""))
    base_elig = str(top_scheme.get("eligibility", ""))

    if "tenant" in q or "lease" in q or "ccrc" in q or "కౌలు" in q:
        if "pm-kisan" in name.lower():
            return (
                "Tenant farmers without land title are not eligible for PM-KISAN, "
                "but WITH a valid CCRC card can apply for Annadata Sukhibhava / Rythu Bharosa, PMFBY, and KCC."
            )
        return (
            "Tenant cultivators with a valid CCRC (Crop Cultivator Rights Card) or registered lease are eligible. "
            + base_elig
        )

    if any(w in q for w in ("damage", "rain", "flood", "hail", "claim", "72", "నష్టం", "వర్షం")):
        if "pmfby" in name.lower():
            return (
                "Report crop damage within 72 hours via the PMFBY Crop Insurance App or helpline 14447. "
                + base_elig
            )

    return base_elig or None
