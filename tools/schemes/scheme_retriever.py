"""
Member 3 Module: Chunked Knowledge Base Loader & Hybrid RAG Retriever.
Parses scheme markdown files into metadata + section-level chunks and builds
a disk-cached HybridVectorStore for sub-10ms retrieval.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from config.settings import BASE_DIR
from tools.schemes.vector_store import ChunkDocument, HybridVectorStore

KB_DIR = BASE_DIR / "knowledge_base"
SCHEMES_DIR = KB_DIR / "schemes"
FAQS_DIR = KB_DIR / "faqs"

SECTION_INTENT_BOOSTS = {
    "Required Documents": ("document", "documents", "aadhaar", "passbook", "proof", "card", "పత్రాలు"),
    "Eligibility & Exclusions": ("eligible", "eligibility", "who can", "tenant", "exclude", "age", "అర్హత", "కౌలు"),
    "Benefits": ("benefit", "money", "amount", "rupees", "how much", "subsidy", "interest", "6000", "లాభం", "సబ్సిడీ"),
    "How to Apply": ("apply", "register", "portal", "claim", "ekyc", "72 hours", "helpline", "దరఖాస్తు"),
}


def _compute_kb_fingerprint(files: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(p.name.encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _parse_scheme_file(path: Path) -> tuple[dict[str, Any], list[ChunkDocument]]:
    """Parse structured metadata header and `## Section` chunks from a scheme markdown file."""
    content = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    sections: dict[str, list[str]] = {}
    current_section: str | None = None

    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            current_section = stripped[3:].strip()
            sections.setdefault(current_section, [])
            continue
        if current_section is not None:
            if stripped:
                sections[current_section].append(stripped)
        elif ":" in stripped:
            key, _, val = stripped.partition(":")
            meta[key.strip().lower()] = val.strip()

    scheme_id = meta.get("scheme id", path.stem)
    scheme_name = meta.get("scheme name", path.stem.replace("_", " ").title())
    keywords = [k.strip().lower() for k in meta.get("keywords", "").split(",") if k.strip()]
    req_docs = [d.strip() for d in meta.get("required documents", "").split(",") if d.strip()]

    scheme_info: dict[str, Any] = {
        "scheme_id": scheme_id,
        "scheme_name": scheme_name,
        "category": meta.get("category", "Agriculture"),
        "benefit": meta.get("benefit", ""),
        "max_annual_value_inr": float(meta.get("max annual value inr", "0") or 0),
        "eligibility": meta.get("eligibility summary", ""),
        "tenant_eligible": meta.get("tenant eligible", "Yes").lower() == "yes",
        "min_age": int(meta.get("min age", "18") or 18),
        "max_age": int(meta.get("max age", "120") or 120),
        "required_documents": req_docs,
        "application_url": meta.get("application url", ""),
        "helpline": meta.get("helpline", ""),
        "keywords": keywords,
        "summary": f"{meta.get('benefit', '')} {' '.join(sections.get('Overview', []))}".strip(),
        "source_file": path.name,
    }

    chunks: list[ChunkDocument] = []
    kw_line = ", ".join(keywords)
    for sec_name, lines in sections.items():
        body = " ".join(lines).strip()
        if not body:
            continue
        chunk_text = f"{scheme_name} — {sec_name}: {body} (Keywords: {kw_line})"
        chunks.append(
            ChunkDocument(
                chunk_id=f"{scheme_id}::{sec_name.lower().replace(' ', '_')}",
                scheme_id=scheme_id,
                scheme_name=scheme_name,
                section=sec_name,
                text=chunk_text,
                metadata=scheme_info,
            )
        )
    return scheme_info, chunks


def _parse_faq_file(path: Path) -> list[ChunkDocument]:
    """Split FAQ markdown into individual Q&A chunks for precise retrieval."""
    content = path.read_text(encoding="utf-8")
    blocks = re.split(r"(?=^##\s+Q\d+:)", content, flags=re.MULTILINE)
    chunks: list[ChunkDocument] = []
    for idx, block in enumerate(blocks):
        cleaned = block.strip()
        if not cleaned or not cleaned.startswith("## Q"):
            continue
        first_line = cleaned.splitlines()[0].lstrip("# ").strip()
        body = " ".join(l.strip() for l in cleaned.splitlines()[1:] if l.strip())
        chunks.append(
            ChunkDocument(
                chunk_id=f"faq::{path.stem}_{idx}",
                scheme_id="faq",
                scheme_name="Farmer Schemes FAQ",
                section=first_line,
                text=f"{first_line} {body}",
                metadata={
                    "scheme_id": "faq",
                    "scheme_name": "Farmer Schemes FAQ",
                    "benefit": body,
                    "eligibility": body,
                    "required_documents": [],
                    "application_url": "https://www.myscheme.gov.in/",
                    "keywords": [],
                    "summary": body,
                    "source_file": path.name,
                },
            )
        )
    return chunks


@lru_cache(maxsize=1)
def _load_knowledge_base() -> tuple[dict[str, dict[str, Any]], HybridVectorStore]:
    scheme_files = sorted(SCHEMES_DIR.glob("*.md")) if SCHEMES_DIR.exists() else []
    faq_files = sorted(FAQS_DIR.glob("*.md")) if FAQS_DIR.exists() else []
    all_files = scheme_files + faq_files

    schemes_catalog: dict[str, dict[str, Any]] = {}
    all_chunks: list[ChunkDocument] = []

    for sf in scheme_files:
        info, chunks = _parse_scheme_file(sf)
        schemes_catalog[info["scheme_id"]] = info
        all_chunks.extend(chunks)
    for ff in faq_files:
        all_chunks.extend(_parse_faq_file(ff))

    fingerprint = _compute_kb_fingerprint(all_files)
    store = HybridVectorStore()
    if not store.load_cache(KB_DIR, fingerprint):
        store.add_chunks(all_chunks, fingerprint=fingerprint)
        store.save_cache(KB_DIR)

    return schemes_catalog, store


def list_all_schemes() -> list[dict[str, Any]]:
    """Return metadata for every indexed government scheme."""
    catalog, _ = _load_knowledge_base()
    return list(catalog.values())


def retrieve_chunks(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    Retrieve top-k section chunks using hybrid Dense + BM25 + RRF + acronym/section boosts.
    """
    _, store = _load_knowledge_base()
    raw_hits = store.hybrid_search(query, top_k=max(top_k * 3, 12))

    q_lower = (query or "").lower()
    q_compact = re.sub(r"[^a-z0-9\u0C00-\u0C7F]+", "", q_lower)

    boosted: list[dict[str, Any]] = []
    for hit in raw_hits:
        chunk = hit.chunk
        meta = chunk.metadata
        keywords = meta.get("keywords") or []

        kw_boost = 0.0
        for kw in keywords:
            kw_compact = re.sub(r"[^a-z0-9\u0C00-\u0C7F]+", "", kw)
            if kw in q_lower or (kw_compact and len(kw_compact) >= 3 and kw_compact in q_compact):
                kw_boost += 0.16
        kw_boost = min(0.32, kw_boost)

        sec_boost = 0.0
        for sec_name, triggers in SECTION_INTENT_BOOSTS.items():
            if chunk.section == sec_name and any(t in q_lower or t in query for t in triggers):
                sec_boost = 0.08
                break

        final_score = round(min(0.99, hit.score + kw_boost + sec_boost), 3)
        boosted.append(
            {
                "chunk_id": chunk.chunk_id,
                "scheme_id": chunk.scheme_id,
                "scheme_name": chunk.scheme_name,
                "section": chunk.section,
                "text": chunk.text,
                "score": final_score,
                "dense_score": hit.dense_score,
                "bm25_score": hit.bm25_score,
                "source_file": meta.get("source_file", ""),
                "metadata": meta,
            }
        )

    boosted.sort(key=lambda item: item["score"], reverse=True)

    # Diversity-aware selection: cap chunks per scheme (max 2) so multi-scheme queries
    # retrieve evidence across all relevant schemes instead of one scheme monopolizing top-k.
    selected: list[dict[str, Any]] = []
    per_scheme_count: dict[str, int] = {}
    overflow: list[dict[str, Any]] = []
    for item in boosted:
        sid = item["scheme_id"]
        if per_scheme_count.get(sid, 0) < 2:
            selected.append(item)
            per_scheme_count[sid] = per_scheme_count.get(sid, 0) + 1
        else:
            overflow.append(item)
        if len(selected) >= top_k:
            break
    if len(selected) < top_k:
        selected.extend(overflow[: top_k - len(selected)])
    return selected[:top_k]


def retrieve_schemes_grouped(query: str, top_k: int = 3) -> list[tuple[dict[str, Any], float, list[dict[str, Any]]]]:
    """
    Aggregate chunk hits into unique ranked schemes while keeping each scheme's
    best matching evidence chunks for grounded citations.
    """
    catalog, _ = _load_knowledge_base()
    chunk_hits = retrieve_chunks(query, top_k=12)

    grouped: dict[str, dict[str, Any]] = {}
    for ch in chunk_hits:
        sid = ch["scheme_id"]
        if sid == "faq" or sid not in catalog:
            continue
        if sid not in grouped:
            grouped[sid] = {
                "meta": catalog[sid],
                "best_score": ch["score"],
                "chunks": [ch],
            }
        else:
            grouped[sid]["chunks"].append(ch)
            grouped[sid]["best_score"] = max(grouped[sid]["best_score"], ch["score"])

    ranked = sorted(grouped.values(), key=lambda x: x["best_score"], reverse=True)
    return [(item["meta"], item["best_score"], item["chunks"]) for item in ranked[:top_k]]
