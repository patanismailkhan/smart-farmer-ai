"""
Member 3 Module: High-Speed Bilingual (Telugu + Tanglish + English) Embeddings Engine.

Combines word unigrams, bigrams, character 3-grams, and bilingual agricultural
synonym expansion into normalized float32 dense vectors in < 1 ms per query.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

import numpy as np

# Expands Telugu / Tanglish farmer terms into canonical cross-lingual tokens
BILINGUAL_SYNONYM_MAP: dict[str, str] = {
    "రైతు": "rythu farmer",
    "భరోసా": "rythu bharosa annadata sukhibhava investment",
    "అన్నదాత": "annadata sukhibhava rythu bharosa",
    "కిసాన్": "pm-kisan kisan samman",
    "పీఎం": "pm",
    "బీమా": "pmfby fasal bima crop insurance",
    "నష్టం": "damage loss claim pmfby",
    "వర్షం": "rain unseasonal rainfall pmfby",
    "సోలార్": "pm-kusum solar pump",
    "పంపు": "pump motor pm-kusum",
    "మోటార్": "motor pump pm-kusum",
    "డ్రిప్": "pmksy drip micro irrigation",
    "స్ప్రింక్లర్": "pmksy sprinkler micro irrigation",
    "రుణం": "kcc credit loan bank",
    "లోన్": "kcc loan credit",
    "వడ్డీ": "interest subvention kcc aif",
    "కౌలు": "tenant farmer lease ccrc",
    "పెన్షన్": "pm-kmy maandhan pension",
    "మట్టి": "soil health card test npk",
    "నేల": "soil health card",
    "సేంద్రియ": "pkvy organic farming",
    "కోల్డ్": "aif cold storage warehouse",
    "గోదాము": "aif warehouse storage",
    "పథకం": "scheme subsidy yojana",
    "సబ్సిడీ": "subsidy scheme",
    "అర్హత": "eligibility eligible",
    "పత్రాలు": "documents required aadhaar passbook",
    "kisan": "pm-kisan samman kcc",
    "insurance": "pmfby fasal bima claim",
    "bima": "pmfby fasal bima crop insurance",
    "solar": "pm-kusum solar pump",
    "drip": "pmksy micro irrigation drip",
    "loan": "kcc credit card loan interest",
    "tenant": "tenant ccrc lease rythu bharosa pmfby kcc",
    "pension": "pm-kmy maandhan 3000 pension",
    "warehouse": "aif cold storage packhouse infrastructure",
    "storage": "aif cold storage warehouse",
    "organic": "pkvy organic soil health",
}


def extract_bilingual_tokens(text: str, include_char_ngrams: bool = True) -> list[str]:
    """Tokenize English, Tanglish, and Telugu text with synonym & n-gram enrichment."""
    cleaned = re.sub(r"[^\w\u0C00-\u0C7F]+", " ", (text or "").lower()).strip()
    raw_words = [w for w in cleaned.split() if len(w) > 1]

    tokens: list[str] = list(raw_words)
    # Expand bilingual synonyms
    for word in raw_words:
        if word in BILINGUAL_SYNONYM_MAP:
            tokens.extend(f"syn:{syn}" for syn in BILINGUAL_SYNONYM_MAP[word].split())
        else:
            for key, expansion in BILINGUAL_SYNONYM_MAP.items():
                if not key.isascii() and key in word:
                    tokens.extend(f"syn:{syn}" for syn in expansion.split())

    # Word bigrams for multi-word phrase precision
    for i in range(len(raw_words) - 1):
        tokens.append(f"{raw_words[i]}_{raw_words[i + 1]}")

    # Character 3-grams for hyphen/spacing tolerance (e.g. 'pmkisan' <-> 'pm-kisan')
    if include_char_ngrams:
        compact = cleaned.replace(" ", "")
        for i in range(max(0, len(compact) - 2)):
            tokens.append(f"c3:{compact[i:i + 3]}")

    return tokens


class LocalBilingualEmbedder:
    """Fast feature-hashed L2-normalized float32 dense embedder."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        if token.startswith("c3:"):
            weight = 0.30
        elif token.startswith("syn:"):
            weight = 1.15
        elif "_" in token:
            weight = 1.40
        else:
            weight = 1.0
        return idx, sign * weight

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = extract_bilingual_tokens(text, include_char_ngrams=True)
        if not tokens:
            return vec
        for tok in tokens:
            idx, weight = self._bucket(tok)
            vec[idx] += weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_batch(self, texts: Iterable[str]) -> np.ndarray:
        rows = [self.embed_text(t) for t in texts]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack(rows)
