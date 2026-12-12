"""
Member 3 Module: Persistent Hybrid Vector + BM25 Store with Reciprocal Rank Fusion (RRF).
Persists computed embeddings & chunk metadata to disk for < 5 ms warm startup.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tools.schemes.embeddings import LocalBilingualEmbedder, extract_bilingual_tokens


@dataclass
class ChunkDocument:
    chunk_id: str
    scheme_id: str
    scheme_name: str
    section: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: ChunkDocument
    score: float
    dense_score: float
    bm25_score: float


class HybridVectorStore:
    """
    Combines normalized dense cosine similarity with BM25 lexical matching via
    Reciprocal Rank Fusion (RRF) and supports persistent NPZ+JSON caching on disk.
    """

    def __init__(self, embedder: LocalBilingualEmbedder | None = None) -> None:
        self.embedder = embedder or LocalBilingualEmbedder()
        self.chunks: list[ChunkDocument] = []
        self.fingerprint: str = ""
        self._dense_matrix: np.ndarray | None = None
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avg_doc_len: float = 1.0
        self._idf: dict[str, float] = {}

    def _build_bm25_index(self) -> None:
        self._doc_term_freqs = []
        self._doc_lengths = []
        df: Counter[str] = Counter()

        for chunk in self.chunks:
            toks = extract_bilingual_tokens(chunk.text, include_char_ngrams=False)
            tf = Counter(toks)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(toks))
            for term in tf:
                df[term] += 1

        n_docs = max(1, len(self.chunks))
        self._avg_doc_len = sum(self._doc_lengths) / n_docs if self._doc_lengths else 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def add_chunks(self, chunks: list[ChunkDocument], fingerprint: str = "") -> None:
        self.chunks = list(chunks)
        self.fingerprint = fingerprint
        if not self.chunks:
            self._dense_matrix = None
            self._doc_term_freqs = []
            self._doc_lengths = []
            self._idf = {}
            return

        self._dense_matrix = self.embedder.embed_batch([c.text for c in self.chunks])
        self._build_bm25_index()

    def save_cache(self, cache_dir: Path) -> None:
        if self._dense_matrix is None or not self.chunks:
            return
        cache_dir.mkdir(parents=True, exist_ok=True)
        meta_path = cache_dir / ".rag_chunks.json"
        vec_path = cache_dir / ".rag_vectors.npz"

        payload = {
            "fingerprint": self.fingerprint,
            "chunks": [asdict(c) for c in self.chunks],
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(vec_path, dense_matrix=self._dense_matrix)

    def load_cache(self, cache_dir: Path, expected_fingerprint: str) -> bool:
        meta_path = cache_dir / ".rag_chunks.json"
        vec_path = cache_dir / ".rag_vectors.npz"
        if not meta_path.exists() or not vec_path.exists():
            return False
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            if payload.get("fingerprint") != expected_fingerprint:
                return False
            loaded_chunks = [ChunkDocument(**item) for item in payload.get("chunks", [])]
            npz = np.load(vec_path)
            matrix = npz["dense_matrix"]
            if len(loaded_chunks) != matrix.shape[0]:
                return False
            self.chunks = loaded_chunks
            self.fingerprint = expected_fingerprint
            self._dense_matrix = matrix.astype(np.float32)
            self._build_bm25_index()
            return True
        except Exception:
            return False

    def _compute_bm25_scores(self, query: str) -> np.ndarray:
        k1 = 1.5
        b = 0.75
        q_tokens = extract_bilingual_tokens(query, include_char_ngrams=False)
        scores = np.zeros(len(self.chunks), dtype=np.float32)
        if not q_tokens or not self.chunks:
            return scores

        for i, tf in enumerate(self._doc_term_freqs):
            dl = self._doc_lengths[i]
            norm_len = k1 * (1.0 - b + b * (dl / max(1.0, self._avg_doc_len)))
            s = 0.0
            for tok in q_tokens:
                if tok in tf:
                    freq = tf[tok]
                    idf = self._idf.get(tok, 0.0)
                    s += idf * ((freq * (k1 + 1.0)) / (freq + norm_len))
            scores[i] = s
        return scores

    def hybrid_search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Search all chunks using Dense Cosine + BM25 fused via Reciprocal Rank Fusion."""
        if not self.chunks or self._dense_matrix is None:
            return []

        q_vec = self.embedder.embed_text(query)
        dense_scores = self._dense_matrix @ q_vec
        bm25_scores = self._compute_bm25_scores(query)

        dense_order = np.argsort(dense_scores)[::-1]
        bm25_order = np.argsort(bm25_scores)[::-1]

        dense_rank = {int(idx): rank for rank, idx in enumerate(dense_order, start=1)}
        bm25_rank = {int(idx): rank for rank, idx in enumerate(bm25_order, start=1)}

        max_bm25 = float(np.max(bm25_scores)) if bm25_scores.size else 1.0
        rrf_k = 15.0

        hits: list[SearchHit] = []
        for idx, chunk in enumerate(self.chunks):
            d_score = float(dense_scores[idx])
            b_score = float(bm25_scores[idx])
            norm_b = (b_score / max_bm25) if max_bm25 > 0 else 0.0
            rrf = (1.0 / (rrf_k + dense_rank[idx])) + (1.0 / (rrf_k + bm25_rank[idx]))
            # Combined normalized relevance score (0.0 .. 1.0)
            combined = round(min(0.99, 0.45 * max(0.0, d_score) + 0.30 * norm_b + 3.0 * rrf), 4)
            hits.append(
                SearchHit(
                    chunk=chunk,
                    score=combined,
                    dense_score=round(d_score, 4),
                    bm25_score=round(b_score, 4),
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
