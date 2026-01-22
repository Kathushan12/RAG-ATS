from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
import re

def _tokenize(s: str) -> List[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []

@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    meta: Dict[str, str]

class HybridVectorStore:
    def __init__(self):
        self.chunks: List[Chunk] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None
        self._bm25_corpus_tokens: List[List[str]] = []

    def add(self, chunks: List[Chunk], chunk_embeddings: np.ndarray):
        if not chunks:
            return
        if self.embeddings is None:
            self.embeddings = chunk_embeddings
        else:
            self.embeddings = np.vstack([self.embeddings, chunk_embeddings])
        self.chunks.extend(chunks)

        self._bm25_corpus_tokens = [_tokenize(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(self._bm25_corpus_tokens)

    def search(self, query: str, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        if not self.chunks or self.embeddings is None or self.bm25 is None:
            return []

        qv = query_embedding.reshape(1, -1)
        sem_scores = (self.embeddings @ qv.T).reshape(-1)

        bm25_scores = np.array(self.bm25.get_scores(_tokenize(query)), dtype="float32")
        bm25_min, bm25_max = float(bm25_scores.min()), float(bm25_scores.max())
        if bm25_max - bm25_min > 1e-6:
            bm25_norm = (bm25_scores - bm25_min) / (bm25_max - bm25_min)
        else:
            bm25_norm = np.zeros_like(bm25_scores)

        combined = 0.7 * sem_scores + 0.3 * bm25_norm
        idx = np.argsort(-combined)[:top_k]
        return [(self.chunks[i], float(combined[i])) for i in idx]
