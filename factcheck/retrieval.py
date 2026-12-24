"""Hybrid BM25 + TF-IDF sentence retrieval with an optional entity boost."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .textutils import content_tokens, stem


@dataclass
class Sentence:
    doc_id: str
    sent_idx: int
    product: str
    text: str


@dataclass
class Hit:
    sentence: Sentence
    score: float
    bm25: float
    tfidf: float

    def to_dict(self) -> dict:
        return {"doc_id": self.sentence.doc_id, "sentence_index": self.sentence.sent_idx,
                "product": self.sentence.product, "text": self.sentence.text,
                "score": round(self.score, 4), "bm25_norm": round(self.bm25, 4), "tfidf_cos": round(self.tfidf, 4)}


def analyze(text: str) -> list[str]:
    return [stem(t) for t in content_tokens(text)]


class EntityIndex:
    """Gazetteer of product names from the corpus plus a detector for unknown product-like names."""

    _CAND = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:[A-Z][A-Za-z]*|[A-Z]?\d+[A-Za-z]*))+)")

    def __init__(self, names: list[str]):
        self.names = sorted(set(names), key=len, reverse=True)

    def find_known(self, text: str) -> str | None:
        low = text.lower()
        for n in self.names:
            if re.search(r"(?<!\w)" + re.escape(n.lower()) + r"(?!\w)", low):
                return n
        return None

    def candidates(self, text: str) -> list[str]:
        known = {n.lower() for n in self.names}
        out = []
        for m in self._CAND.finditer(text):
            cand = m.group(1)
            if cand.split()[0] in {"The", "A", "An", "Meet", "With", "Each", "Every"}:
                cand = " ".join(cand.split()[1:])
            if cand and " " in cand and cand.lower() not in known:
                out.append(cand)
        return out

    def unknown_only(self, text: str) -> bool:
        return self.find_known(text) is None and bool(self.candidates(text))


class HybridRetriever:
    def __init__(self, documents: list[dict], alpha: float = 0.5, entity_boost: float = 1.0):
        self.alpha = alpha
        self.entity_boost = entity_boost
        self.sentences = [Sentence(d["doc_id"], i, d["product"], s)
                          for d in documents for i, s in enumerate(d["sentences"])]
        self.entities = EntityIndex([d["product"] for d in documents])
        self._bm25 = BM25Okapi([analyze(s.text) or ["_"] for s in self.sentences])
        self._tfidf = TfidfVectorizer(analyzer=analyze, sublinear_tf=True)
        self._mat = self._tfidf.fit_transform([s.text for s in self.sentences])
        self._products = np.array([s.product for s in self.sentences])

    def search(self, query: str, k: int = 5, entity: str | None = "auto") -> list[Hit]:
        if entity == "auto":
            entity = self.entities.find_known(query)
        q = analyze(query)
        bm = np.asarray(self._bm25.get_scores(q), dtype=float) if q else np.zeros(len(self.sentences))
        bm_norm = (bm - bm.min()) / (bm.max() - bm.min()) if bm.max() > bm.min() else np.zeros_like(bm)
        tf = (self._mat @ self._tfidf.transform([query]).T).toarray().ravel()
        score = self.alpha * bm_norm + (1 - self.alpha) * tf
        if entity:
            score = score + self.entity_boost * (self._products == entity)
        order = np.argsort(-score, kind="stable")[:k]
        return [Hit(self.sentences[i], float(score[i]), float(bm_norm[i]), float(tf[i])) for i in order]
