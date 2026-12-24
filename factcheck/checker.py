"""End-to-end fact checker: retrieve evidence, compute signals, classify, suggest corrections."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .corpus import load_claims, load_corpus
from .extract import extract_claims
from .features import compute_signals, Signals
from .llm_adapter import VerifierAdapter
from .model import make_classifier, coefficients
from .retrieval import HybridRetriever
from .textutils import ANTONYMS, extract_quantities, quantities_match, tokenize, UNITS


def _fmt(v: float) -> str:
    return f"{v:,.2f}".rstrip("0").rstrip(".") if not float(v).is_integer() else f"{int(v):,}".replace(",", "")


def suggest_correction(claim: str, sig: Signals) -> dict | None:
    """Rewrite a refuted claim using the cited evidence: numbers (kept in the claim's own unit) or antonyms."""
    if sig.claim_quantities and sig.evidence_quantities:
        new = claim
        changes = []
        for cq in sorted(sig.claim_quantities, key=lambda q: -q.span[0]):
            same = [e for e in sig.evidence_quantities if e.dimension == cq.dimension]
            if not same or any(quantities_match(cq, e) for e in same):
                continue
            ev = same[0]
            factor = UNITS[cq.unit][1]
            converted = ev.base_value / factor
            seg = claim[cq.span[0]:cq.span[1]]
            num_text = seg.split(cq.unit if cq.unit in seg else seg.split()[-1])[0]
            raw_num = num_text.strip().rstrip("-").strip()
            replacement = seg.replace(raw_num, _fmt(converted), 1)
            new = new[:cq.span[0]] + replacement + new[cq.span[1]:]
            changes.append({"from": seg, "to": replacement})
        if changes:
            return {"type": "numeric", "suggested_text": new, "changes": changes[::-1],
                    "source": sig.numeric_evidence.sentence.doc_id if sig.numeric_evidence else None}
    if sig.best is not None:
        ev = set(tokenize(sig.best.sentence.text))
        for w in tokenize(claim):
            anti = ANTONYMS.get(w)
            if anti and anti in ev and w not in ev:
                import re
                new = re.sub(r"\b" + re.escape(w) + r"\b", anti, claim, count=1, flags=re.IGNORECASE)
                return {"type": "antonym", "suggested_text": new, "changes": [{"from": w, "to": anti}],
                        "source": sig.best.sentence.doc_id}
        return {"type": "rewrite_from_evidence", "suggested_text": sig.best.sentence.text,
                "changes": [], "source": sig.best.sentence.doc_id}
    return None


@dataclass
class Verdict:
    claim: str
    label: str
    confidence: float
    probabilities: dict
    evidence: list = field(default_factory=list)
    signals: dict = field(default_factory=dict)
    correction: dict | None = None
    entity: str | None = None

    def to_dict(self) -> dict:
        return {"claim": self.claim, "label": self.label, "confidence": round(self.confidence, 4),
                "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
                "entity": self.entity, "evidence": self.evidence, "signals": self.signals,
                "correction": self.correction}


class FactChecker:
    def __init__(self, documents: list[dict], k: int = 5, adapter: VerifierAdapter | None = None):
        self.documents = documents
        self.k = k
        self.retriever = HybridRetriever(documents)
        self.clf = None
        self.adapter = adapter  # optional LLM/NLI second opinion; never required

    @classmethod
    def from_data_dir(cls, data_dir: str | Path, train: bool = True, **kw) -> "FactChecker":
        data_dir = Path(data_dir)
        fc = cls(load_corpus(data_dir / "corpus.json"), **kw)
        if train:
            fc.fit(load_claims(data_dir / "claims.csv"))
        return fc

    def featurize(self, claims: list[str]) -> np.ndarray:
        return np.array([compute_signals(c, self.retriever, self.k).vector for c in claims])

    def fit(self, rows: list[dict]) -> "FactChecker":
        X = self.featurize([r["claim"] for r in rows])
        self.clf = make_classifier().fit(X, [r["label"] for r in rows])
        return self

    def coefficients(self) -> dict:
        return coefficients(self.clf)

    def verify(self, claim: str) -> Verdict:
        if self.clf is None:
            raise RuntimeError("FactChecker is not trained; call fit() first")
        sig = compute_signals(claim, self.retriever, self.k)
        proba = self.clf.predict_proba(np.array([sig.vector]))[0]
        classes = list(self.clf.classes_)
        probs = dict(zip(classes, map(float, proba)))
        label = classes[int(np.argmax(proba))]
        cited = [sig.best] if sig.best else []
        cited += [h for h in sig.hits if h is not sig.best][:2]
        v = Verdict(claim, label, float(max(proba)), probs, [h.to_dict() for h in cited], sig.as_dict(),
                    None, sig.entity)
        if label == "REFUTED":
            v.correction = suggest_correction(claim, sig)
        if self.adapter is not None:
            v.signals["adapter_label"] = self.adapter.judge(claim, [h["text"] for h in v.evidence])
        return v

    def check_draft(self, text: str) -> dict:
        sentences = extract_claims(text, self.retriever.entities)
        items = []
        for s in sentences:
            item = {"sentence": s.text, "start": s.start, "end": s.end, "check_worthy": s.check_worthy,
                    "reason": s.reason}
            if s.check_worthy:
                item["verdict"] = self.verify(s.text).to_dict()
            items.append(item)
        counts = {"SUPPORTED": 0, "REFUTED": 0, "NOT ENOUGH INFO": 0}
        for it in items:
            if "verdict" in it:
                counts[it["verdict"]["label"]] += 1
        return {"text": text, "sentences": items, "summary": {
            "sentences": len(items), "checked_claims": sum(counts.values()), **counts,
            "publish_ready": counts["REFUTED"] == 0 and counts["NOT ENOUGH INFO"] == 0}}
