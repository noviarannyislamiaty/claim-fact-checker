"""Verification signals computed from a claim and its retrieved evidence."""
from __future__ import annotations

from dataclasses import dataclass, field

from .retrieval import HybridRetriever, Hit, analyze
from .textutils import (antonym_conflict, extract_quantities, has_negation, quantities_match, tokenize,
                        NEGATIONS, Quantity)

FEATURE_NAMES = ["entity_known", "entity_unknown_only", "top_score", "top_tfidf", "coverage",
                 "max_coverage_top3", "has_number", "number_match", "number_mismatch", "negation_mismatch",
                 "negation_x_coverage", "antonym_conflict", "antonym_x_coverage", "proper_noun_swap"]

_IGNORE = NEGATIONS | {"doe", "does", "comes", "come", "offer", "offers", "support", "supports", "include",
                       "includes", "has", "have", "feature", "features", "use", "uses", "built", "made"}


def _claim_terms(claim: str, entity: str | None) -> set[str]:
    ent = set(analyze(entity)) if entity else set()
    return {t for t in analyze(claim) if t not in ent and t not in _IGNORE and t.rstrip("s") not in _IGNORE}


def coverage(claim: str, evidence: str, entity: str | None) -> float:
    terms = _claim_terms(claim, entity)
    if not terms:
        return 0.0
    ev = set(analyze(evidence))
    return len(terms & ev) / len(terms)


def _proper_nouns(text: str, entity: str | None) -> set[str]:
    skip = set(tokenize(entity)) if entity else set()
    words = text.replace(".", " ").split()
    return {w.lower() for i, w in enumerate(words) if i > 0 and w[:1].isupper() and w.lower() not in skip}


@dataclass
class Signals:
    entity: str | None
    hits: list[Hit]
    best: Hit | None
    numeric_evidence: Hit | None
    claim_quantities: list[Quantity] = field(default_factory=list)
    evidence_quantities: list[Quantity] = field(default_factory=list)
    vector: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(zip(FEATURE_NAMES, [round(v, 4) for v in self.vector]))


def compute_signals(claim: str, retriever: HybridRetriever, k: int = 5) -> Signals:
    entity = retriever.entities.find_known(claim)
    hits = retriever.search(claim, k=k, entity=entity)
    pool = [h for h in hits if h.sentence.product == entity] if entity else hits
    best = pool[0] if pool else None
    best_text = best.sentence.text if best else ""

    cov = coverage(claim, best_text, entity)
    max_cov = max([coverage(claim, h.sentence.text, entity) for h in pool[:3]] or [0.0])

    cq = extract_quantities(claim)
    num_ev, eq, match, mismatch = None, [], 0.0, 0.0
    if cq and pool:
        dims = {q.dimension for q in cq}
        # among the top same-entity sentences that state a same-dimension quantity, prefer the one whose
        # wording overlaps the claim most (e.g. "holds" -> max load, not assembled weight); ties keep rank order
        cands = []
        for rank, h in enumerate(pool[:3]):
            qs = [q for q in extract_quantities(h.sentence.text) if q.dimension in dims]
            if qs:
                cands.append((-coverage(claim, h.sentence.text, entity), rank, h, qs))
        if cands:
            _, _, num_ev, eq = min(cands, key=lambda t: (t[0], t[1]))
        if eq:
            ok = all(any(quantities_match(c, e) for e in eq) for c in cq if c.dimension in {q.dimension for q in eq})
            match, mismatch = (1.0, 0.0) if ok else (0.0, 1.0)

    if num_ev is not None:  # for numeric claims the same-dimension sentence is the evidence to cite
        best, best_text = num_ev, num_ev.sentence.text
        cov = coverage(claim, best_text, entity)
    neg = float(bool(best) and has_negation(claim) != has_negation(best_text))
    ant = float(bool(best) and antonym_conflict(claim, best_text))
    pn_c, pn_e = _proper_nouns(claim, entity), _proper_nouns(best_text, entity)
    swap = float(bool(pn_c - pn_e) and bool(pn_e - pn_c) and cov >= 0.3)

    vec = [float(entity is not None), float(retriever.entities.unknown_only(claim)),
           best.score if best else (hits[0].score if hits else 0.0),
           best.tfidf if best else 0.0, cov, max_cov, float(bool(cq)), match, mismatch,
           neg, neg * max_cov, ant, ant * max_cov, swap]
    return Signals(entity, hits, best, num_ev, cq, eq, vec)
