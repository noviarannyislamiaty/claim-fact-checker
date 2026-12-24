"""Claim extraction from a draft: sentence split + rule-based check-worthiness filter."""
from __future__ import annotations

from dataclasses import dataclass

from .retrieval import EntityIndex
from .textutils import extract_quantities, split_sentences, tokenize

OPINION = {"love", "loved", "amazing", "awesome", "comfiest", "favorite", "favourite", "beautiful", "gorgeous",
           "stunning", "incredible", "feel", "feels", "delightful", "easier"}
IMPERATIVE = {"order", "buy", "shop", "meet", "discover", "try", "grab", "get", "join", "click", "see", "visit"}


@dataclass
class DraftSentence:
    text: str
    start: int
    end: int
    check_worthy: bool
    reason: str


def check_worthiness(sentence: str, entities: EntityIndex) -> tuple[bool, str]:
    toks = tokenize(sentence)
    if len(toks) < 4:
        return False, "too short"
    if sentence.rstrip().endswith("?"):
        return False, "question"
    if toks[0] in IMPERATIVE:
        return False, "call to action"
    if OPINION & set(toks):
        return False, "opinion / subjective"
    has_entity = entities.find_known(sentence) is not None or bool(entities.candidates(sentence))
    has_number = bool(extract_quantities(sentence))
    if has_entity:
        return True, "names a product" + (" and states a quantity" if has_number else "")
    if has_number:
        return True, "states a quantity"
    return False, "no product or measurable fact"


def extract_claims(text: str, entities: EntityIndex) -> list[DraftSentence]:
    out = []
    for s, a, b in split_sentences(text):
        ok, why = check_worthiness(s, entities)
        out.append(DraftSentence(s, a, b, ok, why))
    return out
