"""Optional second-opinion interface for an LLM or NLI model.

No API key exists in this project, so nothing here calls a network service and the test suite never
uses a real model. `KeywordStubAdapter` is a deterministic stand-in so the plumbing can be tested.
To plug in a real model, implement `judge()` (e.g. with an NLI cross-encoder or an LLM prompt that must
answer SUPPORTED / REFUTED / NOT ENOUGH INFO) and pass the adapter to `FactChecker(adapter=...)`.
"""
from __future__ import annotations

from typing import Protocol


class VerifierAdapter(Protocol):
    def judge(self, claim: str, evidence: list[str]) -> str: ...


class KeywordStubAdapter:
    """Deterministic stub: SUPPORTED if every claim content word appears in the evidence."""

    def judge(self, claim: str, evidence: list[str]) -> str:
        from .textutils import content_tokens
        words = set(content_tokens(claim))
        ev = set(content_tokens(" ".join(evidence)))
        return "SUPPORTED" if words and words <= ev else "NOT ENOUGH INFO"


class LLMAdapter:
    """Template for a real LLM-backed judge. Not exercised in tests (no key available)."""

    PROMPT = ("You verify marketing claims strictly against evidence.\nEvidence:\n{evidence}\n\nClaim: {claim}\n"
              "Answer with exactly one of: SUPPORTED, REFUTED, NOT ENOUGH INFO.")

    def __init__(self, complete_fn):
        self.complete_fn = complete_fn  # callable(prompt:str) -> str, supplied by the integrator

    def judge(self, claim: str, evidence: list[str]) -> str:
        reply = self.complete_fn(self.PROMPT.format(evidence="\n".join(f"- {e}" for e in evidence), claim=claim))
        reply = reply.strip().upper()
        for lab in ("NOT ENOUGH INFO", "SUPPORTED", "REFUTED"):
            if lab in reply:
                return lab
        return "NOT ENOUGH INFO"
