"""Tokenisation, quantities, negation and antonym helpers (pure functions, no model state)."""
from __future__ import annotations

import re
from dataclasses import dataclass

STOPWORDS = set("""a an the of to in on for with and or is are be by at as it its this that these those
from up per each every one single just only also you your we our can get gets has have having into
was were will while once""".split())

NEGATIONS = {"not", "no", "never", "without", "lacks", "lack", "lacking", "cannot", "doesn't", "isn't",
             "don't", "won't", "nor", "none"}

ANTONYM_PAIRS = [("matte", "glossy"), ("indoor", "outdoor"), ("foldable", "rigid"), ("manual", "automatic"),
                 ("internal", "external"), ("single", "dual"), ("wired", "wireless"), ("heavy", "light"),
                 ("removable", "fixed"), ("increase", "decrease"), ("include", "exclude")]
ANTONYMS = {}
for a, b in ANTONYM_PAIRS:
    ANTONYMS[a] = b
    ANTONYMS[b] = a

# unit alias -> (dimension, factor to base unit)
UNITS = {
    "second": ("time", 1), "seconds": ("time", 1), "sec": ("time", 1), "s": ("time", 1),
    "minute": ("time", 60), "minutes": ("time", 60), "min": ("time", 60), "mins": ("time", 60),
    "hour": ("time", 3600), "hours": ("time", 3600), "hr": ("time", 3600), "hrs": ("time", 3600), "h": ("time", 3600),
    "day": ("time", 86400), "days": ("time", 86400),
    "week": ("time", 604800), "weeks": ("time", 604800),
    "month": ("time", 2629800), "months": ("time", 2629800),
    "year": ("time", 31557600), "years": ("time", 31557600),
    "g": ("mass", 1), "gram": ("mass", 1), "grams": ("mass", 1), "kg": ("mass", 1000), "kilograms": ("mass", 1000),
    "kilogram": ("mass", 1000),
    "mm": ("length", 1), "millimeters": ("length", 1), "cm": ("length", 10), "centimeters": ("length", 10),
    "m": ("length", 1000), "meter": ("length", 1000), "meters": ("length", 1000), "metres": ("length", 1000),
    "km": ("length", 1e6), "kilometers": ("length", 1e6), "kilometres": ("length", 1e6),
    "inch": ("length", 25.4), "inches": ("length", 25.4),
    "w": ("power", 1), "watt": ("power", 1), "watts": ("power", 1), "kw": ("power", 1000),
    "wh": ("energy", 1), "kwh": ("energy", 1000),
    "pa": ("pressure", 1), "bar": ("pressure", 100000),
    "ml": ("volume", 1), "l": ("volume", 1000), "liter": ("volume", 1000), "liters": ("volume", 1000),
    "litres": ("volume", 1000),
    "db": ("sound", 1), "mp": ("resolution", 1), "%": ("percent", 1), "percent": ("percent", 1),
}
# Canonical display unit per dimension for suggested corrections.
_NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?:-\s*)?([A-Za-z%]+)?")
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().replace("’", "'"))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS and not t.replace(".", "").isdigit()]


def stem(tok: str) -> str:
    for suf in ("ing", "es", "s", "ed"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


@dataclass(frozen=True)
class Quantity:
    value: float          # raw value as written
    unit: str             # unit as written (lower-case)
    dimension: str
    base_value: float     # value in the dimension's base unit
    span: tuple[int, int]  # character span in the source text


def extract_quantities(text: str) -> list[Quantity]:
    out = []
    for m in _NUM_RE.finditer(text):
        raw, unit = m.group(1), (m.group(2) or "").lower()
        if unit not in UNITS:
            continue
        value = float(raw.replace(",", ""))
        dim, factor = UNITS[unit]
        out.append(Quantity(value, unit, dim, value * factor, (m.start(), m.end())))
    return out


def quantities_match(a: Quantity, b: Quantity, rel_tol: float = 0.01) -> bool:
    if a.dimension != b.dimension:
        return False
    denom = max(abs(a.base_value), abs(b.base_value), 1e-9)
    return abs(a.base_value - b.base_value) / denom <= rel_tol


def has_negation(text: str) -> bool:
    toks = tokenize(text)
    if any(t in NEGATIONS or t.endswith("n't") for t in toks):
        return True
    return "comes without" in text.lower()


def antonym_conflict(claim: str, evidence: str) -> bool:
    c, e = set(tokenize(claim)), set(tokenize(evidence))
    for w in c:
        anti = ANTONYMS.get(w)
        if anti and anti in e and w not in e:
            return True
    return False


def split_sentences(text: str) -> list[tuple[str, int, int]]:
    """Split into sentences, returning (sentence, start, end) spans over the original text."""
    out = []
    for m in re.finditer(r"(?:[^.!?]|\.(?=\d))+[.!?]*", text):
        s = m.group(0)
        stripped = s.strip()
        if not stripped:
            continue
        start = m.start() + (len(s) - len(s.lstrip()))
        out.append((stripped, start, start + len(stripped)))
    return out
