import json
from collections import Counter

from factcheck.corpus import build_claims, build_corpus, CATEGORIES, UNKNOWN_PRODUCTS


def test_corpus_size(docs):
    assert len(docs) == 50
    assert sum(len(d["sentences"]) for d in docs) == 500


def test_claims_balanced(claims):
    assert len(claims) == 150
    assert Counter(c["label"] for c in claims) == {"SUPPORTED": 50, "REFUTED": 50, "NOT ENOUGH INFO": 50}


def test_generation_is_deterministic():
    a = build_claims(build_corpus(7), 11)
    b = build_claims(build_corpus(7), 11)
    assert a == b


def test_all_titles_marked_fictional(data_dir):
    data = json.loads((data_dir / "corpus.json").read_text())
    assert "fictional" in data["client"]
    assert all("(fictional)" in d["title"] for d in data["documents"])


def test_gold_sentence_contains_product(claims, docs):
    by_id = {d["doc_id"]: d for d in docs}
    for c in claims:
        if c["gold_sentence"] >= 0:
            assert by_id[c["doc_id"]]["product"] in by_id[c["doc_id"]]["sentences"][c["gold_sentence"]]


def test_numeric_refuted_claims_differ_from_evidence(claims, docs):
    from factcheck.textutils import extract_quantities, quantities_match
    by_id = {d["doc_id"]: d for d in docs}
    for c in claims:
        if c["label"] == "REFUTED" and c["kind"] == "numeric":
            ev = by_id[c["doc_id"]]["sentences"][c["gold_sentence"]]
            assert not quantities_match(extract_quantities(c["claim"])[0], extract_quantities(ev)[0])


def test_unit_conversion_claims_are_equivalent(claims, docs):
    from factcheck.textutils import extract_quantities, quantities_match
    by_id = {d["doc_id"]: d for d in docs}
    conv = [c for c in claims if c["kind"] == "unit_conversion"]
    assert conv
    for c in conv:
        ev = by_id[c["doc_id"]]["sentences"][c["gold_sentence"]]
        assert quantities_match(extract_quantities(c["claim"])[0], extract_quantities(ev)[0])


def test_unknown_products_not_in_corpus(docs):
    names = {d["product"] for d in docs}
    assert not names & set(UNKNOWN_PRODUCTS)


def test_ten_categories():
    assert len(CATEGORIES) == 10


def test_drafts_written(data_dir):
    assert len(list((data_dir / "drafts").glob("*.txt"))) == 2
