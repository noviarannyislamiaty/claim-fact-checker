import pytest

from factcheck.textutils import (antonym_conflict, content_tokens, extract_quantities, has_negation,
                                 quantities_match, split_sentences, stem)


def test_extracts_value_and_unit():
    q = extract_quantities("It lasts 12 hours.")[0]
    assert (q.value, q.unit, q.dimension) == (12.0, "hours", "time")


def test_hyphenated_unit():
    q = extract_quantities("a 3-year warranty")[0]
    assert q.value == 3 and q.dimension == "time"


def test_decimal_and_thousands():
    qs = extract_quantities("1.5 liters and 1,200 grams")
    assert [q.value for q in qs] == [1.5, 1200.0]


def test_ignores_bare_numbers():
    assert extract_quantities("Over 40,000 units were sold in 2025") == []


@pytest.mark.parametrize("a,b", [("12 hours", "720 minutes"), ("1.2 kg", "1200 grams"), ("2 years", "24 months"),
                                 ("8 km", "8000 meters"), ("1.5 liters", "1500 ml")])
def test_unit_conversion_matches(a, b):
    assert quantities_match(extract_quantities(a)[0], extract_quantities(b)[0])


def test_different_values_do_not_match():
    assert not quantities_match(extract_quantities("10 hours")[0], extract_quantities("12 hours")[0])


def test_different_dimensions_never_match():
    assert not quantities_match(extract_quantities("60 minutes")[0], extract_quantities("60 grams")[0])


@pytest.mark.parametrize("text", ["It does not support GPS.", "It lacks GPS.", "It comes without GPS.",
                                  "It doesn't support GPS.", "There is no GPS."])
def test_negation_detected(text):
    assert has_negation(text)


def test_no_negation():
    assert not has_negation("It supports GPS and night mode.")


def test_antonym_conflict():
    assert antonym_conflict("a glossy finish", "has a matte finish")


def test_antonym_not_flagged_when_word_present_in_evidence():
    assert not antonym_conflict("a matte finish", "a matte finish, never glossy")


def test_split_sentences_keeps_decimals_and_spans():
    text = "It holds 1.5 liters. Great! Is it fast?"
    sents = split_sentences(text)
    assert [s for s, _, _ in sents] == ["It holds 1.5 liters.", "Great!", "Is it fast?"]
    for s, a, b in sents:
        assert text[a:b] == s


def test_content_tokens_drop_stopwords_and_numbers():
    assert content_tokens("The bike has 500 W of power") == ["bike", "w", "power"]


def test_stem():
    assert stem("supports") == "support" and stem("charging") == "charg"
