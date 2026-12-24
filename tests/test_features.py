from factcheck.features import FEATURE_NAMES, compute_signals, coverage


def sig(checker, text):
    return compute_signals(text, checker.retriever).as_dict()


def _val(doc, key_word):
    return next(s for s in doc["sentences"] if key_word in s)


def test_vector_length(checker):
    s = compute_signals("The Veltrix Aero supports spatial audio.", checker.retriever)
    assert len(s.vector) == len(FEATURE_NAMES)


def test_numeric_match(checker, by_product):
    sent = _val(by_product["Veltrix Aero"], "battery life")
    assert sig(checker, sent)["number_match"] == 1.0


def test_numeric_mismatch(checker, by_product):
    sent = _val(by_product["Veltrix Aero"], "battery life")
    claim = sent.replace("up to ", "")
    import re
    n = int(re.search(r"(\d+) hours", claim).group(1))
    claim = claim.replace(f"{n} hours", f"{n + 5} hours")
    s = sig(checker, claim)
    assert s["number_mismatch"] == 1.0 and s["number_match"] == 0.0


def test_unit_converted_match(checker, by_product):
    import re
    sent = _val(by_product["Metro Volt"], "weighs")
    kg = int(re.search(r"(\d+) kg", sent).group(1))
    assert sig(checker, f"The Metro Volt weighs {kg * 1000} grams including the battery.")["number_match"] == 1.0


def test_negation_mismatch(checker, by_product):
    sent = _val(by_product["Veltrix Aero"], "does not support")
    feat = sent.split("does not support ")[1].rstrip(".")
    assert sig(checker, f"The Veltrix Aero supports {feat}.")["negation_mismatch"] == 1.0


def test_antonym_signal(checker, by_product):
    sent = _val(by_product["Metro Volt"], "frame")
    wrong = "foldable" if "rigid" in sent else "rigid"
    assert sig(checker, f"The Metro Volt is built on a {wrong} frame.")["antonym_conflict"] == 1.0


def test_unknown_entity_signal(checker):
    s = sig(checker, "The Zentor Q9 lasts 12 hours on one charge.")
    assert s["entity_unknown_only"] == 1.0 and s["entity_known"] == 0.0


def test_coverage_ignores_entity_words():
    assert coverage("The Veltrix Aero supports spatial audio.", "Spatial audio is great", "Veltrix Aero") == 1.0


def test_coverage_zero_when_no_terms():
    assert coverage("The Veltrix Aero.", "anything", "Veltrix Aero") == 0.0
