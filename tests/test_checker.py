import re

import pytest

from factcheck.checker import FactChecker
from factcheck.llm_adapter import KeywordStubAdapter, LLMAdapter


def ev(by_product, product, key):
    return next(s for s in by_product[product]["sentences"] if key in s)


def test_supported_numeric(checker, by_product):
    assert checker.verify(ev(by_product, "Veltrix Aero", "battery life")).label == "SUPPORTED"


def test_refuted_numeric_with_correction(checker, by_product):
    sent = ev(by_product, "Ridgeline E5", "hub motor")
    w = int(re.search(r"(\d+) W", sent).group(1))
    wrong = 250 if w != 250 else 500
    v = checker.verify(f"The Ridgeline E5 is powered by a {wrong} W motor.")
    assert v.label == "REFUTED"
    assert v.correction["type"] == "numeric"
    assert f"{w} W" in v.correction["suggested_text"]


def test_correction_keeps_claim_unit(checker, by_product):
    sent = ev(by_product, "Metro Volt", "weighs")
    kg = int(re.search(r"(\d+) kg", sent).group(1))
    wrong = (kg + 3) * 1000
    v = checker.verify(f"The Metro Volt weighs {wrong} grams including the battery.")
    assert v.label == "REFUTED"
    assert f"{kg * 1000} grams" in v.correction["suggested_text"]


def test_refuted_negation(checker, by_product):
    sent = ev(by_product, "Veltrix Aero", "does not support")
    feat = sent.split("does not support ")[1].rstrip(".")
    assert checker.verify(f"The Veltrix Aero supports {feat}.").label == "REFUTED"


def test_refuted_antonym_with_fix(checker, by_product):
    sent = ev(by_product, "Crema Forge", "boiler")
    right = "single" if "single" in sent else "dual"
    wrong = "dual" if right == "single" else "single"
    v = checker.verify(f"The Crema Forge is a {wrong} boiler machine.")
    assert v.label == "REFUTED"
    assert v.correction["type"] == "antonym" and right in v.correction["suggested_text"]


def test_unknown_entity_is_nei(checker):
    assert checker.verify("The Halvex Prime weighs 20 kg including the battery.").label == "NOT ENOUGH INFO"


def test_unstated_fact_is_nei(checker):
    assert checker.verify("The Lyra Band is sold in 30 countries.").label == "NOT ENOUGH INFO"


def test_verdict_has_evidence_and_probs(checker):
    d = checker.verify("The Tempo Arc has a 1.4-inch display.").to_dict()
    assert d["evidence"] and abs(sum(d["probabilities"].values()) - 1) < 1e-6
    assert d["evidence"][0]["product"] == "Tempo Arc"


def test_supported_has_no_correction(checker, by_product):
    assert checker.verify(ev(by_product, "Skyvane S2", "flies")).correction is None


def test_untrained_raises(docs):
    with pytest.raises(RuntimeError):
        FactChecker(docs).verify("anything at all")


def test_training_accuracy_reasonable(checker, claims):
    preds = [checker.verify(c["claim"]).label for c in claims]
    acc = sum(p == c["label"] for p, c in zip(preds, claims)) / len(claims)
    assert acc >= 0.9


def test_stub_adapter_used_when_given(data_dir):
    fc = FactChecker.from_data_dir(data_dir, adapter=KeywordStubAdapter())
    v = fc.verify("The Veltrix Aero supports spatial audio.")
    assert v.signals["adapter_label"] in {"SUPPORTED", "NOT ENOUGH INFO"}


def test_llm_adapter_parses_reply_with_fake_fn():
    a = LLMAdapter(lambda prompt: "Answer: refuted")
    assert a.judge("x", ["y"]) == "REFUTED"
    assert LLMAdapter(lambda p: "unsure").judge("x", ["y"]) == "NOT ENOUGH INFO"


def test_check_draft_summary(checker, data_dir):
    rep = checker.check_draft((data_dir / "drafts" / "product_copy_earbuds.txt").read_text())
    s = rep["summary"]
    assert s["checked_claims"] == 5
    assert s["REFUTED"] == 2 and s["SUPPORTED"] == 2 and s["NOT ENOUGH INFO"] == 1
    assert s["publish_ready"] is False


def test_clean_draft_publish_ready(checker, by_product):
    text = " ".join([ev(by_product, "Veltrix Aero", "battery life"), ev(by_product, "Veltrix Aero", "earbud weighs")])
    assert checker.check_draft(text)["summary"]["publish_ready"] is True
