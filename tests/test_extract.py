import pytest

from factcheck.extract import check_worthiness, extract_claims


@pytest.mark.parametrize("s,ok", [
    ("Is this the comfiest pair you will ever own?", False),
    ("Order yours today and ride into summer.", False),
    ("We absolutely love how these bikes feel!", False),
    ("Wow!", False),
    ("Spring commuting just got easier.", False),
    ("The Veltrix Aero lasts 6 hours on one charge.", True),
    ("The Zentor Q9 lasts 12 hours on one charge.", True),
    ("The battery recharges in 4 hours from the wall.", True),
])
def test_check_worthiness(checker, s, ok):
    assert check_worthiness(s, checker.retriever.entities)[0] is ok


def test_extract_spans(checker):
    text = "Meet the Veltrix Aero. The Veltrix Aero lasts 6 hours on one charge."
    out = extract_claims(text, checker.retriever.entities)
    assert len(out) == 2 and [o.check_worthy for o in out] == [False, True]
    assert text[out[1].start:out[1].end] == out[1].text
