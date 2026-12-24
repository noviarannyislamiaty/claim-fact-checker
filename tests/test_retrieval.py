from factcheck.retrieval import EntityIndex, HybridRetriever


def test_entity_known(checker):
    assert checker.retriever.entities.find_known("Is the veltrix aero any good") == "Veltrix Aero"


def test_entity_unknown_candidate(checker):
    ents = checker.retriever.entities
    assert ents.find_known("The Zentor Q9 lasts 12 hours.") is None
    assert ents.unknown_only("The Zentor Q9 lasts 12 hours.")


def test_longest_name_wins():
    idx = EntityIndex(["Arc", "Tempo Arc"])
    assert idx.find_known("the Tempo Arc watch") == "Tempo Arc"


def test_entity_boost_restricts_top_hit(checker):
    hits = checker.retriever.search("lasts 8 hours on one charge Veltrix Aero", k=3)
    assert hits[0].sentence.product == "Veltrix Aero"


def test_scores_sorted(checker):
    hits = checker.retriever.search("battery life hours", k=5, entity=None)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_top_k_length(checker):
    assert len(checker.retriever.search("weight", k=7, entity=None)) == 7


def test_gold_sentence_retrieved_at_5(checker, claims):
    gold = [c for c in claims if c["gold_sentence"] >= 0]
    found = 0
    for c in gold:
        ids = [(h.sentence.doc_id, h.sentence.sent_idx) for h in checker.retriever.search(c["claim"], k=5)]
        found += (c["doc_id"], c["gold_sentence"]) in ids
    assert found / len(gold) >= 0.95


def test_alpha_one_is_pure_bm25(docs):
    r = HybridRetriever(docs, alpha=1.0, entity_boost=0.0)
    h = r.search("suction Pa", k=1, entity=None)[0]
    assert h.score == h.bm25


def test_empty_query_does_not_crash(checker):
    assert len(checker.retriever.search("the of and", k=3, entity=None)) == 3


def test_hit_to_dict(checker):
    d = checker.retriever.search("motor", k=1, entity=None)[0].to_dict()
    assert {"doc_id", "sentence_index", "text", "score"} <= set(d)
