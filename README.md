# Claim Fact-Checker with Evidence Retrieval

Checks product copy and AI-drafted blog posts against approved spec sheets before they are published.
Each factual sentence is marked **SUPPORTED**, **REFUTED** or **NOT ENOUGH INFO**. The tool cites the
evidence sentence it used, and for refuted numbers or wrong adjectives it suggests a corrected sentence.

> **All data is synthetic.** The client (*Brightline Copy Studio*), the 50 products, their makers and the
> places they are assembled in are fictional and were generated for this demo. No real brands, people or
> health or political claims are involved.

## Client problem (fictional)

Brightline Copy Studio is a B2B marketing agency. It writes product pages and blog posts for hardware
clients, and part of that copy is now drafted by AI. Every claim has to be backed by the client's spec
sheet or another approved source. Typical slips:

* **Wrong number:** "battery lasts 12 hours" when the spec sheet says 10.
* **Flipped negation:** "supports wireless charging" when the sheet says it does *not*.
* **Antonym swap:** "glossy finish" when the sheet says matte.
* **Invented facts:** awards, sales figures or ratings that appear in no approved source.
* **Wrong product:** a correct spec attached to a product the agency has no sheet for.

Reading everything by hand is slow and error-prone. A plain keyword-overlap check misses all of the
traps above, because a sentence with a wrong number still shares almost every word with the right one.

## Solution

```
draft text
  └─ claim extraction: sentence split + check-worthiness filter
       (skips questions, calls to action, opinions and sentences with no product or quantity)
        └─ evidence retrieval: BM25 + TF-IDF hybrid over 500 spec-sheet sentences, top-k=5,
             plus an entity boost for the product the claim names
              └─ verification signals (14 features)
                   • entity: known product / unknown product-like name only
                   • retrieval scores and claim-term coverage
                   • numeric/unit consistency: 30+ unit aliases in 10 dimensions (h↔min, kg↔g, years↔months, …)
                   • negation mismatch (not / lacks / without / doesn't …) × coverage
                   • antonym conflict (matte/glossy, single/dual, …) × coverage
                   • proper-noun swap
              └─ logistic regression (standardised, class-balanced) → label + probability
                   └─ corrections: numeric fix kept in the claim's own unit, antonym fix,
                        or the evidence sentence as a rewrite
                        └─ outputs: JSON report, colour-coded HTML with citations, CLI, FastAPI
```

Module map (`factcheck/`): `corpus.py` (synthetic data), `textutils.py` (quantities, units,
negation, antonyms, sentence split), `retrieval.py` (hybrid retriever, entity index), `features.py`
(signals), `model.py` (classifier, baseline, cross-validation), `extract.py` (check-worthiness),
`checker.py` (pipeline and corrections), `report.py` (HTML/JSON), `api.py` (FastAPI), `cli.py`,
`llm_adapter.py` (optional LLM/NLI interface).

## Data (generated, saved in `data/`)

| Item | Count |
|---|---|
| Spec sheets (10 product categories × 5 fictional products) | 50 docs / 500 sentences |
| Labeled claims (`data/claims.csv`) | 150: 50 SUPPORTED / 50 REFUTED / 50 NOT ENOUGH INFO |
| Demo drafts (`data/drafts/`) | 2 (an e-bike blog roundup and an earbuds product page) |

Claim types: paraphrased numbers, unit conversions (e.g. 1.4 kg → "1400 grams"), wrong numbers,
negated features, positive claims about explicitly unsupported features, antonym swaps, wrong
assembly place, unknown products that carry a real spec value, unstated facts (awards, ratings,
sales) and features the sheet never mentions. Run `python -m factcheck generate` to rebuild the data;
the seed is fixed, so the output is the same every time.

## Measured results

All numbers below come from `python -m factcheck demo` (also saved in `outputs/metrics.json`).
Evaluation uses 5-fold stratified cross-validation on the 150 claims with out-of-fold predictions pooled.

| Model | Macro-F1 | Accuracy | F1 SUPPORTED | F1 REFUTED | F1 NEI |
|---|---|---|---|---|---|
| **Signals + logistic regression** | **0.934** | **0.933** | 0.970 | 0.909 | 0.922 |
| Naive overlap baseline (threshold tuned per fold) | 0.446 | 0.553 | 0.597 | 0.000 | 0.741 |

* Per-fold macro-F1 for the logistic regression: 0.933, 0.868, 0.933, 0.967, 0.967 (std 0.036).
* The baseline **never** outputs REFUTED. It labelled 37 of the 50 refuted claims as SUPPORTED, which is
  the failure the client is worried about.
* Accuracy by trap type (LR vs baseline): negation 16/16 vs 0/16, antonym 8/8 vs 0/8,
  unit conversion 8/8 vs 3/8, numeric 41/44 vs 17/44, unknown product 15/15 vs 15/15.
* Retrieval recall of the gold evidence sentence (100 claims that have one): hybrid with entity boost
  recall@1 0.96, recall@3 0.99, recall@5 1.00 (BM25 alone recall@5 0.99, TF-IDF alone 0.99).
* Demo drafts: each has 5 check-worthy claims (2 supported, 2 refuted, 1 not enough info), and each
  verdict matches how the draft was built. For example, "The Veltrix Aero lasts 6 hours on one charge" is refuted with the fix
  "…lasts 8 hours…" taken from DOC-001.

![Confusion matrices](docs/confusion_matrices.png)
![Per-class F1](docs/per_class_f1.png)
![Annotated draft](docs/annotated_product_copy_earbuds.png)

### Known errors (10 of 150 in cross-validation, listed in `outputs/metrics.json → cv_errors`)

* **Wrong place, 4 of 4 missed:** "built in Vessmoor" when the sheet says another town is predicted as NOT ENOUGH INFO
  rather than REFUTED. The proper-noun swap signal is too weak with only 8 place claims to learn from.
* **Synonym gap:** "holds up to 120 kg" was compared with the *assembled weight* sentence rather than
  "maximum load", so a true claim was flagged as refuted.
* **Unit collision:** "developed over 6 years" was compared with a warranty in years and flagged as refuted
  rather than NOT ENOUGH INFO.
* **Scope of "without":** "weighs 32 grams" vs "weighs 32 grams without the strap" triggered the negation signal.

These errors show the limits of lexical signals. An NLI or LLM second opinion through `llm_adapter.py` is the
intended next step.

## How to run

```bash
python3 -m pip install -r requirements.txt
python3 -m factcheck demo                        # data → CV metrics → PNGs → annotated drafts
python3 -m factcheck verify "The Veltrix Aero lasts 6 hours on one charge."
python3 -m factcheck check data/drafts/product_copy_earbuds.txt --html out.html --json out.json
#   exit code 2 when the draft is not publish-ready (usable as a CI / CMS gate)
python3 -m factcheck serve --port 8000           # POST /verify, /check, /check/html; GET /health
python3 -m pytest -q
```

Outputs: `outputs/*.annotated.html` (green/red/yellow highlights, each with a text label, citations and
suggested corrections), `outputs/*.report.json`, `outputs/metrics.json`, and `docs/*.png`.

## What is tested and what is not

**Tested (87 pytest tests, all passing):** unit parsing and conversion, negation and antonym detection,
decimal-safe sentence splitting with character spans, data balance and determinism, the label
logic of generated claims (refuted numbers really differ, converted units really match), entity
detection, retrieval ranking and recall@5 ≥ 0.95, each verification signal, end-to-end verdicts for
every trap type, numeric and antonym corrections (including keeping the claim's unit), the
check-worthiness filter, HTML escaping and labels, JSON round-trip, CV metrics with LR beating the
baseline, FastAPI endpoints and validation through `TestClient`, CLI commands and exit codes, PNG
generation, and the adapter plumbing with a deterministic stub and a fake LLM function.

**Not tested:**
* No real LLM or NLI model was called (no API key). `LLMAdapter` is only exercised with a fake function.
* The tool has not been run on real client copy or real spec sheets. The metrics are measured on synthetic data
  that follows templates, so they overstate accuracy on free-form marketing language.
* `serve` with a live uvicorn process was not tested; the API was tested in-process only.
* There is no OCR or PDF ingestion: spec sheets are expected as plain sentences (`data/corpus.json`).
