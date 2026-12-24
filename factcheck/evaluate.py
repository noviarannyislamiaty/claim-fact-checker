"""Cross-validated evaluation, retrieval recall and demo figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import LABELS
from .checker import FactChecker
from .corpus import load_claims, load_corpus
from .model import OverlapBaseline, cross_validate
from .retrieval import HybridRetriever


def retrieval_recall(documents, rows, ks=(1, 3, 5)) -> dict:
    gold = [r for r in rows if r["gold_sentence"] >= 0]
    out = {"n_claims_with_gold": len(gold)}
    configs = {"bm25_only": (1.0, 0.0), "tfidf_only": (0.0, 0.0), "hybrid": (0.5, 0.0),
               "hybrid_entity_boost": (0.5, 1.0)}
    for name, (alpha, boost) in configs.items():
        r = HybridRetriever(documents, alpha=alpha, entity_boost=boost)
        hits = {k: 0 for k in ks}
        for row in gold:
            res = r.search(row["claim"], k=max(ks), entity="auto" if boost else None)
            ids = [(h.sentence.doc_id, h.sentence.sent_idx) for h in res]
            for k in ks:
                hits[k] += (row["doc_id"], row["gold_sentence"]) in ids[:k]
        out[name] = {f"recall@{k}": round(hits[k] / len(gold), 4) for k in ks}
    return out


def run_evaluation(data_dir: str | Path, out_dir: str | Path, folds: int = 5) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = load_corpus(data_dir / "corpus.json")
    rows = load_claims(data_dir / "claims.csv")
    fc = FactChecker(docs)
    X = fc.featurize([r["claim"] for r in rows])
    y = [r["label"] for r in rows]
    overlap = OverlapBaseline.score([r["claim"] for r in rows], fc.retriever)
    cv = cross_validate(X, y, overlap, folds=folds)
    preds = cv.pop("predictions")
    # error analysis by claim kind
    by_kind = {}
    for r, p in zip(rows, preds["logistic_regression"]):
        d = by_kind.setdefault(r["kind"], {"n": 0, "correct_lr": 0})
        d["n"] += 1
        d["correct_lr"] += int(p == r["label"])
    for r, p in zip(rows, preds["overlap_baseline"]):
        d = by_kind[r["kind"]]
        d["correct_baseline"] = d.get("correct_baseline", 0) + int(p == r["label"])
    errors = [{"claim_id": r["claim_id"], "claim": r["claim"], "gold": r["label"], "pred": p, "kind": r["kind"]}
              for r, p in zip(rows, preds["logistic_regression"]) if p != r["label"]]
    fc.fit(rows)
    result = {"dataset": {"documents": len(docs), "sentences": len(fc.retriever.sentences), "claims": len(rows),
                          "label_counts": {lab: y.count(lab) for lab in LABELS}},
              "cv": cv, "accuracy_by_kind": by_kind, "cv_errors": errors,
              "retrieval": retrieval_recall(docs, rows), "coefficients_full_fit": fc.coefficients()}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


SERIES = {"lr": "#257de0", "base": "#f47230"}


def plot_confusion(result: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    short = ["SUPPORTED", "REFUTED", "NEI"]
    for ax, key, title in [(axes[0], "logistic_regression", "Signals + logistic regression"),
                           (axes[1], "overlap_baseline", "Naive overlap baseline")]:
        m = np.array(result["cv"][key]["confusion_matrix"])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=m.sum(axis=1).max())
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=13,
                        color="white" if m[i, j] > m.max() * 0.55 else "#191919")
        ax.set_xticks(range(3), short)
        ax.set_yticks(range(3), short)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Gold label")
        ax.set_title(f"{title}\nmacro-F1 {result['cv'][key]['macro_f1']:.3f} ({result['cv']['folds']}-fold CV)",
                     fontsize=11)
    fig.suptitle("Claim verification confusion matrices (150 synthetic claims)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_per_class_f1(result: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(3)
    w = 0.36
    for off, key, name, col in [(-w / 2 - 0.01, "logistic_regression", "Signals + LR", SERIES["lr"]),
                                (w / 2 + 0.01, "overlap_baseline", "Overlap baseline", SERIES["base"])]:
        vals = [result["cv"][key]["per_class"][lab]["f1"] for lab in LABELS]
        bars = ax.bar(x + off, vals, w, color=col, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color="#191919")
    ax.set_xticks(x, ["SUPPORTED", "REFUTED", "NOT ENOUGH INFO"])
    ax.set_ylim(0, 1.25)
    ax.set_ylabel("F1 (cross-validated)")
    ax.set_title("Per-class F1: the baseline can never flag a refuted claim", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_annotated_draft(report: dict, path: Path, title: str):
    """Static PNG rendering of an annotated draft: one row per sentence with its verdict tag."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import textwrap
    colors = {"SUPPORTED": ("#d6f5dd", "SUPPORTED"), "REFUTED": ("#fbd9d9", "REFUTED"),
              "NOT ENOUGH INFO": ("#fdf0c4", "NOT ENOUGH INFO"), None: ("#f1f1f1", "not checked")}
    rows = []
    for it in report["sentences"]:
        v = it.get("verdict")
        lab = v["label"] if v else None
        extra = ""
        if v and v.get("correction"):
            extra = "Fix: " + v["correction"]["suggested_text"]
        elif v and v["label"] == "SUPPORTED" and v["evidence"]:
            extra = "Evidence " + v["evidence"][0]["doc_id"]
        rows.append((it["sentence"], lab, extra))
    h = 0.9 + 0.62 * len(rows)
    fig, ax = plt.subplots(figsize=(11, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(rows))
    ax.axis("off")
    for i, (sent, lab, extra) in enumerate(rows):
        y = len(rows) - i - 0.5
        bg, tag = colors[lab]
        ax.add_patch(plt.Rectangle((0.0, y - 0.42), 1.0, 0.84, color=bg, lw=0))
        ax.text(0.01, y + 0.12, textwrap.shorten(sent, 95), fontsize=10, va="center", color="#191919")
        ax.text(0.01, y - 0.2, textwrap.shorten(extra, 110), fontsize=8.5, va="center", color="#444444")
        ax.text(0.99, y + 0.12, tag, fontsize=9, va="center", ha="right", color="#191919", weight="bold")
    ax.set_title(title, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
