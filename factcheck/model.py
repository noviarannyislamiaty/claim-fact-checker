"""Trainable verifier (logistic regression over verification signals) and a naive overlap baseline."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import LABELS
from .features import FEATURE_NAMES, coverage
from .retrieval import HybridRetriever


def make_classifier(seed: int = 0):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                              random_state=seed))


class OverlapBaseline:
    """Naive baseline: lexical overlap with the top BM25/TF-IDF sentence (no entity, number or negation logic).

    SUPPORTED if overlap >= threshold, otherwise NOT ENOUGH INFO. It can never say REFUTED, which is
    exactly the failure mode the client worried about. The threshold is tuned on training data only.
    """

    def __init__(self):
        self.threshold = 0.5

    @staticmethod
    def score(claims: list[str], retriever: HybridRetriever) -> np.ndarray:
        out = []
        for c in claims:
            hit = retriever.search(c, k=1, entity=None)[0]
            out.append(coverage(c, hit.sentence.text, None))
        return np.array(out)

    def fit(self, scores: np.ndarray, y: list[str]):
        best = (-1.0, 0.5)
        for t in np.linspace(0.05, 1.0, 20):
            f = f1_score(y, self.predict(scores, t), labels=list(LABELS), average="macro", zero_division=0)
            if f > best[0]:
                best = (f, float(t))
        self.threshold = best[1]
        return self

    def predict(self, scores: np.ndarray, threshold: float | None = None) -> list[str]:
        t = self.threshold if threshold is None else threshold
        return ["SUPPORTED" if s >= t else "NOT ENOUGH INFO" for s in scores]


def metrics(y_true, y_pred) -> dict:
    labels = list(LABELS)
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4), "support": int(sup[i])} for i, lab in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def cross_validate(X: np.ndarray, y: list[str], overlap_scores: np.ndarray, folds: int = 5, seed: int = 42) -> dict:
    y_arr = np.array(y)
    pred_lr = np.empty(len(y), dtype=object)
    pred_base = np.empty(len(y), dtype=object)
    fold_f1 = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y_arr):
        clf = make_classifier().fit(X[tr], y_arr[tr])
        pred_lr[te] = clf.predict(X[te])
        base = OverlapBaseline().fit(overlap_scores[tr], list(y_arr[tr]))
        pred_base[te] = base.predict(overlap_scores[te])
        fold_f1.append(f1_score(y_arr[te], pred_lr[te], labels=list(LABELS), average="macro", zero_division=0))
    lr_m = metrics(list(y_arr), list(pred_lr))
    lr_m["fold_macro_f1"] = [round(float(v), 4) for v in fold_f1]
    lr_m["fold_macro_f1_std"] = round(float(np.std(fold_f1)), 4)
    return {"logistic_regression": lr_m, "overlap_baseline": metrics(list(y_arr), list(pred_base)),
            "predictions": {"logistic_regression": list(pred_lr), "overlap_baseline": list(pred_base)},
            "folds": folds}


def coefficients(clf) -> dict:
    lr = clf.named_steps["logisticregression"]
    return {cls: dict(zip(FEATURE_NAMES, [round(float(v), 3) for v in lr.coef_[i]]))
            for i, cls in enumerate(lr.classes_)}
