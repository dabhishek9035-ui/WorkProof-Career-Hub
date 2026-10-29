"""Train the fake-job-posting fraud classifier.

Data: EMSCAD — the "Real / Fake Job Posting Prediction" dataset of ~15.9K
real online job postings, ~4.3% of which are confirmed fraudulent. The
train/validation/test split ships with the dataset, so test metrics here are
on postings the model has never seen.

Model: word TF-IDF (unigrams + bigrams, sublinear) + logistic regression with
calibrated probabilities, so the reported number behaves like a probability.

Transparency rule (from the product spec): the classifier is ONE signal
alongside the deterministic rules — its output is surfaced as a finding with
the contributing words, never as a single opaque verdict.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .config import (
    FRAUD_DECISION_THRESHOLD,
    FRAUD_HIGH_THRESHOLD,
    FRAUD_MODEL_PATH,
    METRICS_PATH,
)
from .data_sources import ensure_raw_datasets, load_fraud_dataset


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=300_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                CalibratedClassifierCV(
                    LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )


def _metrics_at_threshold(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "false_positives_on_real_postings": int(fp),
        "false_negative_rate": round(float(fn / (fn + tp)), 4) if (fn + tp) else 0.0,
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def train() -> dict:
    started = time.time()
    ensure_raw_datasets()
    train_df, val_df, test_df = load_fraud_dataset()

    pipeline = build_pipeline()
    pipeline.fit(train_df["text"], train_df["fraudulent"])

    val_proba = pipeline.predict_proba(val_df["text"])[:, 1]
    test_proba = pipeline.predict_proba(test_df["text"])[:, 1]
    y_val, y_test = val_df["fraudulent"].values, test_df["fraudulent"].values

    metrics = {
        "model": "fraud_clf",
        "algorithm": "TF-IDF (word 1-2 grams, sublinear) + calibrated logistic regression",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "EMSCAD — Real / Fake Job Posting Prediction (Kaggle mirror)",
            "train_postings": int(len(train_df)),
            "validation_postings": int(len(val_df)),
            "test_postings": int(len(test_df)),
            "fraud_rate": round(float(train_df["fraudulent"].mean()), 4),
        },
        "test_roc_auc": round(float(roc_auc_score(y_test, test_proba)), 4),
        "test_average_precision": round(float(average_precision_score(y_test, test_proba)), 4),
        "val_roc_auc": round(float(roc_auc_score(y_val, val_proba)), 4),
        "operating_point": _metrics_at_threshold(y_test, test_proba, FRAUD_DECISION_THRESHOLD),
        "high_severity_point": _metrics_at_threshold(y_test, test_proba, FRAUD_HIGH_THRESHOLD),
        "limitations": (
            "Trained on 2012-2020 English postings scraped from classified sites; fraud "
            "patterns evolve, so the classifier is one signal among ten deterministic "
            "checks, never a verdict. Its calibration was measured on the held-out test "
            "split, not on live offers."
        ),
        "training_seconds": round(time.time() - started, 1),
    }

    joblib.dump(
        {
            "pipeline": pipeline,
            "decision_threshold": FRAUD_DECISION_THRESHOLD,
            "high_threshold": FRAUD_HIGH_THRESHOLD,
            "trained_at": metrics["trained_at"],
        },
        FRAUD_MODEL_PATH,
    )

    existing = {}
    if METRICS_PATH.exists():
        existing = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    existing["fraud_clf"] = metrics
    METRICS_PATH.write_text(json.dumps(metrics if not existing else existing, indent=2), encoding="utf-8")

    print(f"[fraud_clf] test ROC-AUC={metrics['test_roc_auc']} AP={metrics['test_average_precision']}")
    print(f"[fraud_clf] operating point @{FRAUD_DECISION_THRESHOLD}: {metrics['operating_point']}")
    print(f"[fraud_clf] high point @{FRAUD_HIGH_THRESHOLD}: {metrics['high_severity_point']}")
    print(f"[fraud_clf] saved -> {FRAUD_MODEL_PATH} ({metrics['training_seconds']}s)")
    return metrics


def explain(text: str, pipeline: Pipeline, top_k: int = 6) -> list[tuple[str, float]]:
    """Top contributing n-grams for one text, from the linear model's weights.

    CalibratedClassifierCV wraps several internal LR fits; we average their
    coefficients so the explanation reflects the whole ensemble. Works across
    sklearn versions (the fitted estimator sits at `.estimator` in recent
    versions, directly on the wrapper in older ones).
    """
    vectorizer = pipeline.named_steps["tfidf"]
    calibrated = pipeline.named_steps["clf"]
    coef_rows = []
    for wrapper in calibrated.calibrated_classifiers_:
        estimator = getattr(wrapper, "estimator", wrapper)
        coef_rows.append(estimator.coef_.ravel())
    coefs = np.mean(coef_rows, axis=0)
    vec = vectorizer.transform([text])
    contrib = vec.multiply(coefs).toarray().ravel()
    top_idx = np.argsort(np.abs(contrib))[::-1][:top_k]
    names = vectorizer.get_feature_names_out()
    return [(names[i], float(contrib[i])) for i in top_idx if contrib[i] != 0]


if __name__ == "__main__":
    train()
