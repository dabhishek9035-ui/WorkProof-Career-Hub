"""Train the resume role classifier.

Data: the Kaggle "Resume Dataset" — 962 real resumes across 25 role
categories (Java Developer, Data Science, Testing, DevOps Engineer, …).
Each resume is labelled with the role it belongs to.

Use in the product: given a resume, predict which roles it reads as, with
probabilities; given a job description, predict its role too. The overlap of
the two distributions drives the "role alignment" component of the ATS-style
match score — replacing the old heuristic of token-matching the job title.

Evaluation: stratified 5-fold cross-validation, reporting accuracy and
macro-F1, plus top-3 accuracy (the product shows top roles, not one verdict).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import METRICS_PATH, ROLE_MODEL_PATH
from .data_sources import ensure_raw_datasets, load_resume_dataset


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=120_000,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                CalibratedClassifierCV(
                    LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced"),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )


def train() -> dict:
    started = time.time()
    ensure_raw_datasets()
    df = load_resume_dataset()
    X, y = df["Resume"], df["Category"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_pipeline = build_pipeline()
    pred = cross_val_predict(cv_pipeline, X, y, cv=cv, n_jobs=-1)
    top3_pred = _cross_val_top3(X, y, cv)

    metrics = {
        "model": "role_clf",
        "algorithm": "TF-IDF (word 1-2 grams, sublinear) + calibrated logistic regression",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "Resume Dataset — 962 labelled resumes (Kaggle mirror)",
            "resumes": int(len(df)),
            "roles": int(df["Category"].nunique()),
            "roles_list": sorted(df["Category"].unique().tolist()),
        },
        "cv_accuracy": round(float(accuracy_score(y, pred)), 4),
        "cv_macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "cv_top3_accuracy": round(float(top3_pred), 4),
        "limitations": (
            "962 resumes, mostly IT roles; the classifier only recognises role families "
            "seen in training and says so by reporting its confidence. It predicts what "
            "the resume text reads as — not whether the candidate is good."
        ),
        "training_seconds": round(time.time() - started, 1),
    }

    final = build_pipeline()
    final.fit(X, y)
    joblib.dump(
        {"pipeline": final, "classes": sorted(y.unique().tolist()), "trained_at": metrics["trained_at"]},
        ROLE_MODEL_PATH,
    )

    existing = {}
    if METRICS_PATH.exists():
        existing = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    existing["role_clf"] = metrics
    METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print(f"[role_clf] CV accuracy={metrics['cv_accuracy']} macro-F1={metrics['cv_macro_f1']} top3={metrics['cv_top3_accuracy']}")
    print(f"[role_clf] saved -> {ROLE_MODEL_PATH} ({metrics['training_seconds']}s)")
    return metrics


def _cross_val_top3(X, y, cv) -> float:
    """Top-3 accuracy: the true role inside the 3 highest-probability classes."""
    import numpy as np

    oof = np.zeros((len(X), len(sorted(set(y)))))
    classes = sorted(set(y))
    class_to_i = {c: i for i, c in enumerate(classes)}
    for train_idx, test_idx in cv.split(X, y):
        pipe = build_pipeline()
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = pipe.predict_proba(X.iloc[test_idx])
        order = np.argsort(proba, axis=1)[:, -3:]
        for row, test_i in enumerate(test_idx):
            true_i = class_to_i[y.iloc[test_i]]
            if true_i in order[row]:
                oof[test_i, 0] = 1
    return float(oof[:, 0].mean())


if __name__ == "__main__":
    train()
