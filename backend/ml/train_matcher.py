"""Train the resume↔job-description matcher artifacts.

Two artifacts:

1. TF-IDF vectorizer fit on ~20K real Naukri job descriptions + all training
   resumes. This defines the vocabulary and inverse document frequency of the
   real world of job text, so similarity between a resume and a job
   description is computed in a space learned from real postings — not from
   hand-picked weights.

2. Data-driven skill weights: every skill in the scorer's dictionary is
   looked up across the Naukri corpus; its document frequency gives an IDF.
   Rare, specific skills (PyTorch, Kubernetes) count more toward the match
   score than skills almost every posting mentions (Communication, SQL).
   Weights are relative to the corpus median, clipped to [0.5, 2.0].

Evaluation: leave-one-out retrieval on the labelled resume dataset — for each
held-out resume, cosine similarity to per-role centroid vectors built from the
other resumes. Reports the fraction of resumes whose own role ranks first
(rank-1 accuracy) and top-3, validating that the TF-IDF space groups real
resumes by role before any of it is used in scoring.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import MATCHER_PATH, METRICS_PATH
from .data_sources import ensure_raw_datasets, load_naukri_listings, load_resume_dataset

CORPUS_SAMPLE = 20_000


def _skill_term_stats(skills: dict[str, list[str]], corpus_texts: list[str]) -> dict:
    """Document frequency of each skill's aliases across the Naukri corpus."""
    lowered = [t.lower() for t in corpus_texts]
    n_docs = len(lowered)
    stats: dict[str, dict] = {}
    for canonical, aliases in skills.items():
        df = 0
        for text in lowered:
            if any(alias in text for alias in aliases):
                df += 1
        idf = math.log(1.0 + n_docs / (1.0 + df))
        stats[canonical] = {"doc_freq": df, "doc_freq_frac": round(df / n_docs, 4)}
        stats[canonical]["idf"] = round(idf, 4)
    return stats


def _relative_weights(stats: dict[str, dict]) -> dict[str, float]:
    idfs = [v["idf"] for v in stats.values()]
    median_idf = float(np.median(idfs)) if idfs else 1.0
    weights = {}
    for canonical, v in stats.items():
        w = v["idf"] / median_idf if median_idf else 1.0
        weights[canonical] = round(min(2.0, max(0.5, w)), 3)
    return weights


def _retrieval_eval(X, y) -> dict:
    """Leave-one-out role-centroid retrieval in the fitted TF-IDF space."""
    classes = sorted(y.unique())
    Xn = normalize(X)
    y_arr = y.values
    hits1 = hits3 = 0
    for i in range(Xn.shape[0]):
        own = Xn[i]
        rest = Xn[np.arange(Xn.shape[0]) != i]
        rest_y = y_arr[np.arange(len(y_arr)) != i]
        centroids = []
        for c in classes:
            mask = rest_y == c
            if not mask.any():
                centroids.append(np.zeros(Xn.shape[1]))
            else:
                centroids.append(np.asarray(rest[mask].mean(axis=0)).ravel())
        centroids = np.vstack(centroids)
        own_dense = np.asarray(own.todense()).ravel()
        sims = centroids @ own_dense
        order = np.argsort(sims)[::-1]
        true_i = classes.index(y_arr[i])
        if order[0] == true_i:
            hits1 += 1
        if true_i in order[:3]:
            hits3 += 1
    n = Xn.shape[0]
    return {"rank1": round(hits1 / n, 4), "top3": round(hits3 / n, 4), "n": n}


def train() -> dict:
    started = time.time()
    ensure_raw_datasets()
    resumes = load_resume_dataset()
    naukri = load_naukri_listings()
    corpus = naukri["jobDescription"].dropna().astype(str).tolist()[:CORPUS_SAMPLE]
    corpus = [c for c in corpus if len(c.strip()) > 80]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=3,
        max_features=150_000,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    jd_vectors = vectorizer.fit_transform(corpus)
    resume_vectors = vectorizer.transform(resumes["Resume"])

    retrieval = _retrieval_eval(resume_vectors, resumes["Category"])

    # Skill document frequencies over a wider slice (titles + skills + JDs).
    tags = naukri["tagsAndSkills"].fillna("").astype(str).tolist()[:CORPUS_SAMPLE]
    jds = [c.replace("\n", " ") for c in corpus]
    from .skills_dictionary import SKILLS  # single source of truth for the scorer

    stats = _skill_term_stats(SKILLS, jds + tags)
    weights = _relative_weights(stats)

    metrics = {
        "model": "matcher",
        "algorithm": "TF-IDF vectorizer fit on real postings (vocabulary/IDF) + role-centroid retrieval",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": {
            "naukri_descriptions": len(corpus),
            "naukri_source_rows": int(len(naukri)),
            "resumes": int(len(resumes)),
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
        },
        "retrieval_eval": retrieval,
        "skill_weight_summary": {
            "skills": len(weights),
            "most_rare": sorted(weights.items(), key=lambda kv: -kv[1])[:5],
            "most_common": sorted(weights.items(), key=lambda kv: kv[1])[:5],
        },
        "limitations": (
            "Cosine similarity measures lexical overlap in a real-postings vocabulary — "
            "it does not understand meaning the way a large language model would. It is "
            "combined with the role classifier and the deterministic evidence checks, "
            "never used alone."
        ),
        "training_seconds": round(time.time() - started, 1),
    }

    joblib.dump(
        {"vectorizer": vectorizer, "skill_weights": weights, "skill_stats": stats,
         "trained_at": metrics["trained_at"]},
        MATCHER_PATH,
    )

    existing = {}
    if METRICS_PATH.exists():
        existing = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    existing["matcher"] = metrics
    METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    print(f"[matcher] vocab={metrics['corpus']['vocabulary_size']} retrieval rank1={retrieval['rank1']} top3={retrieval['top3']}")
    print(f"[matcher] saved -> {MATCHER_PATH} ({metrics['training_seconds']}s)")
    return metrics


if __name__ == "__main__":
    train()
