# WorkProof Career Hub

Evidence-based career platform for students: offer verification, an ML-backed
ATS-style resume scorer, a real-data job portal, and a grounded website
assistant.

## Run

```bash
# 1. Backend (serves the built frontend at / when present)
pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --reload

# 2. Frontend (optional — only when changing UI)
cd frontend && npm install && npm run dev    # dev server on :5173
npm run build                                # rebuild the dist the backend serves
```

## ML pipeline

The app is not driven by hardcoded demo data or arbitrary weights. Three
models are trained from real datasets and their held-out metrics are published
at **GET /api/models** (also stored in `backend/ml/models/metrics.json`).

| Model | Trained on | Metrics (held-out) | Used by |
|---|---|---|---|
| `fraud_clf` | EMSCAD Real/Fake Job Posting dataset — 15,907 real postings, 4.3% confirmed fraudulent (Kaggle mirror on HuggingFace) | ROC-AUC 0.963, avg precision 0.774; at the 0.8 high band: 96% precision, 2 false positives on 3,044 real test postings | 11th verification check: probability + the words that pushed it, alongside the 10 deterministic rules |
| `role_clf` | Resume Dataset — 962 labelled real resumes across 25 role families (Kaggle mirror on HuggingFace) | 5-fold CV accuracy 0.995, macro-F1 0.994, top-3 0.997 | Resume scorer "role & semantic alignment" component; shows which roles your resume reads as |
| `matcher` | ~20,000 real Naukri.com job descriptions + all training resumes (TF-IDF vocabulary/IDF) | Leave-one-out role retrieval: rank-1 0.994, top-3 0.996 | TF-IDF similarity resume↔JD; IDF-based weights for every skill (rare skills count more) |

### Data sources

- **HuggingFace mirrors of Kaggle datasets** (the Kaggle API needs credentials;
  the mirrors are the same data, public):
  `james-burton/fake_job_postings2` (EMSCAD), `Sachinkelenjaguri/Resume_dataset`,
  `muhammetakkurt/naukri-jobs-dataset` (~103K real Indian listings).
- **Live APIs**: [Remotive](https://remotive.com/api/remote-jobs) and
  [Arbeitnow](https://www.arbeitnow.com/api/job-board-api) public job feeds.
- **Official portal pointers** (hand-checked): AICTE National Internship
  Portal, PM Internship Scheme, TCS/Infosys/Wipro career pages.

Raw downloads are cached in `backend/ml/data/raw/`.

### Commands

```bash
python -m backend.scripts.train_all       # train all three models, write metrics.json
python -m backend.scripts.refresh_jobs    # rebuild the portal DB from real sources:
                                          #   Naukri dataset + live Remotive/Arbeitnow +
                                          #   official pointers. Every listing is scored by
                                          #   the fraud classifier; flagged ones land in
                                          #   "needs_review" with the probability recorded.
python -m pytest backend/tests            # 28 tests
```

The portal database (`backend/data/jobs_real.json` → SQLite) contains only real
postings, each with its original source URL. The old fabricated demo seed
(`backend/data/jobs.json`) is kept only as a fallback if the real file is
missing.

## How each part is evaluated now

- **Verify an offer** — 10 deterministic rules (each finding quotes its
  evidence and names its rule) + the trained fraud classifier reported as a
  finding with its probability and top contributing words. No single opaque
  score, by design. Classifier metrics are held-out test metrics.
- **Resume scorer** — 30% required-skill coverage weighted by real-posting
  IDF, 25% evidence of skills in project/experience bullets, 30% role
  alignment (trained classifier + TF-IDF similarity), 15% deterministic
  structure checks. The breakdown, predicted roles, model metrics, and
  integrity notes are returned in every response.
- **Jobs** — real listings from the pipeline above; statuses derive from the
  trained classifier plus source checks. Refresh any time with
  `refresh_jobs`.
- **Assistant** — TF-IDF retrieval over the curated knowledge base; answers
  only from KB passages and admits when a question is out of scope.
