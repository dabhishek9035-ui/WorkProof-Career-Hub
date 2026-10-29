"""Shared paths and constants for the WorkProof ML pipeline."""

from __future__ import annotations

from pathlib import Path

ML_DIR = Path(__file__).resolve().parent
MODELS_DIR = ML_DIR / "models"
DATA_DIR = ML_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

FRAUD_MODEL_PATH = MODELS_DIR / "fraud_clf.joblib"
ROLE_MODEL_PATH = MODELS_DIR / "role_clf.joblib"
MATCHER_PATH = MODELS_DIR / "matcher.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# HuggingFace mirrors of the Kaggle datasets used for training. The Kaggle API
# needs credentials; these mirrors are the same data, publicly downloadable.
FRAUD_DATASET_URLS = {
    # EMSCAD "Real / Fake Job Posting Prediction" (Kaggle: shivan118/...)
    "fraud_train.parquet": "https://huggingface.co/datasets/james-burton/fake_job_postings2/resolve/main/data/train-00000-of-00001-7b14dd51a92a5dd5.parquet",
    "fraud_val.parquet": "https://huggingface.co/datasets/james-burton/fake_job_postings2/resolve/main/data/validation-00000-of-00001-a8bf33cea73dd9d4.parquet",
    "fraud_test.parquet": "https://huggingface.co/datasets/james-burton/fake_job_postings2/resolve/main/data/test-00000-of-00001-0cefc8bdf8f687b8.parquet",
}
RESUME_DATASET_URLS = {
    # Kaggle "Resume Dataset" (gauravduttakiit/...) — Category + Resume text
    "resumes.csv": "https://huggingface.co/datasets/Sachinkelenjaguri/Resume_dataset/resolve/main/UpdatedResumeDataSet.csv",
}
# Real Indian listings scraped from Naukri (Kaggle: muhammetakkurt/naukri-jobs-dataset)
NAUKRI_DATASET_URLS = {
    "naukri_ds.jsonl": "https://huggingface.co/datasets/muhammetakkurt/naukri-jobs-dataset/resolve/main/naukri_data_scientist.jsonl",
    "naukri_se.jsonl": "https://huggingface.co/datasets/muhammetakkurt/naukri-jobs-dataset/resolve/main/naukri_software_engineer.jsonl",
}

FRAUD_DECISION_THRESHOLD = 0.5  # calibrated probability above which the model "flags"
FRAUD_HIGH_THRESHOLD = 0.8      # probability above which the finding is high severity
