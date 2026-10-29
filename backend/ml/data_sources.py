"""Dataset download/load helpers and live job-feed fetchers.

Every download is cached in backend/ml/data/raw — re-running training never
re-downloads unless the cache is cleared.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from .config import (
    FRAUD_DATASET_URLS,
    NAUKRI_DATASET_URLS,
    RAW_DIR,
    RESUME_DATASET_URLS,
)


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    response = requests.get(url, timeout=180, stream=True)
    response.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as fh:
        for chunk in response.iter_content(chunk_size=1 << 16):
            fh.write(chunk)
    tmp.rename(dest)
    return dest


def ensure_raw_datasets() -> dict[str, Path]:
    """Download all offline datasets (cached). Returns {name: path}."""
    out: dict[str, Path] = {}
    for name, url in {**FRAUD_DATASET_URLS, **RESUME_DATASET_URLS, **NAUKRI_DATASET_URLS}.items():
        out[name] = _download(url, RAW_DIR / name)
    return out


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_fraud_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """EMSCAD real/fake job postings. Splits ship with the dataset (no leakage)."""
    frames = []
    for split in ("train", "val", "test"):
        df = pd.read_parquet(RAW_DIR / f"fraud_{split}.parquet")
        df["split"] = split
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    all_df["text"] = (
        all_df["title"].fillna("") + "\n" +
        all_df["description"].fillna("") + "\n" +
        all_df["required_experience"].fillna("") + "\n" +
        all_df["required_education"].fillna("")
    )
    return (
        all_df[all_df["split"] == "train"],
        all_df[all_df["split"] == "val"],
        all_df[all_df["split"] == "test"],
    )


def load_resume_dataset() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "resumes.csv")
    df = df.rename(columns={c: c.strip() for c in df.columns})
    df = df.dropna(subset=["Category", "Resume"]).reset_index(drop=True)
    df["Resume"] = df["Resume"].astype(str)
    return df


def load_naukri_listings() -> pd.DataFrame:
    """Real Indian job listings scraped from Naukri.com (two query buckets)."""
    rows = []
    for name in NAUKRI_DATASET_URLS:
        path = RAW_DIR / name
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["jobId"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Live feeds (no API key required; both are public and documented)
# ---------------------------------------------------------------------------

def fetch_remotive_jobs(max_pages: int = 4) -> list[dict]:
    """Live remote jobs from remotive.com's public API."""
    jobs: list[dict] = []
    for page in range(1, max_pages + 1):
        try:
            resp = requests.get(
                "https://remotive.com/api/remote-jobs",
                params={"limit": 50, "page": page},
                timeout=20,
                headers={"User-Agent": "WorkProof/0.2 (student career platform)"},
            )
            resp.raise_for_status()
            jobs.extend(resp.json().get("jobs", []))
        except requests.RequestException:
            break
    return jobs


def fetch_arbeitnow_jobs(max_pages: int = 4) -> list[dict]:
    """Live jobs from arbeitnow.com's public job-board API."""
    jobs: list[dict] = []
    for page in range(1, max_pages + 1):
        try:
            resp = requests.get(
                "https://www.arbeitnow.com/api/job-board-api",
                params={"page": page},
                timeout=20,
                headers={"User-Agent": "WorkProof/0.2 (student career platform)"},
            )
            resp.raise_for_status()
            jobs.extend(resp.json().get("data", []))
        except requests.RequestException:
            break
    return jobs


TAG_RE = re.compile(r"<[^>]+>")
HTML_ENTITY_RE = re.compile(r"&[a-z#0-9]+;")


def strip_html(text: str) -> str:
    text = TAG_RE.sub("\n", text or "")
    text = HTML_ENTITY_RE.sub(" ", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).date().isoformat()
