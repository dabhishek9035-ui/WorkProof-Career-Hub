"""Rebuild the job-portal database from real sources.

Sources (all real postings, no fabricated listings):
- Naukri.com scrape (Kaggle mirror): real Indian listings with company,
  skills, salary, experience and the original posting URL.
- Remotive public API: live remote-first postings (fetched at run time).
- Arbeitnow public API: live postings (fetched at run time).
- A small hand-checked list of official portal pointers (AICTE, PM
  Internship Scheme, large Indian IT employers' official career pages).

Every posting is passed through the trained fraud classifier; postings it
scores at or above the decision threshold land in `needs_review` with the
probability recorded, everything else is `source_checked`. Output replaces
the old demo seed at backend/data/jobs_real.json.

Run:  python -m backend.scripts.refresh_jobs
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from backend.ml.data_sources import (
    ensure_raw_datasets,
    fetch_arbeitnow_jobs,
    fetch_remotive_jobs,
    load_naukri_listings,
    strip_html,
    utc_now_iso,
)
from backend.ml.serve import get_fraud_model
from backend.ml.skills_dictionary import SKILLS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_PATH = DATA_DIR / "jobs_real.json"
OLD_SEED_PATH = DATA_DIR / "jobs.json"

MAX_NAUKRI = 70
MAX_REMOTIVE = 45
MAX_ARBEITNOW = 25

# Hand-checked official pointers. These describe the portal, not a snapshot of
# its current openings — the verification notes say exactly that.
OFFICIAL_PORTALS = [
    {
        "id": "gov-aicte-engg",
        "title": "Engineering Internships — AICTE National Portal",
        "employer": "Various registered organisations",
        "location": "Pan India",
        "work_mode": "On-site",
        "employment_type": "Internship",
        "skills": ["Engineering", "Web Development"],
        "experience": "Student",
        "stipend": "Varies by listing",
        "description": (
            "Rolling engineering internships posted by registered organisations on the "
            "official AICTE National Internship Portal. Applications through the portal "
            "are free. WorkProof links to the portal itself — open it to see current "
            "openings, which rotate."
        ),
        "source_name": "AICTE National Internship Portal (official)",
        "source_url": "https://internship.aicte-india.org/",
    },
    {
        "id": "gov-pm-internship",
        "title": "PM Internship Scheme — Official Portal",
        "employer": "Government of India (top 500 companies)",
        "location": "Pan India",
        "work_mode": "On-site",
        "employment_type": "Internship",
        "skills": ["Various"],
        "experience": "Student",
        "stipend": "₹5,000/month (scheme standard)",
        "description": (
            "The Prime Minister's Internship Scheme places candidates with India's top "
            "500 companies through the official government portal. Applications are "
            "free; stipend is set by the scheme. Open the portal to browse and apply."
        ),
        "source_name": "PM Internship Scheme (official)",
        "source_url": "https://pminternship.mca.gov.in/",
    },
    {
        "id": "corp-tcs-careers",
        "title": "Entry-level Engineering Roles — TCS",
        "employer": "Tata Consultancy Services",
        "location": "Multiple cities",
        "work_mode": "On-site",
        "employment_type": "Full-time",
        "skills": ["Java", "SQL", "Algorithms"],
        "experience": "0-1 years",
        "stipend": "As per company policy",
        "description": (
            "Entry-level and graduate roles posted on TCS's official careers site. "
            "WorkProof links to the official page — apply there; openings change often."
        ),
        "source_name": "TCS Careers (official)",
        "source_url": "https://www.tcs.com/careers",
    },
    {
        "id": "corp-infosys-careers",
        "title": "Systems Engineer & Entry Level Roles — Infosys",
        "employer": "Infosys",
        "location": "Multiple cities",
        "work_mode": "On-site",
        "employment_type": "Full-time",
        "skills": ["Java", "SQL", "Problem Solving"],
        "experience": "0-1 years",
        "stipend": "As per company policy",
        "description": (
            "Entry-level engineering roles on Infosys's official careers page. Apply via "
            "the official page; this is a pointer to the live source, not a snapshot."
        ),
        "source_name": "Infosys Careers (official)",
        "source_url": "https://www.infosys.com/careers/",
    },
    {
        "id": "corp-wipro-careers",
        "title": "Graduate Engineer Trainee — Wipro",
        "employer": "Wipro",
        "location": "Multiple cities",
        "work_mode": "On-site",
        "employment_type": "Full-time",
        "skills": ["C++", "Java", "Algorithms"],
        "experience": "0-1 years",
        "stipend": "As per company policy",
        "description": (
            "Graduate engineer trainee and entry-level roles on Wipro's official "
            "careers portal. Apply via the official page."
        ),
        "source_name": "Wipro Careers (official)",
        "source_url": "https://careers.wipro.com/",
    },
]

SKILL_ALIAS_RE = {
    canonical: [a.replace("\\b", "").replace("\\", "") for a in aliases]
    for canonical, aliases in SKILLS.items()
}


def find_skills_in(text: str, max_n: int = 6) -> list[str]:
    lowered = (text or "").lower()
    found = []
    for canonical, aliases in SKILL_ALIAS_RE.items():
        for alias in aliases:
            if alias and alias in lowered:
                found.append(canonical)
                break
        if len(found) >= max_n:
            break
    return found


# ---------------------------------------------------------------------------
# Fraud scoring
# ---------------------------------------------------------------------------

def fraud_score(text: str) -> float | None:
    model = get_fraud_model()
    if not model:
        return None
    pipeline = model["pipeline"]
    return float(pipeline.predict_proba([text[:6000]])[0][1])


def status_for(text: str) -> tuple[str, str]:
    p = fraud_score(text)
    today = utc_now_iso()
    if p is None:
        return "source_checked", "Trained fraud model not available on this server — verify manually."
    if p >= model_high():
        return (
            "needs_review",
            f"Trained fraud classifier probability {p:.2f} (high band) — flagged for review; verify on the source page before applying.",
        )
    if p >= model_decision():
        return (
            "needs_review",
            f"Trained fraud classifier probability {p:.2f} (decision band) — flagged for review; verify on the source page before applying.",
        )
    return (
        "source_checked",
        f"Trained fraud classifier probability {p:.2f}; source link recorded. Verify on the source page before applying.",
    )


def model_decision() -> float:
    model = get_fraud_model()
    return float(model["decision_threshold"]) if model else 0.5


def model_high() -> float:
    model = get_fraud_model()
    return float(model["high_threshold"]) if model else 0.8


# ---------------------------------------------------------------------------
# Source-specific normalisation
# ---------------------------------------------------------------------------

def normalise_naukri() -> list[dict]:
    df = load_naukri_listings()
    if df.empty:
        ensure_raw_datasets()
        df = load_naukri_listings()
    df = df.copy()
    df["experience_num"] = df["experience"].astype(str).str.extract(r"(\d+)").astype(float)
    df = df[df["experience_num"] <= 2]  # entry-level friendly
    df = df.sort_values("createdDate", ascending=False)

    jobs, seen_titles = [], set()
    for _, row in df.iterrows():
        if len(jobs) >= MAX_NAUKRI:
            break
        title = str(row.get("title") or "").strip()[:110]
        company = str(row.get("companyName") or "").strip()[:80]
        key = (title.lower(), company.lower())
        if not title or not company or key in seen_titles:
            continue
        seen_titles.add(key)

        description = strip_html(str(row.get("jobDescription") or ""))[:900]
        jd_url = str(row.get("jdURL") or "").strip()
        if not jd_url.startswith("http"):
            continue
        skills_raw = [s.strip() for s in str(row.get("tagsAndSkills") or "").split(",") if s.strip()]
        skills = [s.title()[:30] for s in skills_raw[:6]] or find_skills_in(title + " " + description)
        location = str(row.get("location") or "").strip()[:60] or "India"
        loc_lower = (location + " " + description[:300]).lower()
        work_mode = "Remote" if re.search(r"\b(remote|work from home|wfh)\b", loc_lower) else "On-site"
        employment_type = "Internship" if "intern" in title.lower() else "Full-time"
        collected = str(row.get("createdDate") or "")[:10] or utc_now_iso()

        text_for_checks = f"{title}\n{company}\n{location}\n{description}"
        status, note = status_for(text_for_checks)
        jobs.append({
            "id": f"nk-{row.get('jobId', len(jobs))}",
            "title": title,
            "employer": company,
            "location": location,
            "work_mode": work_mode,
            "employment_type": employment_type,
            "skills": skills,
            "experience": str(row.get("experience") or "").strip() or "0-2 years",
            "stipend": str(row.get("salary") or "").strip() or "Not disclosed",
            "description": description,
            "source_name": "Naukri.com (dataset mirror)",
            "source_url": jd_url,
            "application_url": jd_url,
            "first_collected": collected,
            "last_checked": utc_now_iso(),
            "status": status,
            "verification_notes": note,
            "is_demo": 0,
            "flags": 0,
        })
    return jobs


def normalise_remotive() -> list[dict]:
    raw = fetch_remotive_jobs()
    type_map = {
        "full_time": "Full-time", "part_time": "Part-time", "contract": "Contract",
        "internship": "Internship", "freelance": "Freelance",
    }
    jobs, seen = [], set()
    for r in raw:
        if len(jobs) >= MAX_REMOTIVE:
            break
        title = str(r.get("title") or "").strip()[:110]
        company = str(r.get("company_name") or "").strip()[:80]
        key = (title.lower(), company.lower())
        if not title or not company or key in seen:
            continue
        seen.add(key)
        url = str(r.get("url") or "").strip()
        if not url.startswith("http"):
            continue
        description = strip_html(str(r.get("description") or ""))[:900]
        tags = [t for t in str(r.get("tags") or "").split(",") if t.strip()][:6]
        skills = [t.strip().title()[:30] for t in tags] or find_skills_in(title + " " + description)
        publication = str(r.get("publication_date") or "")[:10] or utc_now_iso()
        salary = str(r.get("salary") or "").strip()

        status, note = status_for(f"{title}\n{company}\n{description}")
        jobs.append({
            "id": "rm-" + re.sub(r"[^a-z0-9]+", "-", url.rsplit("/", 1)[-1].lower())[:40],
            "title": title,
            "employer": company,
            "location": str(r.get("candidate_required_location") or "Worldwide")[:60],
            "work_mode": "Remote",
            "employment_type": type_map.get(str(r.get("job_type") or ""), "Full-time"),
            "skills": skills,
            "experience": "0-2 years",
            "stipend": salary if salary else "Not disclosed",
            "description": description,
            "source_name": "Remotive (live API)",
            "source_url": url,
            "application_url": url,
            "first_collected": publication,
            "last_checked": utc_now_iso(),
            "status": status,
            "verification_notes": note,
            "is_demo": 0,
            "flags": 0,
        })
    return jobs


def normalise_arbeitnow() -> list[dict]:
    raw = fetch_arbeitnow_jobs()
    jobs, seen = [], set()
    for r in raw:
        if len(jobs) >= MAX_ARBEITNOW:
            break
        title = str(r.get("title") or "").strip()[:110]
        company = str(r.get("company_name") or "").strip()[:80]
        url = str(r.get("url") or "").strip()
        key = (title.lower(), company.lower())
        if not title or not url or key in seen:
            continue
        seen.add(key)
        description = strip_html(str(r.get("description") or ""))[:900]
        remote = bool(r.get("remote"))
        type_map = {"full_time": "Full-time", "part_time": "Part-time", "internship": "Internship", "contract": "Contract"}
        job_type = str(r.get("job_type") or "")
        status, note = status_for(f"{title}\n{company}\n{description}")
        jobs.append({
            "id": "ab-" + re.sub(r"[^a-z0-9]+", "-", url.rsplit("/", 1)[-1].lower())[:40],
            "title": title,
            "employer": company,
            "location": str(r.get("location") or "")[:60] or "—",
            "work_mode": "Remote" if remote else "On-site",
            "employment_type": type_map.get(job_type, "Full-time"),
            "skills": find_skills_in(title + " " + description),
            "experience": "0-2 years",
            "stipend": str(r.get("salary") or "Not disclosed")[:60] or "Not disclosed",
            "description": description,
            "source_name": "Arbeitnow (live API)",
            "source_url": url,
            "application_url": url,
            "first_collected": utc_now_iso(),
            "last_checked": utc_now_iso(),
            "status": status,
            "verification_notes": note,
            "is_demo": 0,
            "flags": 0,
        })
    return jobs


def normalise_official() -> list[dict]:
    today = utc_now_iso()
    out = []
    for portal in OFFICIAL_PORTALS:
        out.append({
            **portal,
            "application_url": portal["source_url"],
            "first_collected": today,
            "last_checked": today,
            "status": "official_source_confirmed",
            "verification_notes": (
                "Official portal pointer maintained by hand — the openings on the portal "
                "rotate. Apply through the official page only."
            ),
            "is_demo": 0,
            "flags": 0,
        })
    return out


def main() -> int:
    ensure_raw_datasets()
    jobs: list[dict] = []
    for fn in (normalise_official, normalise_naukri, normalise_remotive, normalise_arbeitnow):
        try:
            batch = fn()
        except Exception as exc:
            print(f"[refresh] {fn.__name__} failed: {exc.__class__.__name__}: {exc}")
            batch = []
        print(f"[refresh] {fn.__name__}: {len(batch)} listings")
        jobs.extend(batch)

    OUTPUT_PATH.write_text(json.dumps(jobs, indent=1, ensure_ascii=False), encoding="utf-8")
    review = sum(1 for j in jobs if j["status"] == "needs_review")
    print(f"[refresh] total {len(jobs)} -> {OUTPUT_PATH} ({review} flagged for review)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
