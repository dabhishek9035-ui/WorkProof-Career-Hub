"""SQLite persistence: job listings, verification reports (for the campus
pattern view), and listing flags. Uses the stdlib sqlite3 module — no ORM —
so the whole backend installs with four packages.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_DB = Path(__file__).resolve().parent / "workproof.db"
DB_PATH = Path(os.environ.get("WORKPROOF_DB", str(_DEFAULT_DB)))
JOBS_SEED_PATH = Path(__file__).resolve().parent / "data" / "jobs_real.json"
JOBS_DEMO_SEED_PATH = Path(__file__).resolve().parent / "data" / "jobs.json"

_lock = None  # created lazily; SQLite in demo mode is single-writer anyway


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                employer TEXT NOT NULL,
                location TEXT,
                work_mode TEXT,
                employment_type TEXT,
                skills TEXT,
                experience TEXT,
                stipend TEXT,
                description TEXT,
                source_name TEXT,
                source_url TEXT,
                application_url TEXT,
                first_collected TEXT,
                last_checked TEXT,
                status TEXT NOT NULL,
                verification_notes TEXT,
                is_demo INTEGER NOT NULL DEFAULT 1,
                flags INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                input_type TEXT,
                company TEXT,
                role TEXT,
                recruiter_email TEXT,
                recruiter_phone TEXT,
                status_band TEXT,
                warnings_high INTEGER DEFAULT 0,
                warnings_medium INTEGER DEFAULT 0,
                findings_json TEXT
            );
            """
        )
        _seed_jobs(conn)


def _seed_jobs(conn: sqlite3.Connection) -> None:
    count = conn.execute("SELECT COUNT(*) AS n FROM jobs").fetchone()["n"]
    if count:
        return
    if JOBS_SEED_PATH.exists():
        _seed_from_file(conn, JOBS_SEED_PATH)
    elif JOBS_DEMO_SEED_PATH.exists():
        _seed_from_file(conn, JOBS_DEMO_SEED_PATH)


def _seed_from_file(conn: sqlite3.Connection, seed_path: Path) -> None:
    jobs = json.loads(seed_path.read_text(encoding="utf-8"))
    today = datetime.now(timezone.utc).date().isoformat()
    for job in jobs:
        job.setdefault("first_collected", today)
        job.setdefault("last_checked", today)
        job.setdefault("is_demo", 1)
        job.setdefault("flags", 0)
        job["skills"] = json.dumps(job.get("skills", []))
        conn.execute(
            """
            INSERT OR IGNORE INTO jobs (
                id, title, employer, location, work_mode, employment_type,
                skills, experience, stipend, description, source_name,
                source_url, application_url, first_collected, last_checked,
                status, verification_notes, is_demo, flags
            ) VALUES (
                :id, :title, :employer, :location, :work_mode, :employment_type,
                :skills, :experience, :stipend, :description, :source_name,
                :source_url, :application_url, :first_collected, :last_checked,
                :status, :verification_notes, :is_demo, :flags
            )
            """,
            job,
        )


def _row_to_job(row: sqlite3.Row) -> dict:
    job = dict(row)
    job["skills"] = json.loads(job.get("skills") or "[]")
    job["is_demo"] = bool(job.get("is_demo"))
    return job


def list_jobs(
    query: str | None = None,
    work_mode: str | None = None,
    employment_type: str | None = None,
    location: str | None = None,
    skill: str | None = None,
    status: str | None = None,
) -> list[dict]:
    sql = "SELECT * FROM jobs WHERE 1=1"
    params: list = []
    if query:
        sql += " AND (title LIKE ? OR employer LIKE ? OR description LIKE ?)"
        like = f"%{query}%"
        params += [like, like, like]
    if work_mode:
        sql += " AND LOWER(work_mode) = LOWER(?)"
        params.append(work_mode)
    if employment_type:
        sql += " AND LOWER(employment_type) LIKE LOWER(?)"
        params.append(f"%{employment_type}%")
    if location:
        sql += " AND LOWER(location) LIKE LOWER(?)"
        params.append(f"%{location}%")
    if skill:
        sql += " AND LOWER(skills) LIKE LOWER(?)"
        params.append(f"%{skill}%")
    if status:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY flags DESC, last_checked DESC, id"
    with get_conn() as conn:
        return [_row_to_job(r) for r in conn.execute(sql, params)]


def get_job(job_id: str) -> dict | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None


def flag_job(job_id: str, reason: str) -> dict | None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE jobs SET flags = flags + 1, status = 'needs_review', "
            "verification_notes = COALESCE(verification_notes, '') || ? WHERE id = ?",
            (f" [Flagged {datetime.now(timezone.utc).date().isoformat()}: {reason[:200]}]", job_id),
        )
    return get_job(job_id)


def save_report(report: dict) -> int:
    """Store an anonymised verification signal for the campus-pattern view."""
    detected = report.get("detected", {})
    emails = detected.get("emails", [])
    phones = detected.get("phones", [])
    summary = report.get("summary", {})
    with get_conn() as conn:
        cursor = conn.execute(
            """
            INSERT INTO reports (
                created_at, input_type, company, role, recruiter_email,
                recruiter_phone, status_band, warnings_high, warnings_medium, findings_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.get("created_at"),
                report.get("input_type"),
                detected.get("company"),
                detected.get("role"),
                emails[0] if emails else None,
                phones[0] if phones else None,
                report.get("status_band"),
                summary.get("warnings_high", 0),
                summary.get("warnings_medium", 0),
                json.dumps(report.get("findings", []))[:100000],
            ),
        )
        return cursor.lastrowid


def pattern_view() -> dict:
    """Aggregate anonymised signals so placement cells can spot repetition."""
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) AS n FROM reports").fetchone()["n"]
        by_recruiter = conn.execute(
            """
            SELECT recruiter_email AS contact, COUNT(*) AS reports,
                   SUM(warnings_high) AS high_warnings,
                   MAX(created_at) AS last_seen
            FROM reports
            WHERE recruiter_email IS NOT NULL
            GROUP BY LOWER(recruiter_email)
            ORDER BY reports DESC, high_warnings DESC
            LIMIT 10
            """
        ).fetchall()
        by_company = conn.execute(
            """
            SELECT company AS contact, COUNT(*) AS reports,
                   SUM(warnings_high) AS high_warnings,
                   MAX(created_at) AS last_seen
            FROM reports
            WHERE company IS NOT NULL
            GROUP BY LOWER(company)
            ORDER BY reports DESC, high_warnings DESC
            LIMIT 10
            """
        ).fetchall()
    return {
        "total_reports": total,
        "repeated_recruiters": [dict(r) for r in by_recruiter if r["reports"] > 1],
        "repeated_companies": [dict(r) for r in by_company if r["reports"] > 1],
        "recent_recruiters": [dict(r) for r in by_recruiter],
        "note": (
            "Repetition is a prompt for human review by the placement cell — never a public "
            "accusation. Reports contain recruiter signals only, not student identities or "
            "raw documents."
        ),
    }


def job_filter_meta() -> dict:
    with get_conn() as conn:
        modes = [r["work_mode"] for r in conn.execute(
            "SELECT DISTINCT work_mode FROM jobs WHERE work_mode ORDER BY work_mode"
        )]
        types = [r["employment_type"] for r in conn.execute(
            "SELECT DISTINCT employment_type FROM jobs WHERE employment_type ORDER BY employment_type"
        )]
        locations = [r["location"] for r in conn.execute(
            "SELECT DISTINCT location FROM jobs WHERE location ORDER BY location"
        )]
        statuses = [r["status"] for r in conn.execute(
            "SELECT DISTINCT status FROM jobs ORDER BY status"
        )]
        skills = sorted({s for r in conn.execute("SELECT skills FROM jobs") for s in json.loads(r["skills"] or "[]")})
    return {"work_modes": modes, "employment_types": types, "locations": locations, "statuses": statuses, "skills": skills}
