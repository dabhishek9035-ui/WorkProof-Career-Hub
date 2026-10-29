"""End-to-end API tests with an isolated temp database."""

import os
import tempfile
from pathlib import Path

_TMP_DB = Path(tempfile.mkdtemp()) / "test_workproof.db"
os.environ["WORKPROOF_DB"] = str(_TMP_DB)

from fastapi.testclient import TestClient  # noqa: E402
from backend.main import app  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def load(name: str) -> str:
    return (SAMPLES / name).read_text(encoding="utf-8")


def client():
    return TestClient(app)


def test_health():
    with client() as c:
        response = c.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_jobs_listed_and_filtered():
    with client() as c:
        jobs = c.get("/api/jobs").json()
        assert len(jobs) >= 20
        internships = c.get("/api/jobs", params={"employment_type": "Internship"}).json()
        assert all("Internship" in j["employment_type"] for j in internships)
        confirmed = c.get("/api/jobs", params={"status": "official_source_confirmed"}).json()
        assert len(confirmed) >= 3
        remote = c.get("/api/jobs", params={"work_mode": "Remote"}).json()
        assert all(j["work_mode"] == "Remote" for j in remote)


def test_job_detail_and_flag_flow():
    with client() as c:
        jobs = c.get("/api/jobs").json()
        target = next(j for j in jobs if j["source_url"])  # any real listing
        detail = c.get(f"/api/jobs/{target['id']}").json()
        assert detail["employer"]
        flags_before = detail["flags"]
        flagged = c.post(
            f"/api/jobs/{target['id']}/flag", json={"reason": "Link looks broken"}
        ).json()
        assert flagged["flags"] == flags_before + 1
        assert flagged["status"] == "needs_review"
        assert c.get("/api/jobs/nonexistent").status_code == 404


def test_jobs_are_real_not_demo():
    with client() as c:
        jobs = c.get("/api/jobs").json()
        assert len(jobs) >= 60, "real refresh should seed many more than the old 22 demo rows"
        assert all(not j["is_demo"] for j in jobs), "no fabricated demo listings should remain"
        assert all(j["source_url"] for j in jobs), "every listing must point to its original source"
        confirmed = c.get("/api/jobs", params={"status": "official_source_confirmed"}).json()
        assert any("AICTE" in j["source_name"] for j in confirmed)


def test_models_endpoint_publishes_metrics():
    with client() as c:
        body = c.get("/api/models").json()
        names = {m["name"] for m in body["models"]}
        assert names == {"fraud_clf", "role_clf", "matcher"}
        fraud = next(m for m in body["models"] if m["name"] == "fraud_clf")
        assert fraud["available"], "fraud model should be trained"
        assert 0.9 <= fraud["metrics"]["test_roc_auc"] <= 1.0


def test_verify_text_endpoint_and_campus_pattern():
    with client() as c:
        response = c.post("/api/verify/text", json={"text": load("offer_a.txt")})
        assert response.status_code == 200
        body = response.json()
        assert body["report_id"] >= 1
        assert body["summary"]["warnings_high"] >= 2

        # run a second report with the same recruiter to trigger the pattern view
        c.post("/api/verify/text", json={"text": load("offer_a.txt")})
        patterns = c.get("/api/reports/patterns").json()
        assert patterns["total_reports"] >= 2
        assert patterns["repeated_recruiters"], "same Gmail recruiter should repeat"
        recruiter = patterns["repeated_recruiters"][0]
        assert "innovatetech.hr@gmail.com" in recruiter["contact"]


def test_verify_rejects_bad_input():
    with client() as c:
        assert c.post("/api/verify/text", json={"text": ""}).status_code == 422
        response = c.post("/api/verify/url", json={"url": "http://127.0.0.1:8000"})
        assert response.status_code == 422  # private address refused


def test_verify_samples_endpoint():
    with client() as c:
        samples = c.get("/api/verify/samples").json()
        assert len(samples) == 2
        assert all("text" in s and "label" in s for s in samples)


def test_resume_scoring_endpoint():
    with client() as c:
        response = c.post(
            "/api/resume/score-text",
            json={
                "resume_text": load("sample_resume.txt"),
                "job_description": load("sample_jd.txt"),
                "job_title": "Full Stack Developer Intern",
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["overall"] <= 100
        assert len(body["breakdown"]) == 4
        assert "Docker" in body["missing_keywords"]


def test_resume_samples_endpoint():
    with client() as c:
        samples = c.get("/api/resume/samples").json()
        assert "resume" in samples and "job_description" in samples


def test_assistant_answers_and_admits_limits():
    with client() as c:
        grounded = c.post(
            "/api/assistant/chat",
            json={"message": "How does offer verification work?"},
        ).json()
        assert grounded["grounded"] is True
        assert grounded["sources"]

        out_of_scope = c.post(
            "/api/assistant/chat",
            json={"message": "Who will win the IPL final next year?"},
        ).json()
        assert out_of_scope["grounded"] is False
        assert "can't confirm" in out_of_scope["answer"] or "don't have" in out_of_scope["answer"]

        nav = c.post(
            "/api/assistant/chat", json={"message": "how do I score my resume"}
        ).json()
        assert "/resume" in nav["links"]
