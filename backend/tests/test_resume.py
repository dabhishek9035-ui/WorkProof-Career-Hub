"""Tests for the ATS-style resume scorer."""

from pathlib import Path

from backend.services.resume import score_resume, split_sections, find_skills

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def load(name: str) -> str:
    return (SAMPLES / name).read_text(encoding="utf-8")


def test_full_scoring_pipeline():
    result = score_resume(load("sample_resume.txt"), load("sample_jd.txt"))
    assert "error" not in result
    assert 0 <= result["overall"] <= 100
    total_weight = sum(b["weight"] for b in result["breakdown"])
    assert total_weight == 100
    earned = sum(b["earned"] for b in result["breakdown"])
    assert abs(earned - result["overall"]) <= 1.5  # rounding tolerance


def test_missing_and_matched_keywords_are_correct():
    result = score_resume(load("sample_resume.txt"), load("sample_jd.txt"))
    assert "Docker" in result["missing_keywords"]
    assert "React" in result["matched_keywords"]
    assert "Node.js" in result["matched_keywords"]
    assert result["missing_keywords"] != result["matched_keywords"]


def test_skills_only_listed_gets_weak_evidence_flag():
    result = score_resume(load("sample_resume.txt"), load("sample_jd.txt"))
    # JavaScript is a hard requirement, but the resume only lists it in the
    # skills line — no project or experience bullet uses it
    assert "JavaScript" in result["skills_only_listed"]
    kinds = {s["type"] for s in result["suggestions"]}
    assert "weak_evidence" in kinds


def test_requirement_evidence_table_is_groundable():
    result = score_resume(load("sample_resume.txt"), load("sample_jd.txt"))
    assert result["requirements_evidence"]
    for row in result["requirements_evidence"]:
        assert isinstance(row["found"], bool)
        assert "requirement" in row and "where" in row


def test_integrity_note_present_and_honest():
    result = score_resume(load("sample_resume.txt"), load("sample_jd.txt"))
    assert "not found in the resume" in result["integrity_note"].lower()
    assert "not a prediction" in result["integrity_note"].lower()


def test_structure_checks_count():
    result = score_resume(load("sample_resume.txt"), load("sample_jd.txt"))
    assert len(result["structure_checklist"]) == 8
    assert "education" in result["sections_found"]
    assert "projects" in result["sections_found"]


def test_empty_inputs_are_rejected():
    assert "error" in score_resume("", "some jd")
    assert "error" in score_resume("resume", "")


def test_skill_dictionary_matching():
    assert "React" in find_skills("Built with React and Vite")
    assert "Node.js" in find_skills("a nodejs backend")
    assert "React" not in find_skills("reaction time")
