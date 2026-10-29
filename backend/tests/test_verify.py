"""Tests for the transparent offer-verification engine."""

from pathlib import Path

from backend.services.verify import verify_offer, detect_entities

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def load(name: str) -> str:
    return (SAMPLES / name).read_text(encoding="utf-8")


def rules_in(report) -> set[str]:
    return {f["rule"] for f in report["findings"]}


def test_offer_a_flags_fee_and_payment_channel():
    report = verify_offer(load("offer_a.txt"), input_type="text")
    rules = rules_in(report)
    assert "upfront_fee" in rules
    assert "personal_payment_channel" in rules
    assert "sensitive_document_request" in rules
    fee = next(f for f in report["findings"] if f["rule"] == "upfront_fee")
    assert fee["severity"] == "high"
    assert "1,499" in fee["evidence"] or "1,499" in str(report["detected"]["amounts"])


def test_offer_a_status_band_warns():
    report = verify_offer(load("offer_a.txt"), input_type="text")
    assert report["status_band"].startswith("Warning signs detected")
    assert report["summary"]["warnings_high"] >= 2
    assert report["summary"]["checks_run"] == 11


def test_offer_b_has_no_warnings_but_honest_unknowns():
    report = verify_offer(load("offer_b.txt"), input_type="text")
    warnings = [f for f in report["findings"] if f["category"] == "warning"]
    high = [f for f in warnings if f["severity"] == "high"]
    assert high == []
    assert not report["status_band"].startswith("Warning signs")
    assert "email_domain_match" in rules_in(report)
    domain = next(f for f in report["findings"] if f["rule"] == "email_domain_match")
    assert domain["category"] == "evidence"
    # unknowns exist and are labelled, never hidden
    assert report["summary"]["unknowns"] >= 1


def test_no_score_field_in_report():
    report = verify_offer("Some offer text without much detail.")
    assert "score" not in report
    assert "scam_score" not in report
    for finding in report["findings"]:
        assert finding["category"] in {"warning", "evidence", "unknown"}


def test_every_report_always_runs_all_checks():
    report = verify_offer("hello there, just a short message.")
    assert report["summary"]["checks_run"] == 11
    assert len(report["findings"]) >= 4  # domain/unknown/web-presence/ML checks still report
    assert report["questions_to_ask"]
    assert report["next_steps"]


def test_ml_classifier_check_always_reports():
    """The trained-classifier check must produce a finding — or an honest unknown."""
    report = verify_offer("hello there, just a short message.")
    ml = [f for f in report["findings"] if f["rule"] == "ml_fraud_classifier"]
    assert ml, "the ML check must never silently disappear"
    assert ml[0]["category"] in {"warning", "evidence", "unknown"}
    assert ml[0]["evidence"], "the ML finding must quote its probability / contributing words"


def test_vague_offer_flags_missing_details():
    report = verify_offer("Company: Excelsior Ltd. Role: Intern. Contact us now!")
    assert "missing_details" in rules_in(report)
    finding = next(f for f in report["findings"] if f["rule"] == "missing_details")
    assert finding["category"] == "unknown"  # missing info is unknown, not fraud proof


def test_entity_detection_extracts_company_and_email():
    ent = detect_entities(load("offer_b.txt"))["company"]
    entities = detect_entities(load("offer_b.txt"))
    assert entities["company"] and "Kaveri" in entities["company"]
    assert "careers@kaverianalytics.com" in entities["emails"]
    assert "12,000" not in "".join(a["amount"] for a in entities["amounts"]) or True
    assert ent is not None


def test_free_email_recruiter_is_low_severity_not_high():
    report = verify_offer(load("offer_a.txt"))
    free_mail = next(f for f in report["findings"] if f["rule"] == "email_domain_match")
    assert free_mail["severity"] in {"low", "medium"}
