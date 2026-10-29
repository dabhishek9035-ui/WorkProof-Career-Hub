"""WorkProof's transparent offer-verification engine.

Design principles (from the project brief):
- Every finding names the rule that produced it, quotes the evidence, and says
  what it means — no opaque "scam percentage".
- Warning signs, supporting evidence, and unknowns are reported separately.
- An absent website or an unfamiliar company alone is never enough to declare
  an organisation fraudulent.
- The output is decision support, not a verdict.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

import requests

from ..ml.serve import get_fraud_model
from .extract import ExtractionError, fetch_url_text

# ---------------------------------------------------------------------------
# Known genuine sources (small, checked list — deliberately NOT a scam registry)
# ---------------------------------------------------------------------------

KNOWN_SOURCES_PATH = Path(__file__).resolve().parent.parent / "data" / "known_sources.json"

FREEMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "yahoo.co.in", "outlook.com", "hotmail.com",
    "rediffmail.com", "icloud.com", "proton.me", "protonmail.com", "aol.com",
}

MONEY_RE = re.compile(r"(?:₹|rs\.?\s?|inr\s?)([\d,]{2,9}(?:\.\d{1,2})?)", re.IGNORECASE)
EMAIL_RE = re.compile(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", re.IGNORECASE)
PHONE_RE = re.compile(r"(?:\+?91[\-\s]?)?[6-9]\d{9}")
URL_RE = re.compile(r"https?://[^\s\"'<>()]+", re.IGNORECASE)

FEE_WORD_RE = re.compile(
    r"\b(fee|fees|payment|pay|paid|deposit|registration|register|training|"
    r"kit|security|onboarding|invest|charges?|refundable|non[- ]?refundable)\b",
    re.IGNORECASE,
)

# Strong vocabulary: money + any of these in one sentence is a fee request.
STRONG_FEE_RE = re.compile(
    r"\b(fee|fees|deposit|registration|register|training|kit|security|"
    r"onboarding|invest(?:ment)?|charges?|refundable|non[- ]?refundable)\b",
    re.IGNORECASE,
)
# Weak vocabulary: money + "pay/paid" is only a fee request when the sentence
# is not describing money paid TO the student (stipend/salary).
WEAK_PAY_RE = re.compile(r"\b(pay|payment|paid|paying)\b", re.IGNORECASE)
STUDENT_PAYMENT_RE = re.compile(
    r"\b(stipend|salary|per month|per week|monthly|weekly|paid (?:on|to you|monthly|every)|reimburs)\b",
    re.IGNORECASE,
)

URGENCY_PHRASES = [
    "limited slots", "few seats", "only few", "hurry", "apply immediately",
    "today only", "last chance", "as soon as possible", "closing soon",
    "first come first", "before .*? (?:closes|ends)", "spots? left",
    "immediate joining required", "confirm now",
]

CERTIFICATE_PHRASES = [
    "guaranteed certificate", "certificate guaranteed", "certificate within",
    "certificate will be provided", "will get certificate", "get a certificate",
    "certification guaranteed", "certificate no questions",
]

PERSONAL_PAYMENT_PHRASES = [
    "upi", "gpay", "google pay", "phonepe", "paytm", "bank transfer",
    "personal account", "scan the qr", "scan this qr", "pay to this number",
]

UNREALISTIC_RE = re.compile(
    r"(?:earn|make|get)\s+(?:₹|rs\.?\s?|inr\s?)?[\d,]{4,}\s*(?:per|/)\s*(?:day|week|month)|"
    r"[\d,]{4,}\s*(?:per|/)\s*(?:day|week)\s*(?:guaranteed|income)|"
    r"guaranteed\s+(?:income|earnings?|money)|unlimited\s+income|"
    r"no\s+(?:experience|skills?)\s+(?:needed|required)",
    re.IGNORECASE,
)

DOCUMENT_REQUEST_PHRASES = [
    "aadhaar", "pan card", "bank details", "otp", "net banking",
    "card details", "cvv", "password",
]


@dataclass
class Finding:
    rule: str
    category: str  # "warning" | "evidence" | "unknown"
    severity: str  # "high" | "medium" | "low" | "info"
    title: str
    evidence: str
    explanation: str
    recommendation: str

    def to_dict(self):
        return asdict(self)


@dataclass
class OfferReport:
    created_at: str
    input_type: str
    detected: dict
    findings: list = field(default_factory=list)
    questions_to_ask: list = field(default_factory=list)
    next_steps: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    status_band: str = ""
    disclaimer: str = (
        "This report is decision support, not a verdict. It lists what automatic "
        "checks found and what they could not determine. No automated system can "
        "prove an offer is genuine."
    )


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _sentences_matching(text: str, pattern: re.Pattern | list, limit: int = 2) -> list[str]:
    hits = []
    for sentence in _sentences(text):
        if isinstance(pattern, list):
            if any(re.search(p, sentence, re.IGNORECASE) for p in pattern):
                hits.append(sentence)
        elif pattern.search(sentence):
            hits.append(sentence)
        if len(hits) >= limit:
            break
    return hits


def _quote(sentence: str, max_len: int = 180) -> str:
    sentence = sentence.strip()
    return sentence if len(sentence) <= max_len else sentence[: max_len - 1] + "…"


def _domain_root(domain: str) -> str:
    parts = domain.lower().split(".")
    # naive but adequate: drop common two-part TLD suffixes
    two_part = {"co.in", "org.in", "ac.in", "edu.in", "gov.in", "net.in", "co.uk", "com.au"}
    if len(parts) >= 3 and ".".join(parts[-2:]) in two_part:
        return parts[-3]
    return parts[-2] if len(parts) >= 2 else parts[0]


def _tokens(value: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", value.lower()) if len(t) >= 4}


def _load_known_sources() -> list[dict]:
    import json

    if KNOWN_SOURCES_PATH.exists():
        return json.loads(KNOWN_SOURCES_PATH.read_text(encoding="utf-8"))
    return []


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def detect_entities(text: str) -> dict:
    emails = sorted({m.group(0).lower() for m in EMAIL_RE.finditer(text)})
    phones = sorted({m.group(0) for m in PHONE_RE.finditer(text)})
    urls = sorted({m.group(0).rstrip(".,;:") for m in URL_RE.finditer(text)})
    amounts = [
        {"amount": f"₹{m.group(1)}", "context": _quote(_surrounding_sentence(text, m.start()))}
        for m in MONEY_RE.finditer(text)
    ][:6]

    company = None
    m = re.search(r"compan(?:y|ie)s?\s*(?:name)?\s*[:\-]\s*(.+)", text, re.IGNORECASE)
    if m:
        company = m.group(1).strip(" .,;-–")
    if not company:
        for sentence in _sentences(text)[:6]:
            m = re.search(
                r"(?:at|with|from|by)\s+([A-Z][A-Za-z0-9&.,' ]{2,40}(?:Tech|Labs|Solutions|"
                r"Technologies|Systems|Software|Infotech|Analytics|Consulting|Services|Pvt\.?\s?Ltd\.?|LLP|Inc\.?)?)",
                sentence,
            )
            if m and not re.search(r"@\d|\b\d{10}\b", m.group(1)):
                company = m.group(1).strip(" .,")
                break

    role = None
    m = re.search(r"(?:role|position|designation|profile|opening)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
    if m:
        role = m.group(1).strip(" .,;-–")[:80]
    if not role:
        m = re.search(r"\b([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\s+(?:intern|internship|trainee)\b", text, re.IGNORECASE)
        if m:
            role = m.group(0).strip()

    return {
        "company": company,
        "role": role,
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "amounts": amounts,
        "note": "Entities are detected heuristically — confirm them yourself before acting.",
    }


def _surrounding_sentence(text: str, pos: int) -> str:
    for sentence in _sentences(text):
        start = text.find(sentence)
        if start <= pos <= start + len(sentence):
            return sentence
    return text[max(0, pos - 60) : pos + 80]


# ---------------------------------------------------------------------------
# Rules — each returns a Finding or None. All rules always run so the report
# can show how many checks were evaluated.
# ---------------------------------------------------------------------------

def rule_upfront_fee(text: str, ent: dict) -> Finding | None:
    """Money mentioned together with fee/payment vocabulary in the same sentence.

    Sentences describing money paid TO the student (stipend, salary, 'paid on the
    1st') are excluded so a clean offer's stipend line is never flagged.
    """
    hit_sentences = []
    for sentence in _sentences(text):
        if not MONEY_RE.search(sentence):
            continue
        if STRONG_FEE_RE.search(sentence):
            hit_sentences.append(sentence)
        elif WEAK_PAY_RE.search(sentence) and not STUDENT_PAYMENT_RE.search(sentence):
            hit_sentences.append(sentence)
    if not hit_sentences:
        return None
    amounts = [f"₹{m}" for m in re.findall(MONEY_RE, " ".join(hit_sentences))]
    return Finding(
        rule="upfront_fee",
        category="warning",
        severity="high",
        title="Payment request detected",
        evidence=_quote(hit_sentences[0]),
        explanation=(
            "This offer mentions paying money ("
            + ", ".join(amounts[:3])
            + ") in the context of fees, registration, training or deposits. Genuine "
            "internships pay you a stipend; they do not charge you to join. Requests "
            "for onboarding or 'training kit' fees are the most common pattern in "
            "Karnataka internship-fraud complaints."
        ),
        recommendation=(
            "Do not pay. Ask the recruiter to confirm in writing that no payment is "
            "required at any stage, and report the offer to your placement cell."
        ),
    )


def rule_personal_payment_channel(text: str, ent: dict) -> Finding | None:
    hits = _sentences_matching(text, PERSONAL_PAYMENT_PHRASES, limit=1)
    if not hits:
        return None
    return Finding(
        rule="personal_payment_channel",
        category="warning",
        severity="medium",
        title="Payment requested through a personal channel",
        evidence=_quote(hits[0]),
        explanation=(
            "The offer asks for payment through a personal/UPI channel rather than a "
            "formal company invoicing process. Personal channels are hard to trace and "
            "offer no receipt or refund path."
        ),
        recommendation=(
            "Never transfer money to a personal UPI ID or bank account for an offer. "
            "If a company genuinely bills anything, it issues a GST invoice from its "
            "official domain."
        ),
    )


def rule_urgency(text: str, ent: dict) -> Finding | None:
    hits = _sentences_matching(text, URGENCY_PHRASES, limit=1)
    if not hits:
        return None
    return Finding(
        rule="urgency_pressure",
        category="warning",
        severity="medium",
        title="Urgency or pressure language",
        evidence=_quote(hits[0]),
        explanation=(
            "Pressure to decide immediately is a classic manipulation tactic: it stops "
            "you from verifying the offer or asking your placement cell. Legitimate "
            "recruiters give you reasonable time to respond."
        ),
        recommendation=(
            "Treat deadlines as a red flag, not a reason to rush. Take at least 24 "
            "hours to verify before accepting anything."
        ),
    )


def rule_certificate_focus(text: str, ent: dict) -> Finding | None:
    hits = _sentences_matching(text, CERTIFICATE_PHRASES, limit=1)
    if not hits:
        return None
    mentions_cert = len(re.findall(r"certificat", text, re.IGNORECASE))
    mentions_work = len(re.findall(r"\b(project|mentor|sprint|task|deliver|code|build|design|research)\b", text, re.IGNORECASE))
    severity = "medium" if mentions_cert > mentions_work else "low"
    return Finding(
        rule="certificate_focus",
        category="warning",
        severity=severity,
        title="Offer emphasises a guaranteed certificate over actual work",
        evidence=_quote(hits[0]),
        explanation=(
            f"The message mentions 'certificate' {mentions_cert} times and concrete work "
            f"(projects, mentors, tasks) {mentions_work} times. Certificate-selling "
            "programmes take payment and deliver a document with little learning; they "
            "carry little weight with recruiters."
        ),
        recommendation=(
            "Ask for the project list, the mentor's name and role, and weekly deliverables "
            "before accepting. If answers are vague, the certificate is the product — and "
            "you would be the customer, not the intern."
        ),
    )


def rule_unrealistic_promises(text: str, ent: dict) -> Finding | None:
    m = UNREALISTIC_RE.search(text)
    if not m:
        return None
    return Finding(
        rule="unrealistic_promises",
        category="warning",
        severity="medium",
        title="Unrealistic earnings or zero-barrier promises",
        evidence=_quote(_surrounding_sentence(text, m.start())),
        explanation=(
            "Promises of high guaranteed income with no experience or skills required do "
            "not match how internships work. These patterns appear in task-fraud and "
            "paid-membership schemes."
        ),
        recommendation="Be sceptical of income claims; check the employer against public records before sharing anything.",
    )


def rule_email_domain_match(text: str, ent: dict) -> Finding | None:
    """Compare recruiter email domains with the detected company name."""
    company = ent.get("company")
    emails = ent.get("emails", [])
    if not emails:
        return Finding(
            rule="email_domain_match",
            category="unknown",
            severity="info",
            title="No recruiter email found in the offer",
            evidence="—",
            explanation=(
                "The message does not contain an email address, so the automatic "
                "domain-vs-company check could not run."
            ),
            recommendation="Ask the recruiter for an official email address and verify the domain yourself.",
        )
    if not company:
        return Finding(
            rule="email_domain_match",
            category="unknown",
            severity="info",
            title="Company name not detected — domain check inconclusive",
            evidence="Recruiter emails: " + ", ".join(emails[:3]),
            explanation=(
                "We found the email domain(s) but could not confidently detect the company "
                "name in the text, so no comparison was made."
            ),
            recommendation="Check that the email domain matches the company's official website domain yourself.",
        )

    company_tokens = _tokens(company)
    corporate_emails = []
    for email in emails:
        domain = email.split("@", 1)[1]
        if domain in FREEMAIL_DOMAINS:
            continue
        corporate_emails.append((email, domain))

    if not corporate_emails:
        return Finding(
            rule="email_domain_match",
            category="warning",
            severity="low",
            title="Recruiter uses a personal (free) email address",
            evidence=", ".join(emails[:3]),
            explanation=(
                f"The only contact emails belong to free providers, not a company domain "
                f"(company detected: '{company}'). Many small startups do recruit from "
                "personal addresses, so this alone is not proof of fraud — but it removes "
                "an easy way to verify who they are."
            ),
            recommendation=(
                "Ask for a company-domain email and cross-check the domain against the "
                "official website's contact page."
            ),
        )

    mismatches = []
    for email, domain in corporate_emails:
        root = _domain_root(domain)
        if not any(tok in root or root in tok for tok in company_tokens):
            mismatches.append((email, domain))

    if mismatches:
        email, domain = mismatches[0]
        return Finding(
            rule="email_domain_match",
            category="warning",
            severity="medium",
            title="Recruiter email domain does not match the company name",
            evidence=f"{email} (domain '{domain}') vs company '{company}'",
            explanation=(
                "The recruiter's email domain shares no token with the company name. "
                "Impersonation commonly uses lookalike or unrelated domains. This can "
                "also be legitimate (recruiting agencies use their own domain), so treat "
                "it as a question to resolve, not proof of fraud."
            ),
            recommendation=(
                f"Ask why the email is @{domain} and confirm on the company's official "
                "website that this recruiter is real."
            ),
        )

    email, domain = corporate_emails[0]
    return Finding(
        rule="email_domain_match",
        category="evidence",
        severity="info",
        title="Recruiter email domain is consistent with the company name",
        evidence=f"{email} matches '{company}'",
        explanation=(
            "The recruiter's email domain is consistent with the detected company name. "
            "Domain consistency is a positive signal, not proof — verify the domain "
            "belongs to the real organisation."
        ),
        recommendation="Open the company's official website and confirm the contact page uses this domain.",
    )


def rule_missing_details(text: str, ent: dict) -> Finding | None:
    missing = []
    if not re.search(r"\b(?:stipend|salary|paid|₹|rs\.?|inr)\b", text, re.IGNORECASE):
        missing.append("stipend or pay information")
    if not re.search(r"\b(?:\d+\s*(?:week|weeks|month|months)|duration)\b", text, re.IGNORECASE):
        missing.append("duration")
    work_words = len(re.findall(r"\b(project|task|mentor|responsibilit|deliver|build|develop|design|support|research|analysis)\b", text, re.IGNORECASE))
    if work_words < 2:
        missing.append("a description of the actual work")
    if not missing or len(missing) < 2:
        return None
    return Finding(
        rule="missing_details",
        category="unknown",
        severity="low",
        title="Key details missing from the offer",
        evidence="Not found in the message: " + "; ".join(missing),
        explanation=(
            "Missing details make an offer impossible to evaluate — and impossible to "
            "hold anyone to. Vague offers are also easier to mass-send."
        ),
        recommendation="Ask the recruiter to state these in writing before you respond.",
    )


def rule_sensitive_documents(text: str, ent: dict) -> Finding | None:
    hits = _sentences_matching(text, DOCUMENT_REQUEST_PHRASES, limit=1)
    if not hits:
        return None
    return Finding(
        rule="sensitive_document_request",
        category="warning",
        severity="high",
        title="Request for sensitive personal or banking information",
        evidence=_quote(hits[0]),
        explanation=(
            "Legitimate employers need identity/bank documents only after a signed offer, "
            "through formal onboarding — never at first contact, and never OTPs or card "
            "details. Early requests for Aadhaar/PAN/bank data are a fraud hallmark."
        ),
        recommendation="Do not share OTPs, card details, or bank credentials with anyone. Ever.",
    )


def rule_known_source_match(text: str, ent: dict) -> Finding | None:
    """Check the company against our SMALL list of checked official sources."""
    company = ent.get("company")
    if not company:
        return Finding(
            rule="known_source_match",
            category="unknown",
            severity="info",
            title="Company name not detected — source cross-check skipped",
            evidence="—",
            explanation="The check needs a company name to compare against known sources.",
            recommendation="State the company name clearly when reporting or asking for help.",
        )
    sources = _load_known_sources()
    tokens = _tokens(company)
    matched = None
    for source in sources:
        if _tokens(source.get("name", "")) & tokens:
            matched = source
            break
    if matched:
        return Finding(
            rule="known_source_match",
            category="evidence",
            severity="info",
            title="Company appears in our checked source list",
            evidence=f"'{company}' matched '{matched['name']}' — {matched.get('url', '')}",
            explanation=(
                "The company name matches an organisation in WorkProof's small list of "
                "officially checked sources. Name matches can still be impersonated, so "
                "confirm via the source link."
            ),
            recommendation=f"Open {matched.get('url', 'the source')} and confirm the opportunity exists there.",
        )
    return Finding(
        rule="known_source_match",
        category="unknown",
        severity="info",
        title="Not found in our small checked-source list",
        evidence=f"'{company}' is not in WorkProof's list of {len(sources)} checked sources.",
        explanation=(
            "This list is deliberately small and is NOT a scam registry. Not appearing "
            "in it means only that we have not checked this organisation — it is not "
            "evidence of fraud, and most genuine small companies will not appear."
        ),
        recommendation="Verify the company through its official website, LinkedIn page, and your placement cell.",
    )


def rule_web_presence(text: str, ent: dict) -> Finding | None:
    """Try to reach the website(s) mentioned in the offer."""
    urls = [u for u in ent.get("urls", []) if not u.lower().startswith("http://localhost")]
    if not urls:
        return Finding(
            rule="web_presence",
            category="unknown",
            severity="info",
            title="No website URL in the offer to check",
            evidence="—",
            explanation=(
                "The automatic reachability check needs a URL. An absent URL alone is not "
                "a warning sign — many genuine small firms are reached via email first."
            ),
            recommendation="Find the company's official site yourself and compare its contact details with the offer.",
        )
    url = urls[0]
    try:
        response = requests.get(
            url, timeout=8,
            headers={"User-Agent": "WorkProof/0.1 (hackathon project)"},
            stream=True,
        )
        ok = response.status_code < 400
        server_note = f"the site responded with HTTP {response.status_code}"
    except requests.RequestException as exc:
        ok = False
        server_note = f"the site could not be reached ({exc.__class__.__name__})"

    if ok:
        return Finding(
            rule="web_presence",
            category="evidence",
            severity="info",
            title="Website mentioned in the offer is reachable",
            evidence=f"{url} — {server_note} (checked today)",
            explanation=(
                "A reachable website is a weak positive signal: anyone can host a good-"
                "looking site. Check the domain age, the contact page, and whether the "
                "recruiter's email domain matches it."
            ),
            recommendation="Compare the site's official contact details with the details in the offer.",
        )
    return Finding(
        rule="web_presence",
        category="unknown",
        severity="low",
        title="Website mentioned in the offer could not be reached",
        evidence=f"{url} — {server_note}",
        explanation=(
            "The site may be down, geo-blocked, or expired. This is recorded as an "
            "unknown, not as proof of fraud — but an expired domain on an 'active' "
            "offer deserves explanation."
        ),
        recommendation="Try the URL yourself from your browser and ask the recruiter why it is unreachable.",
    )


def rule_ml_fraud_classifier(text: str, ent: dict) -> Finding | None:
    """Eleventh check: a trained fraud classifier, run BESIDE the deterministic rules.

    The model (backend/ml/train_fraud.py) is a calibrated TF-IDF + logistic
    regression trained on the EMSCAD dataset of ~15.9K real postings, 4.3%
    labelled fraudulent. Its probability is reported as a finding — never as a
    single verdict — and the most influential words are quoted so the signal
    can be questioned. If the model is not trained on this server, the check
    reports an honest unknown rather than hiding itself.
    """
    model = get_fraud_model()
    if not model:
        return Finding(
            rule="ml_fraud_classifier",
            category="unknown",
            severity="info",
            title="Trained fraud model not available on this server",
            evidence="—",
            explanation=(
                "WorkProof ships a fraud classifier trained on ~15.9K labelled job postings "
                "(EMSCAD). The model file was not found on this server, so this check could "
                "not run. The ten deterministic checks above still ran in full."
            ),
            recommendation="Run `python -m backend.scripts.train_all` on the server to enable this check.",
        )

    text_trimmed = text[:6000]
    if not text_trimmed:
        return None
    proba = float(model["pipeline"].predict_proba([text_trimmed])[0][1])
    decision = model["decision_threshold"]
    high = model["high_threshold"]

    # Explain the signal: the words that pushed the probability up or down.
    from ..ml.train_fraud import explain as _explain

    contributions = _explain(text_trimmed, model["pipeline"], top_k=6)
    pushing_up = [f"{word} ({weight:+.2f})" for word, weight in contributions if weight > 0]
    pushing_down = [f"{word} ({weight:+.2f})" for word, weight in contributions if weight < 0]
    evidence_bits = [f"model probability: {proba:.2f}"]
    if pushing_up:
        evidence_bits.append("raised by: " + ", ".join(pushing_up[:4]))
    if pushing_down:
        evidence_bits.append("lowered by: " + ", ".join(pushing_down[:4]))
    evidence = " | ".join(evidence_bits)

    if proba >= high:
        return Finding(
            rule="ml_fraud_classifier",
            category="warning",
            severity="high",
            title="Trained classifier strongly associates this text with known fraudulent postings",
            evidence=evidence,
            explanation=(
                f"A classifier trained on ~15.9K real job postings (4.3% confirmed fraudulent) "
                f"assigns this text a {proba:.0%} probability of being fraudulent — above its "
                "high-severity band. On the held-out test split this band caught 96% of what it "
                "flagged correctly, but it still misses many frauds and can misjudge unusual "
                "genuine postings, so treat it as one signal among the ten deterministic checks."
            ),
            recommendation=(
                "Combine this with the rule findings above and the question checklist — and "
                "verify the employer independently before sharing anything or paying anything."
            ),
        )
    if proba >= decision:
        return Finding(
            rule="ml_fraud_classifier",
            category="unknown",
            severity="info",
            title="Trained classifier finds the text borderline-suspicious",
            evidence=evidence,
            explanation=(
                f"The trained classifier assigns a {proba:.0%} fraud probability — above its "
                "decision threshold but below the high band. That is genuinely inconclusive: "
                "unusual but genuine postings land here too. Read the deterministic findings "
                "above for concrete, quotable signals."
            ),
            recommendation="Lean on the deterministic checks and the question checklist; verify the employer independently.",
        )
    return Finding(
        rule="ml_fraud_classifier",
        category="evidence",
        severity="info",
        title="Trained classifier found nothing anomalous",
        evidence=evidence,
        explanation=(
            f"The trained classifier assigns a low fraud probability ({proba:.0%}) — in its test "
            "evaluation the same low band covered the large majority of genuine postings. This "
            "is a weak positive signal only: no automated model can prove an offer is genuine."
        ),
        recommendation="Continue with the manual verification steps regardless of this result.",
    )


ALL_RULES = [
    rule_upfront_fee,
    rule_personal_payment_channel,
    rule_urgency,
    rule_certificate_focus,
    rule_unrealistic_promises,
    rule_email_domain_match,
    rule_missing_details,
    rule_sensitive_documents,
    rule_known_source_match,
    rule_web_presence,
    rule_ml_fraud_classifier,
]


# ---------------------------------------------------------------------------
# Question checklist and next steps
# ---------------------------------------------------------------------------

DEFAULT_QUESTIONS = [
    "What will I actually work on in week 1 and week 4? Who is my mentor, and what is their role?",
    "Is any payment required from me at any stage — fees, deposit, training, or 'kit'? Please confirm in writing.",
    "What is the duration, weekly time commitment, and stipend? When and how is the stipend paid?",
    "Who issues the certificate, and what must I complete to earn it?",
    "Can you share the company website and your official email domain so I can verify them?",
]

def build_questions(report_findings: list[Finding], ent: dict) -> list[str]:
    questions = list(DEFAULT_QUESTIONS)
    triggered = {f.rule for f in report_findings}
    if "upfront_fee" in triggered:
        questions.insert(0, "Why is a fee involved? Genuine internships pay the intern. Will you refund it if the internship does not materialise — in writing?")
    if "email_domain_match" in triggered:
        questions.insert(0, "Can you email me from your company domain so I can verify you against the official website?")
    if "missing_details" in triggered:
        questions.insert(0, "Please share the specific responsibilities, duration, and stipend in writing before I respond.")
    return questions[:7]


def build_next_steps(report_findings: list[Finding]) -> list[str]:
    steps = [
        "Search the company on LinkedIn: a real organisation has employees listing it as a current employer.",
        "Open the company's official website contact page and compare it with the recruiter's email domain and phone number.",
        "Show the offer to your placement cell or a trusted faculty member before accepting.",
    ]
    triggered = {f.rule for f in report_findings}
    if {"upfront_fee", "personal_payment_channel", "sensitive_document_request"} & triggered:
        steps.insert(0, "Do not pay anything or share any documents. If money was already paid, save all receipts and chat screenshots.")
        steps.append("Report the recruiter to the National Cyber Crime portal (cybercrime.gov.in) or call 1930.")
    return steps


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_status_band(findings: list[Finding]) -> str:
    high = sum(1 for f in findings if f.category == "warning" and f.severity == "high")
    medium = sum(1 for f in findings if f.category == "warning" and f.severity == "medium")
    low = sum(1 for f in findings if f.category == "warning" and f.severity == "low")
    if high:
        return (
            "Warning signs detected — do not pay or share sensitive documents until "
            f"the {high} serious finding(s) are explained by the recruiter and verified."
        )
    if medium:
        return (
            "Some warning signs — verify with the employer and your placement cell "
            "before proceeding. No serious finding was detected automatically."
        )
    if low:
        return (
            "Minor concerns only — no automatic warnings of substance, but manual "
            "verification is still required."
        )
    return (
        "No automatic warning signs found — this is NOT an endorsement. Verify the "
        "employer through official sources before accepting."
    )


def verify_offer(text: str, input_type: str = "text") -> dict:
    """Run all rules over the offer text and return the full evidence report."""
    text = (text or "").strip()
    ent = detect_entities(text)
    findings: list[Finding] = []
    for rule in ALL_RULES:
        try:
            finding = rule(text, ent)
        except Exception:
            finding = Finding(
                rule=rule.__name__, category="unknown", severity="info",
                title="A check could not run",
                evidence="—",
                explanation="This check failed internally and was skipped. It is reported rather than hidden.",
                recommendation="Re-run the verification; if it persists, verify manually.",
            )
        if finding is not None:
            findings.append(finding)

    warnings = [f for f in findings if f.category == "warning"]
    unknowns = [f for f in findings if f.category == "unknown"]
    evidence = [f for f in findings if f.category == "evidence"]

    report = OfferReport(
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        input_type=input_type,
        detected=ent,
        findings=[],
    )
    report.findings = findings
    report.questions_to_ask = build_questions(findings, ent)
    report.next_steps = build_next_steps(findings)
    report.summary = {
        "checks_run": len(ALL_RULES),
        "warnings_high": sum(1 for f in warnings if f.severity == "high"),
        "warnings_medium": sum(1 for f in warnings if f.severity == "medium"),
        "warnings_low": sum(1 for f in warnings if f.severity == "low"),
        "evidence_items": len(evidence),
        "unknowns": len(unknowns),
    }
    report.status_band = build_status_band(findings)
    return report.__dict__ | {"findings": [f.to_dict() for f in findings]}


def try_fetch_url_for_text(url: str) -> str:
    """Fetch a URL and append a note about what was retrieved."""
    text = fetch_url_text(url)
    note = (
        f"[WorkProof fetched this page ({url}) automatically on "
        f"{datetime.now(timezone.utc).date().isoformat()}; verify it in your browser too.]"
    )
    return text[:20000] + "\n\n" + note
