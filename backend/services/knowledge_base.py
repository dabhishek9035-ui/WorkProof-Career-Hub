"""WorkProof's curated knowledge base.

Every assistant answer must be grounded in these passages. If retrieval can't
find relevant passages, the assistant says so instead of improvising.
"""

KB: list[dict] = [
    {
        "id": "what-is",
        "title": "What WorkProof is",
        "page": "/",
        "keywords": ["workproof", "platform", "about", "what is", "career", "purpose"],
        "text": (
            "WorkProof is an evidence-based career platform for university students and recent "
            "graduates. It has four modules: offer verification, an ATS-style resume scorer, a "
            "verified job portal, and this website assistant. The central promise: help students "
            "find credible opportunities and make informed career decisions using transparent "
            "evidence rather than opaque scores."
        ),
    },
    {
        "id": "verify-how",
        "title": "How to verify an offer",
        "page": "/verify",
        "keywords": ["verify", "verification", "upload", "offer", "screenshot", "pdf", "check", "internship offer"],
        "text": (
            "Open the Verify an Offer page. Paste the offer message text, upload a PDF/DOCX/TXT "
            "file or a screenshot (if OCR is available), or paste a URL for the server to fetch. "
            "Press Verify Offer. WorkProof runs eleven checks — ten deterministic rules (upfront "
            "fees, payment channels, urgency language, certificate focus, email-domain "
            "consistency, missing details, sensitive-document requests, known-source cross-check, "
            "website reachability, and unrealistic promises) plus a trained fraud classifier "
            "learned from ~15,900 labelled real job postings. The report groups findings into "
            "warning signs, supporting evidence, and things it could not verify."
        ),
    },
    {
        "id": "verify-not-score",
        "title": "Why there is no single scam score",
        "page": "/verify",
        "keywords": ["score", "percentage", "scam", "safe", "legit", "fraud", "verdict", "rating"],
        "text": (
            "WorkProof deliberately does not output a scam percentage. An opaque AI score cannot "
            "be questioned or corrected. Instead the report shows exactly which checks ran, what "
            "each found, the quoted evidence, and what remains unknown. The status band summarises "
            "the count of serious findings — for example 'warning signs detected — do not pay or "
            "share sensitive documents' — but it is decision support, never a verdict that an "
            "employer is fraudulent or safe."
        ),
    },
    {
        "id": "verify-unknown",
        "title": "What 'unknown' means in a report",
        "page": "/verify",
        "keywords": ["unknown", "could not verify", "not found", "missing", "unclear"],
        "text": (
            "Unknown means the automatic check could not determine something: no email was present, "
            "the company name was not detected, a website was unreachable, or the company is not in "
            "WorkProof's small checked-source list. Unknown is not a warning: most genuine small "
            "companies will not appear in a small source list. Treat unknowns as questions to ask "
            "the employer, listed in the report's question checklist."
        ),
    },
    {
        "id": "verify-fee",
        "title": "Fees and payment requests",
        "page": "/verify",
        "keywords": ["fee", "fees", "pay", "payment", "money", "deposit", "registration", "refund", "upi"],
        "text": (
            "Any request for money — registration fees, training-kit charges, deposits — is reported "
            "as a high-severity warning. Genuine internships pay you a stipend; they do not charge "
            "you to join. If you already paid, save every receipt and chat screenshot, report to "
            "your placement cell, and file a complaint at cybercrime.gov.in or call 1930. The "
            "AICTE National Internship Portal states that applications through its service are free."
        ),
    },
    {
        "id": "verify-privacy",
        "title": "How WorkProof handles your data",
        "page": "/verify",
        "keywords": ["privacy", "data", "stored", "personal", "delete", "gdpr", "confidential", "resume data"],
        "text": (
            "Uploaded files are processed in memory for extraction; only the extracted text and "
            "derived findings are stored. Verification reports store the detected company, role, "
            "and recruiter contact for the campus-pattern view, without your personal details or "
            "the raw document. Resume text is used for scoring and is not persisted. File types "
            "are restricted to PDF, DOCX, TXT and images, and server-side URL fetching refuses "
            "private/local addresses. For the hackathon build, data lives in a local SQLite file."
        ),
    },
    {
        "id": "verify-files",
        "title": "Supported file formats",
        "page": "/verify",
        "keywords": ["file", "format", "formats", "pdf", "docx", "image", "screenshot", "ocr", "png", "jpg", "type"],
        "text": (
            "Supported inputs: pasted text (most reliable), PDF, DOCX and TXT files, public URLs, "
            "and images via OCR when the Tesseract binary is installed on the server. Scanned PDFs "
            "without selectable text cannot be parsed automatically — paste the text instead. Files "
            "should be under roughly 10 MB."
        ),
    },
    {
        "id": "resume-how",
        "title": "How the resume scorer works",
        "page": "/resume",
        "keywords": ["resume", "cv", "scorer", "score", "ats", "match", "improve", "upload resume"],
        "text": (
            "Upload a resume (PDF or DOCX) or paste its text, then pick a job from the portal or "
            "paste any job description. The scorer extracts your sections, parses the job's "
            "requirements, and computes a weighted match trained on real data: 30% required-skill "
            "coverage with each skill weighted by how rare it is across ~20,000 real Naukri job "
            "postings, 25% evidence of those skills inside project or experience bullets, 30% "
            "role alignment from a classifier trained on 962 labelled real resumes plus TF-IDF "
            "similarity, and 15% structure and parseability. You get the breakdown, the roles the "
            "model thinks your resume reads as, a requirement-by-requirement evidence table, "
            "missing keywords, and concrete suggestions."
        ),
    },
    {
        "id": "resume-meaning",
        "title": "What the ATS-style score means",
        "page": "/resume",
        "keywords": ["score mean", "ats meaning", "guarantee", "interview", "hiring", "accurate", "real ats"],
        "text": (
            "The score is an ATS-style match score: a measure of how well your resume text aligns "
            "with a specific job description. It is not a claim that the resume will pass any real "
            "Applicant Tracking System — actual ATS products use different parsers and recruiter "
            "settings, and WorkProof cannot know an employer's internal setup. The score is "
            "feedback for tailoring a resume, not a prediction of whether you deserve a job."
        ),
    },
    {
        "id": "resume-integrity",
        "title": "The integrity rule: never invent skills",
        "page": "/resume",
        "keywords": ["invent", "lying", "fake", "truthful", "add keywords", "integrity", "cheat"],
        "text": (
            "The scorer must not encourage anyone to invent skills, experience or certifications. "
            "'Not found in the resume' means the text was not detected — it does not mean you lack "
            "the skill. Suggestions marked 'add only if truthful' are safe to act on only when the "
            "skill is genuinely yours (coursework, self-study, projects count). The strongest honest "
            "improvement is adding one bullet per real project naming the tools you actually used."
        ),
    },
    {
        "id": "jobs-how",
        "title": "How the job portal works",
        "page": "/jobs",
        "keywords": ["jobs", "portal", "listings", "browse", "filter", "search", "internships", "apply", "opportunities"],
        "text": (
            "The job portal lists internships and entry-level roles collected from a small, clearly "
            "disclosed set of sources: official career pages, government/university portals like the "
            "AICTE National Internship Portal, and curated seed listings created for the demo. "
            "Filter by work mode, employment type, location or skill. Every listing shows its "
            "source, when it was last checked, and its verification status. Apply through the "
            "original source link — WorkProof never takes applications itself."
        ),
    },
    {
        "id": "jobs-status",
        "title": "What listing statuses mean",
        "page": "/jobs",
        "keywords": ["status", "statuses", "official source confirmed", "source checked", "needs review", "unavailable", "expired", "verified"],
        "text": (
            "There are four statuses. Official source confirmed: visible on the employer's official "
            "career page or another authoritative source. Source checked: found on a named source "
            "and the link was checked, but employer authenticity is not fully confirmed. Needs "
            "review: the source is unclear, details conflict, or a user flagged it. Unavailable: "
            "the original link no longer provides the opportunity. Show the source and last-checked "
            "time beside each status — a checked URL is not proof an employer is trustworthy."
        ),
    },
    {
        "id": "jobs-flag",
        "title": "Reporting a bad listing",
        "page": "/jobs",
        "keywords": ["report", "flag", "broken", "expired", "suspicious", "wrong", "issue"],
        "text": (
            "Open a listing and press Flag this listing, then give a short reason (expired link, "
            "suspicious details, wrong information). Flags move the listing to 'Needs review' so "
            "maintainers can re-check it against the original source. You can also use the Verify "
            "an Offer page to run automatic checks on anything a 'job' sent you privately."
        ),
    },
    {
        "id": "assistant-scope",
        "title": "What this assistant can and cannot do",
        "page": "/",
        "keywords": ["assistant", "chatbot", "bot", "help", "who are you", "can you", "capabilities"],
        "text": (
            "This assistant answers questions about WorkProof itself: how to verify offers, how the "
            "resume score is calculated, what listing statuses mean, privacy handling, and where to "
            "find features. It answers only from WorkProof's own documentation and cannot confirm "
            "whether a specific company or job is safe, cannot compute resume scores itself, and "
            "will say so when a question is outside its knowledge base."
        ),
    },
    {
        "id": "campus-patterns",
        "title": "The campus pattern view",
        "page": "/verify",
        "keywords": ["campus", "placement", "cell", "pattern", "repeat", "multiple", "aggregate", "reports"],
        "text": (
            "When students verify offers, WorkProof stores anonymised signals (recruiter contact, "
            "company, findings) in a campus-pattern view. If the same recruiter or company appears "
            "in several reports, the placement cell can see the repetition without exposing any "
            "student's identity or raw documents. Repetition is a prompt for human review — the "
            "platform never publicly accuses an organisation based on unverified reports."
        ),
    },
    {
        "id": "nav-pages",
        "title": "Where to find each feature",
        "page": "/",
        "keywords": ["navigate", "where", "page", "pages", "find", "menu", "link", "open"],
        "text": (
            "Home (the student journey overview), Verify an Offer (upload and check an offer), "
            "Resume Scorer (upload a resume and compare it with a job), Jobs (browse listings with "
            "source and status labels), and this assistant (bottom-right chat button). Each page "
            "also links to the methodology behind its results."
        ),
    },
    {
        "id": "demo-data",
        "title": "Where the job listings come from",
        "page": "/jobs",
        "keywords": ["demo", "seed", "sample", "fake", "test data", "real", "source", "kaggle", "naukri", "dataset"],
        "text": (
            "Job listings are real postings, not fabricated demo data: a Naukri.com dataset "
            "mirror (Indian listings with the original posting URL), live postings from the "
            "Remotive and Arbeitnow public job APIs fetched at refresh time, and a small "
            "hand-checked list of official portal pointers (AICTE, PM Internship Scheme, large "
            "Indian IT employers). Every listing is scored by WorkProof's trained fraud "
            "classifier; anything it flags is shown under 'Needs review' with the reason. "
            "Refresh with `python -m backend.scripts.refresh_jobs`. Re-check any listing "
            "against its original source before applying."
        ),
    },
    {
        "id": "models-info",
        "title": "The trained models and their metrics",
        "page": "/",
        "keywords": ["model", "models", "machine learning", "ml", "accuracy", "auc", "metrics", "training", "classifier"],
        "text": (
            "WorkProof trains three models and publishes their metrics at the /api/models "
            "endpoint. A fraud classifier (TF-IDF + logistic regression on ~15,900 labelled "
            "postings, held-out ROC-AUC ~0.96) powers the eleventh verification check. A role "
            "classifier (99% cross-validated accuracy on 962 labelled resumes across 25 role "
            "families) and a TF-IDF matcher fitted on ~20,000 real postings drive the resume "
            "score's role-alignment component. Metrics live in backend/ml/models/metrics.json; "
            "the API responses include the same numbers so every score can be questioned."
        ),
    },
]
