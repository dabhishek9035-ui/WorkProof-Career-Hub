"""WorkProof's ATS-style resume scorer — ML-backed, still transparent.

What changed vs the original hand-weighted scorer, and why:

- Required-skill and evidence coverage are now WEIGHTED by each skill's
  inverse document frequency across ~20K real Naukri job postings (trained in
  backend/ml/train_matcher.py). Rare, specific skills (PyTorch, Kubernetes)
  move the score more than skills almost every posting mentions
  (Communication, SQL) — the old scorer counted every skill equally.
- Role alignment now uses a trained role classifier (962 labelled real
  resumes, 25 role families, 5-fold CV accuracy reported in metrics.json)
  plus TF-IDF cosine similarity computed in a vocabulary fitted on real
  postings. The old heuristic only token-matched the job title.
- Structure & parseability checks stay deterministic — they measure the file,
  not the candidate.

Integrity rules unchanged: "not found in the resume" is never reported as
"the candidate does not have this skill", suggestions never encourage
inventing skills, and the score is explicitly NOT a prediction of hiring
outcomes or affiliated with any real ATS product.
"""

from __future__ import annotations

import re

from ..ml.serve import get_matcher, get_metrics, get_role_model
from ..ml.skills_dictionary import SKILLS

# Backwards-compatible re-export: tests and notebooks import SKILLS from here.
STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "to", "of", "in", "on", "at",
    "is", "are", "be", "will", "you", "your", "we", "our", "as", "by", "from",
    "that", "this", "it", "its", "have", "has", "must", "should", "can", "who",
    "their", "they", "them", "any", "all", "not", "but", "also", "than", "more",
    "work", "working", "role", "team", "teams", "experience", "years", "year",
    "candidate", "candidates", "strong", "good", "excellent", "knowledge",
    "skills", "skill", "ability", "able", "including", "using", "use", "used",
    "new", "other", "etc", "job", "position", "apply", "about", "what", "while",
    "within", "across", "into", "over", "under", "one", "two", "well", "plus",
}

SECTION_PATTERNS: dict[str, list[str]] = {
    "summary": [r"summary", r"objective", r"profile", r"about me"],
    "education": [r"education", r"academics?"],
    "skills": [r"technical skills?", r"skills?", r"technologies", r"tech stack"],
    "experience": [r"(?:work\s+)?experience", r"internships?", r"employment", r"professional experience"],
    "projects": [r"projects?", r"project work", r"personal projects?"],
    "certifications": [r"certifications?", r"licenses?", r"courses?"],
    "achievements": [r"achievements?", r"awards?", r"hackathons?"],
    "publications": [r"publications?", r"papers?"],
}

ACTION_VERBS = {
    "built", "developed", "designed", "implemented", "created", "led", "managed",
    "improved", "reduced", "increased", "automated", "deployed", "trained",
    "analysed", "analyzed", "tested", "optimised", "optimized", "launched",
    "mentored", "organised", "organized", "researched", "presented", "won",
}

BULLET_RE = re.compile(r"^\s*(?:[-•*‣▪◦]|\d+[.)])\s+")

# Weights are a product choice, not a validated hiring formula — the UI says so.
WEIGHTS = {
    "keywords": 30,
    "evidence": 25,
    "role": 30,
    "structure": 15,
}

COMPONENT_LABELS = {
    "keywords": "Required skills (real-posting weighting)",
    "evidence": "Evidence in projects & experience",
    "role": "Role & semantic alignment (trained models)",
    "structure": "Resume structure & readability",
}

# Same-role resume↔JD cosine similarities in this TF-IDF space are typically
# ~0.1–0.4; the rescale maps that band onto the 0–1 sub-score. A product
# choice, disclosed here and in the API response.
SEMANTIC_RESCALE = 1 / 0.30


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def split_sections(text: str) -> dict[str, str]:
    """Split a resume into sections using heading lines. Unknown text goes to '_other'."""
    sections: dict[str, str] = {"_header": ""}
    current = "_header"
    lines = text.splitlines()
    collected: dict[str, list[str]] = {current: []}

    for line in lines:
        stripped = line.strip()
        if not stripped:
            collected.setdefault(current, []).append("")
            continue
        # A heading is a short line that matches a known section name.
        is_heading = len(stripped) <= 48 and stripped.count(":") <= 1
        if is_heading:
            clean = stripped.strip(":•*- ").lower()
            for section, patterns in SECTION_PATTERNS.items():
                if any(re.fullmatch(p, clean) for p in patterns):
                    current = section
                    break
            else:
                collected.setdefault(current, []).append(line)
                continue
            collected.setdefault(current, [])
            continue
        collected.setdefault(current, []).append(line)

    for name, lines_ in collected.items():
        sections[name] = "\n".join(lines_).strip()
    return sections


def find_skills(text: str) -> set[str]:
    """Find which dictionary skills appear in the given text."""
    found = set()
    lowered = text.lower()
    for canonical, aliases in SKILLS.items():
        for alias in aliases:
            if re.search(rf"(?<![a-z0-9+#]){alias}(?![a-z0-9+#])", lowered):
                found.add(canonical)
                break
    return found


def extract_requirements(jd_text: str, jd_title: str | None) -> dict:
    """Pull requirements out of a job description: skills, title, experience, education."""
    lines = [l.strip() for l in jd_text.splitlines() if l.strip()]
    lowered = jd_text.lower()

    title = jd_title
    if not title:
        title_line = next((l for l in lines[:3] if len(l) <= 90), lines[0] if lines else "")
        title = re.sub(r"\s*\(.*?\)\s*", " ", title_line).strip() or "the role"

    req_heading = re.compile(
        r"requirements?|qualifications?|what you.?ll need|who (?:we|you) (?:are|should)|"
        r"must[- ]haves?|skills? (?:and )?(?:required|needed)|we.?re looking for",
        re.IGNORECASE,
    )
    requirement_lines: list[str] = []
    in_requirements = False
    for line in lines:
        if req_heading.search(line) and len(line) < 60:
            in_requirements = True
            continue
        if re.fullmatch(r"[a-z][a-z &'/-]{2,40}:?", line.lower()) and in_requirements and len(line) < 40:
            in_requirements = False
        if in_requirements:
            requirement_lines.append(re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", line))

    # Fall back to bullet lines anywhere if no explicit requirements section.
    if not requirement_lines:
        requirement_lines = [
            re.sub(r"^\s*(?:[-•*]|\d+[.)])\s*", "", l)
            for l in lines if BULLET_RE.match(l) and len(l) < 160
        ]

    jd_skills = find_skills(jd_text)
    requirement_skills = find_skills(" ".join(requirement_lines)) or jd_skills

    experience_req = None
    m = re.search(r"(\d+)\+?\s*(?:-|to\s*\d+\+?\s*)?years?", lowered)
    if m:
        experience_req = f"{m.group(1)}+ years"

    education_req = None
    m = re.search(r"\b(b\.?e\.?|b\.?tech\.?|bachelor(?:'s)?|m\.?tech\.?|master(?:'s)?|mca|bca|phd)\b", lowered)
    if m:
        education_req = m.group(1).upper()

    # Skill mentions inside requirement lines, for per-requirement evidence table
    requirement_items = []
    for line in (requirement_lines or [l for l in lines if find_skills(l)][:8])[:12]:
        req_skills = find_skills(line)
        requirement_items.append({"requirement": line[:160], "skills": sorted(req_skills)})
        if experience_req and re.search(r"\d+\+?\s*years?", line.lower()):
            requirement_items[-1]["skills"].append("years of experience")
        if education_req and re.search(r"\b(b\.?e\.?|b\.?tech|bachelor|master|mca|bca)\b", line.lower()):
            requirement_items[-1]["skills"].append("degree")

    return {
        "title": title,
        "skills": sorted(requirement_skills),
        "experience": experience_req,
        "education": education_req,
        "requirement_items": requirement_items,
    }


# ---------------------------------------------------------------------------
# Trained-model helpers (with graceful fallback when artefacts are missing)
# ---------------------------------------------------------------------------

def _skill_weight(skill: str, weights: dict[str, float] | None) -> float:
    if not weights:
        return 1.0
    return float(weights.get(skill, 1.0))


def _predict_roles(text: str) -> tuple[dict[str, float] | None, dict | None]:
    """Returns ({role: probability}, model_info) or (None, reason) if unavailable."""
    model = get_role_model()
    if not model:
        return None, {"role_model": "not trained on this server"}
    pipeline = model["pipeline"]
    proba = pipeline.predict_proba([text[:20000]])[0]
    classes = pipeline.classes_
    scores = {str(c): float(p) for c, p in zip(classes, proba) if p > 0.01}
    info = {"role_model": "calibrated TF-IDF + logistic regression", "trained_on": "962 labelled real resumes"}
    return scores, info


def _semantic_similarity(resume_text: str, jd_text: str) -> tuple[float | None, int]:
    model = get_matcher()
    if not model:
        return None, 0
    vectorizer = model["vectorizer"]
    import numpy as np
    from sklearn.preprocessing import normalize

    vecs = normalize(vectorizer.transform([resume_text[:20000], jd_text[:20000]]))
    sim = float((vecs[0] @ vecs[1].T).toarray()[0][0]) if hasattr(vecs[1].T, "toarray") else float(vecs[0].multiply(vecs[1].T).sum())
    return sim, int(len(vectorizer.vocabulary_))


# ---------------------------------------------------------------------------
# Structure checks (unchanged from the original scorer)
# ---------------------------------------------------------------------------

def _structure_score(sections: dict[str, str], full_text: str) -> tuple[float, list[str], list[str]]:
    """Returns (score_out_of_WEIGHTS['structure'], warnings, checklist_notes)."""
    max_points = WEIGHTS["structure"]
    score = 0.0
    warnings: list[str] = []
    notes: list[str] = []

    checks = [
        ("contact", bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", full_text)) and bool(re.search(r"(?:\+?91[\-\s]?)?[6-9]\d{9}", full_text)),
         3.0, "Email and phone number found in the resume",
         "Add a professional email and a phone number at the top."),
        ("education", bool(sections.get("education")), 2.0, "Education section present",
         "Add an Education section with degree, institution and year."),
        ("skills", bool(sections.get("skills")), 2.0, "Skills section present",
         "Add a Skills section so ATS-style parsers can find your skills."),
        ("exp_or_proj", bool(sections.get("experience") or sections.get("projects")), 3.0,
         "Experience or Projects section present",
         "Add Projects and/or Experience sections — they carry the strongest evidence."),
        ("dates", bool(re.search(r"\b(?:19|20)\d{2}\b", full_text)), 2.0, "Dates found (years present)",
         "Add dates (years) to education, experience and projects."),
        ("bullets", len([l for l in full_text.splitlines() if BULLET_RE.match(l)]) >= 5, 1.5,
         "Uses bullet points (5 or more)",
         "Use bullet points instead of paragraphs for achievements."),
        ("length", 180 <= len(full_text.split()) <= 900, 1.0, "Length in a reasonable range (180–900 words)",
         "Resumes under ~180 words look thin; over ~900 words get skimmed. Aim for one page."),
        ("action_verbs", len(re.findall(r"(?im)^\s*(?:[-•*]|\d+[.)])?\s*\b(" + "|".join(ACTION_VERBS) + r")\b", full_text)) >= 3,
         0.5, "Bullets start with action verbs (built, led, improved…)",
         "Start achievement bullets with action verbs and quantify results where true."),
    ]
    scale = max_points / 15.0
    for key, passed, points, note, warning in checks:
        if passed:
            score += points * scale
            notes.append(f"✓ {note}")
        else:
            warnings.append(warning)
            notes.append(f"✗ {note} — not found")
    return round(score, 1), warnings, notes


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def score_resume(resume_text: str, jd_text: str, jd_title: str | None = None) -> dict:
    resume_text = (resume_text or "").strip()
    jd_text = (jd_text or "").strip()
    if not resume_text:
        return {"error": "Resume text is empty."}
    if not jd_text:
        return {"error": "Job description is empty."}

    sections = split_sections(resume_text)
    requirements = extract_requirements(jd_text, jd_title)
    required_skills = requirements["skills"]

    matcher = get_matcher()
    skill_weights = matcher["skill_weights"] if matcher else None
    matcher_vocab = len(matcher["vectorizer"].vocabulary_) if matcher else 0

    resume_all = resume_text.lower()
    evidence_text = "\n".join(
        sections.get(key, "") for key in ("experience", "projects", "achievements", "publications")
    ).lower()
    skills_line = sections.get("skills", "").lower()
    intro_text = "\n".join([sections.get("_header", ""), sections.get("summary", "")]).lower()

    # --- 1. Required skills, weighted by real-posting IDF (WEIGHTS.keywords) ---
    matched, missing = [], []
    for skill in required_skills:
        aliases = SKILLS.get(skill, [skill.lower()])
        if any(re.search(rf"(?<![a-z0-9+#]){a}(?![a-z0-9+#])", resume_all) for a in aliases):
            matched.append(skill)
        else:
            missing.append(skill)
    total_weight = sum(_skill_weight(s, skill_weights) for s in required_skills)
    matched_weight = sum(_skill_weight(s, skill_weights) for s in matched)
    kw_frac = (matched_weight / total_weight) if total_weight else 0.0
    kw_score = round(WEIGHTS["keywords"] * kw_frac, 1)

    # --- 2. Evidence in experience/projects (WEIGHTS.evidence), same weights ---
    evidenced = [s for s in matched if _skill_in_text(s, evidence_text)]
    only_listed = [s for s in matched if s not in evidenced]
    ev_weight = sum(_skill_weight(s, skill_weights) for s in evidenced)
    ev_frac = (ev_weight / total_weight) if total_weight else 0.0
    ev_score = round(WEIGHTS["evidence"] * min(ev_frac, 1.0), 1)

    # --- 3. Role & semantic alignment (WEIGHTS.role) ---
    resume_roles, role_model_info = _predict_roles(resume_text)
    jd_roles, _ = _predict_roles(f"{jd_title or ''}\n{jd_text[:4000]}")
    role_model_available = resume_roles is not None and jd_roles is not None
    semantic_sim, _ = _semantic_similarity(resume_text, jd_text)

    if role_model_available:
        jd_top_role = max(jd_roles, key=jd_roles.get)
        role_prob = float(resume_roles.get(jd_top_role, 0.0))
        semantic_component = min(1.0, (semantic_sim or 0.0) * SEMANTIC_RESCALE)
        role_frac = 0.65 * role_prob + 0.35 * semantic_component
        role_detail = (
            f"The classifier reads your resume as {', '.join(r for r, _ in _top_roles(resume_roles, 3))}; the job "
            f"reads as '{jd_top_role}' — probability your resume maps there: {role_prob:.0%}. "
            f"TF-IDF similarity resume↔job: {semantic_sim:.2f} (vocabulary from {matcher_vocab:,} real postings)."
        )
        top_resume_roles = [{"role": r, "probability": round(p, 3)} for r, p in _top_roles(resume_roles, 5)]
        jd_predicted_role = {"role": jd_top_role, "probability": round(jd_roles[jd_top_role], 3)}
    else:
        # Fallback: original title-token heuristic so scoring still works.
        title_tokens = _tokens(requirements["title"])
        hits = sum(1 for t in title_tokens if t in resume_all or t in intro_text)
        role_frac = (hits / len(title_tokens)) if title_tokens else 0.0
        role_detail = "Trained role model unavailable — using job-title token matching."
        top_resume_roles = []
        jd_predicted_role = None

    role_score = round(WEIGHTS["role"] * role_frac, 1)

    # --- 4. Structure & readability (WEIGHTS.structure) ---
    struct_score, warnings, checklist = _structure_score(sections, resume_text)

    overall = round(kw_score + ev_score + role_score + struct_score)

    # --- Requirement-by-requirement evidence table ---
    requirements_evidence = []
    for item in requirements["requirement_items"]:
        where = []
        item_found = False
        for s in item["skills"]:
            if s == "years of experience":
                found = bool(re.search(r"\b(?:19|20)\d{2}\b|internship|intern", resume_all))
                where.append("dates/internships" if found else None)
                item_found = found
            elif s == "degree":
                found = bool(sections.get("education"))
                where.append("Education" if found else None)
                item_found = found
            else:
                found = False
                if _skill_in_text(s, evidence_text):
                    where.append("Experience/Projects")
                    found = True
                if _skill_in_text(s, skills_line):
                    where.append("Skills")
                    found = True
                if not found and _skill_in_text(s, resume_all):
                    where.append("elsewhere in resume")
                    found = True
                item_found = found
        requirements_evidence.append({
            "requirement": item["requirement"],
            "found": item_found,
            "where": [w for w in where if w],
        })

    # --- Suggestions (deterministic, grounded) ---
    suggestions = []
    for skill in missing[:8]:
        suggestions.append({
            "type": "missing_keyword",
            "text": f"'{skill}' is required by the job description but was not found in your resume. "
                    "If you genuinely have this skill (coursework, project, self-study), add it where "
                    "you used it. If not, do not add it.",
        })
    for skill in only_listed[:5]:
        suggestions.append({
            "type": "weak_evidence",
            "text": f"'{skill}' appears in your skills list but not in any project or experience bullet. "
                    "Add one bullet showing where you used it — evidence reads stronger than listing.",
        })
    if ev_frac < 0.5 and required_skills:
        suggestions.append({
            "type": "evidence",
            "text": "Few required skills are backed by project or experience bullets. Recruiters (and "
                    "real ATS) look for skills in context — rewrite project bullets to name the tools used.",
        })
    for w in warnings[:4]:
        suggestions.append({"type": "formatting", "text": w})
    if requirements.get("education") and not sections.get("education"):
        suggestions.append({
            "type": "formatting",
            "text": "The job description mentions an educational qualification and your resume has no "
                    "parseable Education section. Add it with institution and year.",
        })

    breakdown = [
        {
            "component": COMPONENT_LABELS["keywords"],
            "weight": WEIGHTS["keywords"],
            "earned": kw_score,
            "detail": (
                f"{len(matched)}/{len(required_skills)} required skills found in the resume, weighted by "
                "how rare/specific each skill is across real postings"
                if required_skills else "No dictionary skills detected in the job description"
            ),
        },
        {
            "component": COMPONENT_LABELS["evidence"],
            "weight": WEIGHTS["evidence"],
            "earned": ev_score,
            "detail": (
                f"{len(evidenced)}/{len(required_skills) or 1} matched skills appear in Experience/Projects bullets"
                if required_skills else "No skills to evidence"
            ),
        },
        {
            "component": COMPONENT_LABELS["role"],
            "weight": WEIGHTS["role"],
            "earned": role_score,
            "detail": role_detail,
        },
        {
            "component": COMPONENT_LABELS["structure"],
            "weight": WEIGHTS["structure"],
            "earned": struct_score,
            "detail": f"{sum(1 for c in checklist if c.startswith('✓'))}/{len(checklist)} structure checks passed",
        },
    ]

    metrics = get_metrics()
    matcher_metrics = metrics.get("matcher", {})
    role_metrics = metrics.get("role_clf", {})

    return {
        "overall": overall,
        "max": 100,
        "score_label": "ATS-style match score",
        "breakdown": breakdown,
        "job_title": requirements["title"],
        "matched_keywords": matched,
        "missing_keywords": missing,
        "evidenced_keywords": evidenced,
        "skills_only_listed": only_listed,
        "requirements_evidence": requirements_evidence,
        "suggestions": suggestions,
        "parsing_warnings": warnings,
        "structure_checklist": checklist,
        "sections_found": [k for k in sections if k != "_other" and sections.get(k)],
        "predicted_roles": top_resume_roles,
        "jd_predicted_role": jd_predicted_role,
        "semantic_similarity": round(semantic_sim, 3) if semantic_sim is not None else None,
        "model_info": {
            "role_model_available": bool(role_model_available),
            "role_model_cv_accuracy": role_metrics.get("cv_accuracy"),
            "matcher_retrieval_rank1": (matcher_metrics.get("retrieval_eval") or {}).get("rank1"),
            "matcher_vocabulary": matcher_vocab,
            "skill_weights_source": (
                f"IDF across {matcher_metrics.get('corpus', {}).get('naukri_descriptions', 0):,} real Naukri postings"
                if skill_weights else "not trained — flat weights"
            ),
            "note": role_model_info or {},
        },
        "integrity_note": (
            "'Not found in the resume' means the text was not detected — it does NOT mean you lack "
            "the skill. Only add keywords that are true for you. This score measures resume–job "
            "description alignment; it is not a prediction of hiring outcomes and is not affiliated "
            "with any real ATS product."
        ),
        "methodology": (
            "Weighted breakdown trained on real data: 30% required-skill coverage weighted by each "
            "skill's inverse document frequency across ~20K real Naukri postings, 25% evidence of "
            "those skills inside project/experience bullets, 30% role alignment from a classifier "
            "trained on 962 labelled real resumes plus TF-IDF similarity in a real-postings "
            "vocabulary, 15% structure and parseability. Weights are a product choice, not a "
            "validated hiring formula."
        ),
    }


def _top_roles(roles: dict[str, float], k: int) -> list[tuple[str, float]]:
    ordered = sorted(roles.items(), key=lambda kv: kv[1], reverse=True)
    return [(role, prob) for role, prob in ordered[:k]]


def _skill_in_text(skill: str, text: str) -> bool:
    aliases = SKILLS.get(skill, [skill.lower()])
    return any(re.search(rf"(?<![a-z0-9+#]){a}(?![a-z0-9+#])", text) for a in aliases)


def _tokens(value: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", value.lower()) if len(t) >= 3 and t not in STOPWORDS}
