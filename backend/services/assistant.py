"""Website assistant: retrieval over WorkProof's curated knowledge base.

Grounding contract (from the product brief):
- Answer only from KB passages; never invent verification results or scores.
- If retrieval finds nothing relevant, say so honestly and offer the routes.
- Navigation requests return direct internal links.

Retrieval: TF-IDF cosine similarity over the KB (fitted at import time),
blended with the curated keyword bonuses. This replaced pure token-overlap
counting, which missed paraphrases.
"""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .knowledge_base import KB

STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "with", "to", "of", "in", "on", "at",
    "is", "are", "be", "will", "you", "your", "i", "me", "my", "we", "our", "as",
    "by", "from", "that", "this", "it", "its", "do", "does", "did", "can", "could",
    "how", "what", "when", "where", "which", "who", "why", "if", "about", "am",
    "should", "would", "there", "their", "have", "has", "had", "was", "were",
    "get", "got", "please", "tell", "want", "need", "know", "like", "just", "any",
    "also", "so", "not", "no", "yes", "but", "they", "them", "he", "she", "up",
}

ROUTE_LINKS = {
    "/": "Home",
    "/verify": "Verify an Offer",
    "/resume": "Resume Scorer",
    "/jobs": "Jobs",
}

# Direct navigation intents
NAV_INTENTS = [
    (re.compile(r"\b(verify|check).{0,30}\b(offer|internship|message|mail|email)\b|\boffer\b.{0,20}\b(verify|check)\b", re.I), "/verify"),
    (re.compile(r"\b(resume|cv)\b.{0,40}\b(score|scorer|match|ats|improve|upload)\b|resume\s+scorer", re.I), "/resume"),
    (re.compile(r"\b(jobs?|internships?|listings?|opportunit)\b", re.I), "/jobs"),
    (re.compile(r"\b(home|start|begin|first)\b.{0,20}\b(page|here|start)?\b$", re.I), "/"),
]


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9+#]+", text.lower()) if len(t) >= 2 and t not in STOPWORDS]


_KB_TEXTS = [p["text"] + " " + p["title"] for p in KB]
_vectorizer = TfidfVectorizer(
    lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True, strip_accents="unicode",
    token_pattern=r"[a-z0-9+#]{2,}",
)
_kb_matrix = normalize(_vectorizer.fit_transform(_KB_TEXTS))


def _sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z“'])", text)
    return [p.strip() for p in parts if p.strip()]


def retrieve(query: str, top_k: int = 2) -> list[tuple[dict, float]]:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    q_vec = normalize(_vectorizer.transform([query]))
    sims = (_kb_matrix @ q_vec.T).toarray().ravel()
    scored = []
    for i, passage in enumerate(KB):
        keyword_bonus = sum(2 for kw in passage["keywords"] if kw in query.lower())
        score = float(sims[i]) * 6.0 + keyword_bonus
        scored.append((passage, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    top = [(p, s) for p, s in scored[:top_k] if s > 0.6]
    return top


def _is_greeting(message: str) -> bool:
    return bool(re.fullmatch(r"\s*(hi|hello|hey|yo|namaste|good (?:morning|afternoon|evening)|hola)[!. ]*\s*", message.lower()))


def answer(message: str) -> dict:
    """Return {answer, sources, links, grounded}."""
    message = (message or "").strip()
    if not message:
        return {
            "answer": "Ask me anything about WorkProof — verifying offers, the resume score, or how job listings are checked.",
            "sources": [], "links": [], "grounded": False,
        }

    if _is_greeting(message):
        return {
            "answer": (
                "Hi! I'm the WorkProof assistant. I can explain how offer verification works, "
                "what the resume score means, how job listings get their status labels, or point "
                "you to the right page. What would you like to know?"
            ),
            "sources": [], "links": ["/verify", "/resume", "/jobs"], "grounded": True,
        }

    for pattern, route in NAV_INTENTS:
        if pattern.search(message):
            hits = retrieve(message, top_k=1)
            page = ROUTE_LINKS.get(route, route)
            if hits:
                return {
                    "answer": f"You can do that on the {page} page. " + _first_relevant_sentence(hits[0][0], message),
                    "sources": [hits[0][0]["title"]],
                    "links": [route],
                    "grounded": True,
                }
            return {
                "answer": f"You can do that on the {page} page.",
                "sources": [], "links": [route], "grounded": True,
            }

    hits = retrieve(message, top_k=2)
    if not hits:
        return {
            "answer": (
                "I don't have that in WorkProof's documentation, so I can't confirm an answer — "
                "and I won't guess. I can help with: verifying an offer, understanding your "
                "resume match score, how job listings are checked, or privacy handling. You can "
                "also reach the team through the Report an Issue link on the Jobs page."
            ),
            "sources": [], "links": ["/verify", "/resume", "/jobs"], "grounded": False,
        }

    primary, _ = hits[0]
    sentences = _sentence_split(primary["text"])
    q_tokens = set(_tokenize(message))
    ranked = sorted(
        sentences,
        key=lambda s: sum(1 for t in _tokenize(s) if t in q_tokens),
        reverse=True,
    )
    chosen = ranked[:3]
    # Keep sentences in original order so the answer reads naturally.
    answer_sentences = [s for s in sentences if s in chosen]

    reply = f"{answer_sentences[0]}" if len(answer_sentences) == 1 else " ".join(answer_sentences)

    sources = [p["title"] for p, _ in hits]
    links = []
    for p, _ in hits:
        if p["page"] not in links:
            links.append(p["page"])

    return {"answer": reply, "sources": sources, "links": links, "grounded": True}


def _first_relevant_sentence(passage: dict, message: str) -> str:
    q_tokens = set(_tokenize(message))
    best, best_score = "", -1
    for s in _sentence_split(passage["text"]):
        score = sum(1 for t in _tokenize(s) if t in q_tokens)
        if score > best_score:
            best, best_score = s, score
    return best
