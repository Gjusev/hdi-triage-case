"""Simple, reasonable preprocessing: unescape line breaks, drop HTML, collapse whitespace.

Heavy NLP cleaning (stop-word removal, stemming, lemmatisation) is deliberately absent:
the embedding model was trained on natural text, and the assignment asks for simple steps.
"""

import hashlib
import html
import re

_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Normalise a raw CSV field to plain single-line text."""
    if not isinstance(text, str):
        return ""
    text = text.replace("\\r", " ").replace("\\n", " ").replace("\\t", " ")
    text = html.unescape(text)
    text = _BR_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def build_text(subject: str | None, body: str | None) -> str:
    """Model input: cleaned subject and body. 13 % of the dataset has no subject,
    so the body alone is used in that case."""
    subject, body = clean_text(subject), clean_text(body)
    if subject and body:
        return f"{subject} - {body}"
    return subject or body


def word_count(text: str) -> int:
    return len(text.split())


def snippet(text: str, max_chars: int) -> str:
    """Short preview for the result files; the full text is never written out."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def short_hash(text: str) -> str:
    """First 8 hex digits of the SHA-1 of the cleaned text, to verify a ticket_id."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
