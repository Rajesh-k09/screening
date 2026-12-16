"""
Privacy, Input Sanitization, and Advisory-Only Guardrails for the Recruitment Assistant.
Ensures candidate names and personal contact info never appear in chatbot responses or logs.
"""

import re
from typing import Iterable, List, Optional

ADVISORY_NOTE = (
    "Advisory Note: Match scores measure text similarity, not hiring probabilities. "
    "Final recruitment decisions always belong to human recruiters."
)

MAX_MESSAGE_LENGTH = 1000


def sanitize_user_input(text: str) -> str:
    """Strips control characters, normalizes whitespace, and caps length."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:MAX_MESSAGE_LENGTH]


def redact_sensitive_info(text: str, forbidden_names: Optional[Iterable[str]] = None) -> str:
    """
    Removes emails, phone numbers, and any known candidate names from chatbot text.
    """
    if not text:
        return ""
    out = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[redacted-email]", text)
    out = re.sub(r"\b(?:\+?\d[\d\s\-]{7,}\d)\b", "[redacted-phone]", out)
    if forbidden_names:
        for name in forbidden_names:
            name_str = str(name).strip()
            if len(name_str) >= 3:
                out = re.sub(rf"\b{re.escape(name_str)}\b", "[Candidate]", out, flags=re.IGNORECASE)
    return out


def format_candidate_line(
    rank: int,
    candidate_id: str,
    similarity_score: float,
    years_experience: float,
    target_position: str,
    matching_skills: List[str],
    missing_skills: Optional[List[str]] = None,
) -> str:
    """Formats a candidate summary using Candidate ID only (never candidate_name)."""
    matched_str = ", ".join(matching_skills[:6]) if matching_skills else "None explicitly tagged"
    line = (
        f"{rank}. **{candidate_id}** — Similarity: `{similarity_score:.3f}` | "
        f"Exp: `{years_experience:.1f} yrs` | Role: {target_position or 'Applicant'} | "
        f"Matched skills: {matched_str}"
    )
    if missing_skills:
        miss_str = ", ".join(missing_skills[:5])
        suffix = f" (+{len(missing_skills) - 5} more)" if len(missing_skills) > 5 else ""
        line += f" | Unmentioned skills: {miss_str}{suffix}"
    return line
