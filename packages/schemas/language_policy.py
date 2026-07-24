"""Identity-language policy.

Sentinai assesses event relationships, not identity. This module enforces the
language rule programmatically: any user-facing text produced by the system
(canonical summaries, association evidence, verification conclusions) is
checked against banned identity-claim patterns. Automated tests also lint the
codebase's own string literals.
"""
from __future__ import annotations

import re

# Case-insensitive regexes for language the system must never emit.
BANNED_PATTERNS: list[str] = [
    r"\bsame\s+person\b",
    r"\bsame\s+individual\b",
    r"\bsame\s+vehicle\b",
    r"\bsame\s+car\b",
    r"\bidentity\s+match\b",
    r"\bidentity\s+(?:is\s+)?confirmed\b",
    r"\bidentity\s+established\b",
    r"\bpositively\s+identified\b",
    r"\bsuspect\s+(?:has\s+been\s+)?identified\b",
    r"\bre[- ]?id\b",
    r"\breidentif\w*\b",
    r"\bre-identif\w*\b",
    r"\bbiometric\b",
    r"\bfacial\s+recognition\b",
    r"\bface\s+match\b",
    r"\bconfirmed\s+to\s+be\s+the\s+same\b",
    r"\bidentity\s+verified\b",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in BANNED_PATTERNS]


def find_identity_language(text: str) -> list[str]:
    """Return the banned patterns matched in *text* (empty list = clean)."""
    return [p.pattern for p, raw in zip(_COMPILED, BANNED_PATTERNS) if p.search(text)] if text else []


def assert_no_identity_language(text: str, source: str = "output") -> None:
    hits = find_identity_language(text)
    if hits:
        raise IdentityLanguageError(
            f"{source} contains disallowed identity language: {hits}"
        )


class IdentityLanguageError(ValueError):
    pass
