"""Best-effort scan for personal data or secrets in recorded text.

This is a safety net before sharing a study, not a guarantee: it finds common
patterns (e-mail addresses, phone numbers, registration and card numbers,
private keys, API keys and tokens) and never prints the matched value itself.
Read your data before you publish it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "e-mail address",
        re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ),
    ("phone number", re.compile(r"(?<![\d-])01[016789][ -]?\d{3,4}[ -]?\d{4}(?![\d-])")),
    ("phone number", re.compile(r"(?<!\w)\+\d{1,3}[ -]?\d{1,4}[ -]?\d{3,4}[ -]?\d{4}(?!\d)")),
    # Korean landlines (02 Seoul, 0[3-6][1-5] regional). Separators are required so plain
    # digit runs in task content are not read as phone numbers.
    (
        "phone number",
        re.compile(r"(?<![\d-])(?:02|0[3-6][1-5])(?:[ -]|\) ?)\d{3,4}[ -]\d{4}(?![\d-])"),
    ),
    # Residents use 1-4 and registered foreigners 5-8 in the seventh digit.
    ("resident registration number", re.compile(r"(?<!\d)\d{6}-[1-8]\d{6}(?!\d)")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("API key or token", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("API key or token", re.compile(r"\b[rs]k_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("API key or token", re.compile(r"\b(?:ghp|gho|ghs|ghu|ghr)_[A-Za-z0-9]{30,}")),
    ("API key or token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}")),
    ("API key or token", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("API key or token", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("API key or token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("API key or token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("API key or token", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("API key or token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("API key or token", re.compile(r"\bya29\.[A-Za-z0-9_-]{20,}")),
    ("API key or token", re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9_/-]{20,}")),
    (
        "API key or token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ),
]
_CARD_CANDIDATE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


@dataclass(frozen=True)
class PrivacyFinding:
    kind: str
    field: str


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _card_matches(text: str) -> Iterator[re.Match[str]]:
    for match in _CARD_CANDIDATE.finditer(text):
        if _luhn_ok(re.sub(r"\D", "", match.group())):
            yield match


def redact_text(text: str) -> str:
    """Mask every detected span in a diagnostic, including overlapping matches."""
    spans = [match.span() for _, pattern in _PATTERNS for match in pattern.finditer(text)]
    spans.extend(match.span() for match in _card_matches(text))
    if not spans:
        return text
    parts: list[str] = []
    end = 0
    for start, stop in sorted(spans):
        if start >= end:
            parts.extend((text[end:start], "[redacted]"))
        end = max(end, stop)
    parts.append(text[end:])
    return "".join(parts)


def scan_text(text: str | None, field: str) -> list[PrivacyFinding]:
    if not text:
        return []
    findings: list[PrivacyFinding] = []
    kinds: set[str] = set()
    for kind, pattern in _PATTERNS:
        if kind not in kinds and pattern.search(text):
            kinds.add(kind)
            findings.append(PrivacyFinding(kind, field))
    if next(_card_matches(text), None) is not None:
        findings.append(PrivacyFinding("payment card number", field))
    return findings
