from __future__ import annotations

import pytest

from mblab.privacy import redact_text, scan_text

# Fake credentials are assembled at runtime so the source never contains a
# literal that secret scanners would flag.
FAKE_OPENAI = "sk-" + "proj-" + "A" * 24
FAKE_GITHUB = "gh" + "p_" + "a1" * 18
FAKE_AWS = "AK" + "IA" + "B" * 16
FAKE_STRIPE = "sk" + "_live_" + "C" * 24
FAKE_GITHUB_REFRESH = "gh" + "r_" + "d4" * 18
FAKE_GITLAB = "gl" + "pat-" + "E" * 20
FAKE_HUGGINGFACE = "h" + "f_" + "F" * 34
FAKE_NPM = "np" + "m_" + "G" * 36
FAKE_GOOGLE_OAUTH = "ya" + "29." + "H" * 30
FAKE_SLACK_WEBHOOK = "https://hooks.slack" + ".com/services/T000/B000/" + "J" * 24
FAKE_JWT = "ey" + "JhbGciOiJIUzI1NiJ9." + "ey" + "JzdWIiOiIxMjM0NTY3ODkwIn0." + "K" * 20
FAKE_PRIVATE_KEY = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIE...\n-----END RSA PRIVATE KEY-----"


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("mail me: a.b@example.co.kr", "e-mail address"),
        ("call 010-1234-5678", "phone number"),
        ("call +82 10 1234 5678", "phone number"),
        ("id 900101-1234567", "resident registration number"),
        (FAKE_OPENAI, "API key or token"),
        (FAKE_GITHUB, "API key or token"),
        (FAKE_AWS, "API key or token"),
        ("card 4111 1111 1111 1111", "payment card number"),
        ("office 02-123-4567", "phone number"),
        ("office (031) 1234-5678", "phone number"),
        ("office 051 123 4567", "phone number"),
        ("foreign resident 900101-5234567", "resident registration number"),
        (FAKE_PRIVATE_KEY, "private key"),
        (FAKE_STRIPE, "API key or token"),
        (FAKE_GITHUB_REFRESH, "API key or token"),
        (FAKE_GITLAB, "API key or token"),
        (FAKE_HUGGINGFACE, "API key or token"),
        (FAKE_NPM, "API key or token"),
        (FAKE_GOOGLE_OAUTH, "API key or token"),
        (FAKE_SLACK_WEBHOOK, "API key or token"),
        (f"Authorization: Bearer {FAKE_JWT}", "API key or token"),
    ],
)
def test_detects_common_patterns(text, kind):
    assert kind in {f.kind for f in scan_text(text, "notes")}


@pytest.mark.parametrize(
    "text",
    [
        "ANSWER: 2027-02-27",
        "C(23,3) - 4*C(13,3) + 6 = 1771 - 1144 + 6 = 633\nANSWER: 633",
        "2027 -> 57 -> 74 -> 65 -> 61 -> 37 -> 58 -> 89 -> 145 -> 42 -> 20 -> 4 -> 16",
        "Thought for 1m 12s",
        "1234567890123456",  # fails the Luhn check
        "0212345678",  # a digit run without separators is not read as a landline
        "2026-02-03 and 2026-031-1234",
        "eyJ is how base64 JSON starts",
        "-----BEGIN PUBLIC KEY-----",
        "hf_hub_download(repo_id)",
        "",
    ],
)
def test_no_false_positives_on_task_content(text):
    assert scan_text(text, "response_text") == []
    assert redact_text(text) == text


def test_redaction_covers_overlapping_matches_and_preserves_surrounding_text():
    # The token extends past the end of the email domain. Both matches must be covered.
    value = "reviewer@example." + FAKE_OPENAI
    assert redact_text(f"Contact {value}, see [trial].") == "Contact [redacted], see [trial]."


@pytest.mark.parametrize(
    "secret", [FAKE_STRIPE, FAKE_JWT, FAKE_SLACK_WEBHOOK, FAKE_PRIVATE_KEY.split("\n")[0]]
)
def test_redaction_hides_new_secret_kinds(secret):
    redacted = redact_text(f"before {secret} after")
    assert secret not in redacted
    assert redacted.startswith("before [redacted]")
