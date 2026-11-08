"""M5: whole-token spans, AWS secret / generic assignment / JWT detectors, linear-time scanning.

Every secret-looking value is built at runtime so repo secret scanners do not flag this file.
"""

from __future__ import annotations

import base64
import json
import time

import pytest

from ken.ingest.secrets import looks_random, scan_secrets

RANDOM_40 = "wJalrXUtnFEMI" + "/K7MDENG/bPxRfiCY" + "Q1w2E3r4T5"  # 40 chars, base64 alphabet
STRONG = "Zq8" + "!vR2#kLp9" + "Wm4"


def _jwt() -> str:
    def seg(obj: dict[str, object]) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    signature = "SflKxw" + "RJSMeKKF2QT4"
    return ".".join((seg({"alg": "HS256", "typ": "JWT"}), seg({"sub": "1234567890", "name": "x"}), signature))


def _kinds(text: str) -> list[str]:
    return [f.kind for f in scan_secrets(text)]


@pytest.mark.parametrize(
    ("token", "kind"),
    [
        ("ghp_" + "A" * 300, "github_token"),
        ("github_pat_" + "B1_" * 100, "github_token"),
        ("glpat-" + "c" * 400, "gitlab_token"),
        ("xoxb-" + "1-" * 200, "slack_token"),
        ("sk-ant-" + "d" * 300, "anthropic_key"),
        ("sk-" + "proj-" + "E" * 300, "openai_key"),
        ("sk_" + "live_" + "F" * 150, "stripe_key"),
        ("hf_" + "G" * 100, "huggingface_token"),
    ],
)
def test_long_tokens_are_covered_whole(token: str, kind: str) -> None:
    text = f"x = {token} # tail"
    (finding,) = scan_secrets(text)
    assert finding.kind == kind
    assert text[finding.start : finding.end] == token


@pytest.mark.parametrize(
    "line",
    [
        f"aws_secret_access_key = {RANDOM_40}",
        f'AWS_SECRET_ACCESS_KEY="{RANDOM_40}"',
        f"export AWS_SECRET={RANDOM_40}",
        f'"aws_secret_access_key": "{RANDOM_40}"',
        f"aws_secret_key: {RANDOM_40}",
    ],
)
def test_aws_secret_key_next_to_keyword(line: str) -> None:
    findings = scan_secrets(line)
    assert [f.kind for f in findings] == ["aws_secret_key"]
    assert RANDOM_40 in line[findings[0].start : findings[0].end]


def test_bare_40_char_string_is_not_aws_secret() -> None:
    assert scan_secrets(f"checksum = {RANDOM_40}") == ()


@pytest.mark.parametrize(
    "line",
    [
        f'password = "{STRONG}"',
        f"DB_PASSWORD='{STRONG}'",
        f'"api_key": "{STRONG}"',
        f"client_secret: '{STRONG}'",
        f'auth_token := "{STRONG}"',
        f":passwd => '{STRONG}'",
    ],
)
def test_generic_secret_assignment(line: str) -> None:
    assert _kinds(line) == ["generic_secret"]


@pytest.mark.parametrize(
    "line",
    [
        f"password = {STRONG}",  # unquoted
        'password = "short1A"',  # < 8 chars
        'password = "changeme123"',
        'password = "xxxxxxxxxxxx"',
        'token = "${GITHUB_TOKEN}"',
        'api_key = "<your-api-key>"',
        'secret = "%(SECRET)s"',
        'token_url = "https://auth.host/oauth/T0ken"',
        'password_field = "Password1!"',
        'token_type = "access_token"',
        'secret = "GITHUB_TOKEN"',
        'password = "hunter22"',  # low entropy for its length
        'password = "your_password_here"',
    ],
)
def test_generic_secret_ignores_placeholders(line: str) -> None:
    assert scan_secrets(line) == ()


def test_generic_rejection_does_not_hide_inner_token() -> None:
    token = "ghp_" + "Q" * 40
    assert _kinds(f'token = "{token}"') == ["github_token"]


def test_jwt_detected() -> None:
    jwt = _jwt()
    text = f"Authorization: Bearer {jwt}\n"
    (finding,) = scan_secrets(text)
    assert finding.kind == "jwt"
    assert text[finding.start : finding.end] == jwt


@pytest.mark.parametrize("text", ["eyJhbGciOiJIUzI1NiJ9", "eyJhbGciOiJIUzI1NiJ9.notjwt.sig", "eyJ.eyJ.x"])
def test_jwt_lookalikes_ignored(text: str) -> None:
    assert scan_secrets(text) == ()


def test_findings_sorted_and_non_overlapping_with_private_key() -> None:
    key = "-----BEGIN " + "PRIVATE KEY-----\n" + f'password = "{STRONG}"\n' + "-----END " + "PRIVATE KEY-----\n"
    text = key + f'password = "{STRONG}"\n'
    assert _kinds(text) == ["private_key", "generic_secret"]


def test_looks_random() -> None:
    assert looks_random(STRONG)
    assert not looks_random("aaaaaaaaaaaa")
    assert not looks_random("${VAR_NAME}")


@pytest.mark.parametrize(
    "unit",
    [
        "ghp_" + "a" * 35 + " ",
        "eyJ-",
        "eyJ" + "a" * 20 + ".",
        'password="' + "password",
        "password=" * 3 + '"',
        "aws_secret_access_key = " + "A" * 39 + " ",
        "sk-" + "a" * 19 + " ",
        "xoxb-" + "-" * 9 + " ",
        "token" + "_" * 30 + "=",
    ],
)
def test_one_megabyte_adversarial_input_is_fast(unit: str) -> None:
    text = unit * (1_000_000 // len(unit))
    started = time.perf_counter()
    scan_secrets(text)
    assert time.perf_counter() - started < 1.0
