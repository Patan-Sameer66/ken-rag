from __future__ import annotations

from pathlib import Path

import pytest

from ken.ingest.secrets import SecretFinding, scan_secrets

FIXTURE = Path(__file__).parents[2] / "fixtures" / "ingest" / "secrets_sample.txt"

# Built by concatenation so repo secret scanners don't flag the test source itself.
GH = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SLACK = "xoxb-" + "123456789012-abcdefghijkl"
OPENAI = "sk-" + "proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"


def test_fixture_has_exactly_two_findings() -> None:
    text = FIXTURE.read_text(encoding="utf-8")
    findings = scan_secrets(text)
    assert [f.kind for f in findings] == ["aws_access_key", "private_key"]
    assert [f.line for f in findings] == [3, 6]


def test_finding_offsets_point_at_match() -> None:
    text = "x = 1\nkey = AKIAIOSFODNN7EXAMPLE\n"
    (finding,) = scan_secrets(text)
    assert text[finding.start : finding.end] == "AKIAIOSFODNN7EXAMPLE"
    assert finding.line == 2


def test_finding_does_not_carry_secret_value() -> None:
    (finding,) = scan_secrets("AKIAIOSFODNN7EXAMPLE")
    assert "IOSFODNN7" not in repr(finding)
    assert isinstance(finding, SecretFinding)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        (f"token={GH}", "github_token"),
        (f"SLACK={SLACK}", "slack_token"),
        (f"OPENAI_API_KEY={OPENAI}", "openai_key"),
        ("-----BEGIN RSA PRIVATE KEY-----", "private_key"),
        ("-----BEGIN OPENSSH PRIVATE KEY-----", "private_key"),
        ("-----BEGIN EC PRIVATE KEY-----", "private_key"),
        ("-----BEGIN ENCRYPTED PRIVATE KEY-----", "private_key"),
        ("ASIAIOSFODNN7EXAMPLE", "aws_access_key"),
    ],
)
def test_each_pattern(text: str, kind: str) -> None:
    assert [f.kind for f in scan_secrets(text)] == [kind]


@pytest.mark.parametrize(
    "text",
    [
        "def ask(): pass",
        "sk-short",
        "the task-list is long",
        "AKIA lower akiaiosfodnn7example",
        "-----BEGIN PUBLIC KEY-----",
        "-----BEGIN CERTIFICATE-----",
        "ghp_tooShort",
    ],
)
def test_no_false_positives(text: str) -> None:
    assert scan_secrets(text) == ()


def test_large_input_is_fast() -> None:
    import time

    text = ("sk-" + "a" * 19 + " ") * 50_000 + "-----BEGIN " * 10_000
    started = time.perf_counter()
    scan_secrets(text)
    assert time.perf_counter() - started < 2.0
