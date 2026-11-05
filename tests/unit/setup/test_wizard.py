"""Wizard behaviour across machine states, with every side effect faked (no Ollama, no subprocess)."""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from rich.console import Console

from ken.cli.commands.setup import make_confirm
from ken.config import load_settings
from ken.errors import OllamaRequestFailed
from ken.models.types import HardwareInfo
from ken.setup.clients import CLAUDE_CODE_COMMAND, AgentClients
from ken.setup.wizard import Wizard, WizardDeps

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


@dataclass
class FakeOllama:
    running: bool = True
    models: tuple[str, ...] = ()
    fail_pull: bool = False
    pulls: list[str] = field(default_factory=list)

    def is_running(self) -> bool:
        return self.running

    def list_models(self) -> tuple[str, ...]:
        return self.models

    def stream(self, path, payload, *, model=None):
        assert path == "/api/pull"
        self.pulls.append(payload["model"])
        if self.fail_pull:
            raise OllamaRequestFailed("Ollama error: pull model manifest: file does not exist")
        yield {"status": "pulling manifest"}
        yield {"status": "downloading", "completed": 50, "total": 100}
        yield {"status": "success"}

    def close(self) -> None:
        pass


NO_CLIENTS = AgentClients(claude_code=False, claude_desktop=None, cursor=None)
CLAUDE = AgentClients(claude_code=True, claude_desktop=None, cursor=None)


@dataclass
class Harness:
    ollama: FakeOllama
    answers: dict[str, bool] = field(default_factory=dict)  # question substring -> answer
    installed: bool = True
    clients: AgentClients = NO_CLIENTS
    runs: list[tuple[str, ...]] = field(default_factory=list)
    asked: list[tuple[str, bool]] = field(default_factory=list)
    started: int = 0

    def confirm(self, question: str, default: bool, *, sensitive: bool = False) -> bool:
        self.asked.append((question, sensitive))
        return next((a for k, a in self.answers.items() if k in question), default)

    def start(self) -> None:
        self.started += 1
        self.ollama.running = True

    def deps(self, **overrides) -> WizardDeps:
        values = dict(
            confirm=self.confirm,
            ollama=lambda s: self.ollama,
            which=lambda name: "/usr/bin/ollama" if self.installed and name == "ollama" else None,
            run=lambda argv: self.runs.append(tuple(argv)) or 0,
            start_ollama=self.start,
            hardware=lambda: HardwareInfo(ram_gb=16.0, vram_gb=None, apple_silicon=False),
            clients=lambda: self.clients,
            system="Linux",
            sleep=lambda s: None,
        )
        values.update(overrides)
        return WizardDeps(**values)


def _run(h: Harness, tmp_path: Path, **overrides):
    out = io.StringIO()
    settings = load_settings(env={})
    report = Wizard(settings, h.deps(**overrides), Console(file=out, width=200), tmp_path / "config.toml").run()
    return report, out.getvalue(), settings


def test_ollama_missing_shows_install_command(tmp_path: Path) -> None:
    h = Harness(FakeOllama(running=False), installed=False)
    report, text, _ = _run(h, tmp_path)
    assert report.ollama == "missing" and "install.sh" in text
    assert h.ollama.pulls == [] and (tmp_path / "config.toml").exists()


def test_stopped_declined_does_not_start(tmp_path: Path) -> None:
    h = Harness(FakeOllama(running=False), answers={"Start Ollama": False})
    report, text, _ = _run(h, tmp_path)
    assert report.ollama == "stopped" and h.started == 0 and "ollama serve" in text


def test_stopped_accepted_starts_and_pulls(tmp_path: Path) -> None:
    h = Harness(FakeOllama(running=False))
    report, _, settings = _run(h, tmp_path)
    assert h.started == 1 and report.ollama == "running"
    assert settings.embed.model in report.pulled and report.llm in report.pulled


def test_start_timeout_is_reported_not_raised(tmp_path: Path) -> None:
    h = Harness(FakeOllama(running=False))
    report, _, _ = _run(h, tmp_path, start_ollama=lambda: None)
    assert report.ollama == "stopped" and any("did not start" in p for p in report.problems)


def test_running_with_models_present_pulls_nothing(tmp_path: Path) -> None:
    settings = load_settings(env={})
    h = Harness(FakeOllama(models=("qwen3:8b", f"{settings.embed.model}:latest")))
    report, _, _ = _run(h, tmp_path)
    assert h.ollama.pulls == [] and report.problems == ()
    data = tomllib.loads((tmp_path / "config.toml").read_text(encoding="utf-8"))
    assert data["llm"]["model"] == report.llm == "qwen3:8b"  # 16 GB RAM -> 'large' tier


def test_declined_pull_and_failed_pull_never_raise(tmp_path: Path) -> None:
    h = Harness(FakeOllama(), answers={"Download": False})
    report, text, _ = _run(h, tmp_path)
    assert report.pulled == () and "ollama pull" in text
    h2 = Harness(FakeOllama(fail_pull=True))
    report2, _, _ = _run(h2, tmp_path)
    assert report2.pulled == () and any("Could not pull" in p for p in report2.problems)


def test_unexpected_step_errors_never_raise(tmp_path: Path) -> None:
    def boom():
        raise RuntimeError("no psutil")

    report, _, _ = _run(Harness(FakeOllama()), tmp_path, hardware=boom, clients=boom)
    assert any("RuntimeError" in p for p in report.problems)


def test_registration_only_after_yes(tmp_path: Path) -> None:
    declined = Harness(FakeOllama(), clients=CLAUDE)  # default answer for registration is "no"
    report, _, _ = _run(declined, tmp_path)
    assert declined.runs == [] and not report.registered
    assert any(sensitive for q, sensitive in declined.asked if "Claude Code" in q)
    accepted = Harness(FakeOllama(), clients=CLAUDE, answers={"Claude Code": True})
    report, _, _ = _run(accepted, tmp_path)
    assert accepted.runs == [CLAUDE_CODE_COMMAND] and report.registered


def test_assume_yes_never_registers(tmp_path: Path) -> None:
    h = Harness(FakeOllama(), clients=CLAUDE)
    _run(h, tmp_path, confirm=make_confirm(assume_yes=True, interactive=False))
    assert h.runs == [] and h.ollama.pulls  # downloads accepted, registration not
    assert make_confirm(assume_yes=False, interactive=False)("Download x?", True) is False


def test_desktop_and_cursor_get_snippets(tmp_path: Path) -> None:
    clients = AgentClients(claude_code=False, claude_desktop=tmp_path / "Claude", cursor=tmp_path / ".cursor")
    _, text, _ = _run(Harness(FakeOllama(), clients=clients), tmp_path)
    assert text.count('"mcpServers"') == 2


@pytest.mark.parametrize("system,needle", [("Windows", "winget"), ("Darwin", "brew")])
def test_install_hint_per_os(tmp_path: Path, system: str, needle: str) -> None:
    _, text, _ = _run(Harness(FakeOllama(running=False), installed=False), tmp_path, system=system)
    assert needle in text


def test_start_failure_is_stopped_not_missing(tmp_path: Path) -> None:
    def broken() -> None:
        raise OSError("access denied")

    report, _, _ = _run(Harness(FakeOllama(running=False)), tmp_path, start_ollama=broken)
    assert report.ollama == "stopped" and any("Could not start" in p for p in report.problems)


def test_pulls_use_the_long_timeout_client(tmp_path: Path) -> None:
    probe, puller = FakeOllama(), FakeOllama()
    h = Harness(probe)
    report, _, _ = _run(h, tmp_path, pull_client=lambda s: puller)
    assert probe.pulls == [] and len(puller.pulls) == 2 and len(report.pulled) == 2


def test_first_pull_failure_still_offers_second(tmp_path: Path) -> None:
    class FailFirst(FakeOllama):
        def stream(self, path, payload, *, model=None):
            if not self.pulls:
                self.pulls.append(payload["model"])
                raise RuntimeError("connection reset")
            yield from super().stream(path, payload, model=model)

    report, _, _ = _run(Harness(FailFirst()), tmp_path)
    assert len(report.pulled) == 1 and any("Could not pull" in p for p in report.problems)


def test_declined_llm_is_not_pinned_and_config_not_rewritten(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    _run(Harness(FakeOllama(), answers={"Download": False}), tmp_path)
    assert "[llm]" not in config.read_text(encoding="utf-8")
    config.write_text("# my comment\n", encoding="utf-8")
    _run(Harness(FakeOllama(), answers={"Download": False}), tmp_path)
    assert config.read_text(encoding="utf-8") == "# my comment\n"


def test_markup_in_problems_does_not_crash(tmp_path: Path) -> None:
    def boom():
        raise RuntimeError("bad [/x] markup")

    report, text, _ = _run(Harness(FakeOllama()), tmp_path, hardware=boom)
    assert "[/x]" in text and report.problems
