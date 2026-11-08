"""`ken setup`: friendly onboarding that never crashes and never acts without a yes.

Steps: intro -> Ollama (install hint / offer `ollama serve`) -> pull LLM (hardware tier) + embedder ->
save config -> detect Claude Code / Claude Desktop / Cursor (register only on an explicit yes) -> next steps.
Every side effect is injected (`WizardDeps`) so each machine state is testable without Ollama.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from rich.console import Console
from rich.markup import escape

from ken.config import Settings
from ken.errors import KenError
from ken.log import get_logger
from ken.models.types import HardwareInfo
from ken.setup.clients import CLAUDE_CODE_COMMAND, MCP_JSON_SNIPPET, AgentClients, Which
from ken.setup.config_write import update_config
from ken.setup.hardware import hardware_score, pick_tier
from ken.setup.models import PullProgress, has_model, pull_ollama
from ken.sysexec import find_executable

START_WAIT_S = 15.0
START_POLL_S = 0.5
INSTALL_HINTS = {
    "Windows": "winget install Ollama.Ollama   (or download https://ollama.com/download/windows)",
    "Darwin": "brew install ollama   (or download https://ollama.com/download/mac)",
    "Linux": "curl -fsSL https://ollama.com/install.sh | sh",
}
_log = get_logger("setup")


class Ollama(Protocol):
    def is_running(self) -> bool: ...
    def list_models(self) -> tuple[str, ...]: ...
    def stream(self, path: str, payload: Any, *, model: str | None = None) -> Any: ...
    def close(self) -> None: ...


Confirm = Callable[..., bool]  # (question, default, *, sensitive=False) -> bool


@dataclass(frozen=True)
class WizardDeps:
    confirm: Confirm
    ollama: Callable[[Settings], Ollama]
    which: Which
    run: Callable[[Sequence[str]], int]  # external command -> exit code
    start_ollama: Callable[[], None]
    hardware: Callable[[], HardwareInfo]
    clients: Callable[[], AgentClients]
    system: str
    sleep: Callable[[float], None]
    pull_progress: PullProgress | None = None
    pull_client: Callable[[Settings], Ollama] | None = None  # long-timeout client; None = probe client


@dataclass(frozen=True)
class SetupReport:
    ollama: str  # "missing" | "stopped" | "running"
    llm: str | None
    embedder: str
    pulled: tuple[str, ...] = ()
    registered: bool = False
    problems: tuple[str, ...] = field(default_factory=tuple)


class Wizard:
    def __init__(self, settings: Settings, deps: WizardDeps, out: Console, config_path: Path) -> None:
        self.settings, self.deps, self.out, self.config_path = settings, deps, out, config_path
        self.problems: list[str] = []
        self.pulled: list[str] = []
        self.available: set[str] = set()  # models present or pulled in this run

    def run(self) -> SetupReport:
        self._intro()
        llm = self._step("hardware", self._pick_llm)
        client = self._step("ollama", lambda: self.deps.ollama(self.settings))
        state = self._step("ollama", lambda: self._ollama_state(client)) if client else "missing"
        if state == "running" and client is not None:
            self._step("models", lambda: self._pull_models(client, llm))
        if client is not None:
            self._step("ollama", client.close)
        self._step("config", lambda: self._save(llm))
        registered = bool(self._step("agents", self._agents))
        self._outro(state or "missing")
        return SetupReport(
            ollama=state or "missing",
            llm=llm,
            embedder=self.settings.embed.model,
            pulled=tuple(self.pulled),
            registered=registered,
            problems=tuple(self.problems),
        )

    # -- steps ----------------------------------------------------------------------------------

    def _step(self, name: str, fn: Callable[[], Any]) -> Any:
        """Run one step; any failure is reported and setup continues (setup never crashes)."""
        try:
            return fn()
        except KenError as exc:
            self._problem(f"{exc.message}" + (f" -> {exc.fix}" if exc.fix else ""))
        except Exception as exc:  # unexpected: still keep going, details in the debug log
            _log.warning("setup step %s failed", name, exc_info=True)
            self._problem(f"{name} step failed: {type(exc).__name__}: {exc}")
        return None

    def _intro(self) -> None:
        self.out.print("[bold]ken setup[/] - semantic code search that runs 100% on this machine.")
        self.out.print("[dim]Nothing is uploaded. Models run locally through Ollama.[/]\n")

    def _pick_llm(self) -> str:
        if self.settings.llm.model:
            return self.settings.llm.model
        hw = self.deps.hardware()
        tier = pick_tier(self.settings.tiers, hardware_score(hw))
        gpu = f", GPU {hw.vram_gb:g} GB" if hw.vram_gb else ""
        self.out.print(f"Hardware: {hw.ram_gb:g} GB RAM{gpu} -> '{tier.name}' tier, LLM [bold]{tier.llm}[/]")
        return tier.llm

    def _ollama_state(self, client: Ollama) -> str:
        if client.is_running():
            self.out.print(f"[green]✓[/] Ollama is running at {self.settings.ollama.host}")
            return "running"
        if self.deps.which("ollama") is None:
            hint = INSTALL_HINTS.get(self.deps.system, INSTALL_HINTS["Linux"])
            self.out.print("[yellow]Ollama is not installed.[/] Install it, then run `ken setup` again:")
            self.out.print(f"  {hint}")
            self._problem("Ollama is not installed.")
            return "missing"
        self.out.print("[yellow]Ollama is installed but not running.[/]")
        if not self.deps.confirm("Start Ollama now (`ollama serve` in the background)?", True):
            self.out.print("  Start it later with `ollama serve`.")
            return "stopped"
        try:
            self.deps.start_ollama()
        except OSError as exc:
            self._problem(f"Could not start `ollama serve` ({exc}); start it yourself.")
            return "stopped"
        waited = 0.0
        while waited < START_WAIT_S:
            if client.is_running():
                self.out.print("[green]✓[/] Ollama started")
                return "running"
            self.deps.sleep(START_POLL_S)
            waited += START_POLL_S
        self._problem("Ollama did not start within 15 s; run `ollama serve` yourself.")
        return "stopped"

    def _pull_models(self, client: Ollama, llm: str | None) -> None:
        installed = client.list_models()
        missing = []
        for model in (m for m in (llm, self._ollama_embedder()) if m):
            if has_model(installed, model):
                self.available.add(model)
                self.out.print(f"[green]✓[/] {escape(model)} is available")
            elif self.deps.confirm(f"Download {model} with Ollama now?", True):
                missing.append(model)
            else:
                self.out.print(f"  Later: `ollama pull {escape(model)}`")
        if not missing:
            return
        puller = self.deps.pull_client(self.settings) if self.deps.pull_client else client
        try:
            for model in missing:
                self._pull_one(puller, model)
        finally:
            if puller is not client:
                puller.close()

    def _pull_one(self, client: Ollama, model: str) -> None:
        self.out.print(f"Pulling {escape(model)} ...")
        try:
            pull_ollama(client, model, self.deps.pull_progress)  # type: ignore[arg-type]
        except Exception as exc:  # one failed pull must not skip the next model
            self._problem(f"Could not pull {model}: {getattr(exc, 'message', exc)}")
            return
        self.pulled.append(model)
        self.available.add(model)
        self.out.print(f"[green]✓[/] {escape(model)} downloaded")

    def _ollama_embedder(self) -> str | None:
        return self.settings.embed.model if self.settings.embed.backend == "ollama" else None

    def _save(self, llm: str | None) -> None:
        # Pin only an LLM that is actually available; otherwise the hardware tier keeps deciding.
        pin = llm and not self.settings.llm.model and llm in self.available
        changes: dict[str, Any] = {"llm": {"model": llm}} if pin else {}
        if not changes and self.config_path.exists():
            return  # nothing new: don't rewrite (and strip comments from) the user's config
        update_config(self.config_path, changes)
        self.out.print(f"[dim]Config: {self.config_path}[/]")

    def _agents(self) -> bool:
        found = self.deps.clients()
        command = " ".join(CLAUDE_CODE_COMMAND)
        registered = False
        if found.claude_code:
            self.out.print("\nClaude Code found. ken can serve it code search over MCP.")
            question = f"Add ken to Claude Code for {Path.cwd()}? (runs `{command}`)"
            if self.deps.confirm(question, False, sensitive=True):
                code = self.deps.run(CLAUDE_CODE_COMMAND)
                registered = code == 0
                if not registered:
                    self._problem(f"`{command}` exited with code {code}; run it yourself.")
                else:
                    self.out.print("[green]✓[/] ken registered with Claude Code")
            else:
                self.out.print(f"  Later: {command}")
        for label, path in (("Claude Desktop", found.claude_desktop), ("Cursor", found.cursor)):
            if path is not None:
                self.out.print(f"\n{label} found. Add this to its MCP config ({path}):")
                self.out.print(MCP_JSON_SNIPPET, markup=False, highlight=False)
        return registered

    def _outro(self, state: str) -> None:
        self.out.print("")
        if state == "running":
            self.out.print('[bold green]Setup done.[/] Try: `ken add .` then `ken search "where is X handled"`')
        else:
            self.out.print(
                "[yellow]Setup finished with Ollama unavailable.[/] Keyword search still works after `ken add .`."
            )
        for problem in self.problems:
            self.out.print(f"  [yellow]![/] {escape(problem)}")

    def _problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)


def start_ollama_detached() -> None:
    """Launch `ollama serve` detached from this terminal (only after the user said yes)."""
    kwargs: dict[str, Any] = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    exe = find_executable("ollama")
    if exe is None:
        raise OSError("ollama is not on PATH")
    subprocess.Popen([exe, "serve"], **kwargs)


def run_command(argv: Sequence[str]) -> int:
    executable = find_executable(argv[0])  # absolute; Windows: `claude` is a .cmd shim
    if executable is None:
        raise KenError(f"`{argv[0]}` was not found on PATH.")
    try:
        return subprocess.run([executable, *argv[1:]], check=False).returncode
    except OSError as exc:
        raise KenError(f"Could not run `{argv[0]}`: {exc}") from exc
