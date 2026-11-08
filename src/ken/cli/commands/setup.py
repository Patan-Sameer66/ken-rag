"""`ken setup` — onboarding wizard (P10)."""

from __future__ import annotations

import platform
import sys
import time

import typer
from rich.markup import escape
from rich.prompt import Confirm

from ken import config as ken_config
from ken import log
from ken.cli.context import get_app_context
from ken.config import Settings
from ken.models.ollama import OllamaClient
from ken.setup.clients import detect_clients
from ken.setup.hardware import detect_hardware
from ken.setup.models import PullProgress
from ken.setup.wizard import Confirm as ConfirmFn
from ken.setup.wizard import SetupReport, Wizard, WizardDeps, run_command, start_ollama_detached
from ken.sysexec import find_executable

PROBE_TIMEOUT_S = 5.0


def setup(
    ctx: typer.Context,
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Accept model downloads and starting Ollama (never registers MCP clients)."
    ),
) -> None:
    """Check Ollama, detect hardware, pull models, and offer MCP registration."""
    run_wizard(get_app_context(ctx).settings, assume_yes=yes)


def run_wizard(settings: Settings, *, assume_yes: bool = False) -> SetupReport:
    deps = WizardDeps(
        confirm=make_confirm(assume_yes=assume_yes, interactive=sys.stdin.isatty()),
        ollama=lambda s: OllamaClient(s.ollama.host, PROBE_TIMEOUT_S, retries=1),
        which=find_executable,
        run=run_command,
        start_ollama=start_ollama_detached,
        hardware=detect_hardware,
        clients=detect_clients,
        system=platform.system(),
        sleep=time.sleep,
        pull_progress=pull_printer(),
        pull_client=lambda s: OllamaClient.from_settings(s.ollama),  # pulls can be silent for minutes
    )
    return Wizard(settings, deps, log.console(), ken_config.global_config_path()).run()


def make_confirm(*, assume_yes: bool, interactive: bool) -> ConfirmFn:
    """`--yes` accepts ordinary steps; `sensitive` ones (changing other tools' config) always ask."""

    def confirm(question: str, default: bool, *, sensitive: bool = False) -> bool:
        if assume_yes and not sensitive:
            return True
        if not interactive:
            return False
        return Confirm.ask(escape(question), default=default, console=log.console())

    return confirm


def pull_printer(step_pct: int = 10) -> PullProgress:
    state = {"status": "", "pct": -step_pct}

    def show(status: str, done: int | None, total: int | None) -> None:
        out = log.console()
        if total and done is not None:
            pct = int(100 * done / total)
            if pct >= state["pct"] + step_pct or pct == 100:
                state["pct"] = pct
                out.print(f"  [dim]{status} {pct}%[/]")
            return
        if status and status != state["status"]:
            state["status"], state["pct"] = status, -step_pct
            out.print(f"  [dim]{status}[/]")

    return show
