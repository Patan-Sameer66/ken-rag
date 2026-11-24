"""Hardware detection -> default LLM tier. Only picks a default; `ken model use` always overrides."""

from __future__ import annotations

import platform
import subprocess
from collections.abc import Callable, Sequence

import psutil

from ken.config import Settings
from ken.errors import ConfigError
from ken.models.types import HardwareInfo, Tier

GIB = 1024**3
RAM_SHARE = 0.5  # share of system RAM a local model can reasonably use
APPLE_UNIFIED_SHARE = 0.65  # Apple Silicon GPU can use most of unified memory
NVIDIA_SMI_TIMEOUT_S = 3.0

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def detect_hardware(
    *,
    runner: Runner = subprocess.run,
    total_ram: Callable[[], int] = lambda: psutil.virtual_memory().total,
    system: Callable[[], str] = platform.system,
    machine: Callable[[], str] = platform.machine,
) -> HardwareInfo:
    return HardwareInfo(
        ram_gb=round(total_ram() / GIB, 1),
        vram_gb=_nvidia_vram_gb(runner),
        apple_silicon=system() == "Darwin" and machine().lower() in ("arm64", "aarch64"),
    )


def hardware_score(hw: HardwareInfo) -> float:
    ram_share = APPLE_UNIFIED_SHARE if hw.apple_silicon else RAM_SHARE
    return max(hw.vram_gb or 0.0, hw.ram_gb * ram_share)


def pick_tier(tiers: Sequence[Tier], score: float) -> Tier:
    for tier in sorted(tiers, key=lambda t: t.min_score, reverse=True):
        if score >= tier.min_score:
            return tier
    raise ConfigError("No [[tiers]] entry matches this machine; add a tier with min_score = 0.")


def resolve_llm_model(settings: Settings, hardware: HardwareInfo | None = None) -> str:
    """Configured model wins; otherwise the tier for this machine."""
    if settings.llm.model:
        return settings.llm.model
    hw = hardware or detect_hardware()
    return pick_tier(settings.tiers, hardware_score(hw)).llm


def _nvidia_vram_gb(runner: Runner) -> float | None:
    try:
        result = runner(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=NVIDIA_SMI_TIMEOUT_S,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    sizes_mib = [float(line) for line in result.stdout.split() if line.replace(".", "", 1).isdigit()]
    return round(max(sizes_mib) / 1024, 1) if sizes_mib else None
