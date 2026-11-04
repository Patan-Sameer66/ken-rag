from __future__ import annotations

import subprocess

import pytest

from ken.config import load_settings
from ken.errors import ConfigError
from ken.models.types import HardwareInfo, Tier
from ken.setup.hardware import detect_hardware, hardware_score, pick_tier

GIB = 1024**3


def smi(stdout: str = "", returncode: int = 0, exc: Exception | None = None):
    def runner(*args, **kwargs):
        if exc:
            raise exc
        return subprocess.CompletedProcess(args, returncode, stdout=stdout, stderr="")

    return runner


def test_detect_with_nvidia_multi_gpu() -> None:
    hw = detect_hardware(runner=smi("8192\n24576\n"), total_ram=lambda: 32 * GIB, system=lambda: "Linux")
    assert hw == HardwareInfo(ram_gb=32.0, vram_gb=24.0, apple_silicon=False)


@pytest.mark.parametrize(
    "runner",
    [smi(exc=FileNotFoundError()), smi(exc=subprocess.TimeoutExpired("nvidia-smi", 3)), smi(returncode=9), smi("")],
)
def test_no_gpu_paths(runner) -> None:
    assert detect_hardware(runner=runner, total_ram=lambda: 8 * GIB).vram_gb is None


def test_apple_silicon_detection() -> None:
    hw = detect_hardware(
        runner=smi(exc=FileNotFoundError()),
        total_ram=lambda: 16 * GIB,
        system=lambda: "Darwin",
        machine=lambda: "arm64",
    )
    assert hw.apple_silicon
    assert hardware_score(hw) == pytest.approx(16 * 0.65)


@pytest.mark.parametrize(
    ("ram", "vram", "expected"),
    [
        (4, None, "qwen2.5:1.5b"),  # score 2.0 -> small
        (3, None, "llama3.2:1b"),  # score 1.5 -> tiny
        (8, None, "qwen2.5:3b"),  # score 4.0 -> medium
        (16, None, "qwen3:8b"),  # score 8.0 -> large
        (8, 12.0, "qwen3:8b"),  # GPU wins
    ],
)
def test_default_tiers(ram: float, vram: float | None, expected: str) -> None:
    tiers = load_settings(env={}).tiers
    assert pick_tier(tiers, hardware_score(HardwareInfo(ram, vram, False))).llm == expected


def test_no_matching_tier() -> None:
    with pytest.raises(ConfigError, match="min_score = 0"):
        pick_tier((Tier("big", 10.0, "x"),), 1.0)
