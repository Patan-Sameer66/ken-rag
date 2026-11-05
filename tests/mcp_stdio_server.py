"""Test-only `ken mcp` entry: the real stdio server, but with fake embedders (no Ollama).

Usage: python mcp_stdio_server.py <project_root> <global_config_path> <ok|down|noisy>
`noisy` writes junk to stdout (Python print AND raw fd 1) on every embedding call, to prove the
protocol stream stays clean while auto-refresh runs inside a tool call.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import ken.config
from fakes import FakeEmbedder
from ken import log
from ken.mcp.server import serve
from ken.mcp.service import KenService
from ken.models.profiles import get_profile
from mcp_helpers import DownEmbedder, settings_loader


class NoisyEmbedder(FakeEmbedder):
    def embed_documents(self, texts):  # type: ignore[override]
        print("NOISE from print()", flush=True)
        os.write(1, b"NOISE from fd 1\n")
        return super().embed_documents(texts)


def main() -> None:
    root, config_path, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    ken.config.global_config_path = lambda: config_path  # isolate from the developer's real config
    log.configure(stdout_safe=True)
    kinds = {"ok": FakeEmbedder, "down": DownEmbedder, "noisy": NoisyEmbedder}

    def factory(settings):
        return kinds[mode](profile=get_profile(settings.embed.model), dimension=16)

    serve(KenService(root, embedder_factory=factory, settings_loader=settings_loader(), check_interval_s=0.0))


if __name__ == "__main__":
    main()
