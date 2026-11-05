"""Privacy proof: a full `add` -> `status` -> `search` -> `ask` CLI flow makes NO network connection
except to the configured Ollama host.

Every outbound socket connect / DNS lookup from Python is intercepted; only the fake Ollama server on
127.0.0.1:<port> is allowed. Native code (LanceDB/Rust) bypasses Python sockets, so the Docker scenario
also runs this file under `--network none` (scripts/run-docker-scenarios.sh).
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from fake_ollama import fake_ollama
from ken.cli.app import app
from ken.config import load_settings

LOOPBACK = {"127.0.0.1", "::1", "localhost"}
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


class NetworkGuard:
    def __init__(self, allowed_port: int) -> None:
        self.allowed_port = allowed_port
        self.blocked: list[str] = []
        self.allowed = 0

    def check(self, host: object, port: object) -> None:
        if str(host) in LOOPBACK and port == self.allowed_port:
            self.allowed += 1
            return
        self.blocked.append(f"{host}:{port}")
        raise OSError(f"network-block test: connection to {host}:{port} is not allowed")


@contextmanager
def only_ollama(monkeypatch: pytest.MonkeyPatch, port: int) -> Iterator[NetworkGuard]:
    guard = NetworkGuard(port)
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def connect(self: socket.socket, address: object) -> None:
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
            guard.check(address[0], address[1])
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: object) -> int:
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
            guard.check(address[0], address[1])
        return real_connect_ex(self, address)

    def getaddrinfo(host, port, *args, **kwargs):  # type: ignore[no-untyped-def]
        if host is not None and host not in LOOPBACK and not _is_ip(host):  # IPs: the connect check decides
            guard.blocked.append(f"dns:{host}")
            raise socket.gaierror(f"network-block test: DNS lookup of {host} is not allowed")
        return real_getaddrinfo(host, port, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    yield guard


def _is_ip(host: object) -> bool:
    try:
        ipaddress.ip_address(str(host))
    except ValueError:
        return False
    return True


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    root = tmp_path / "proj"
    root.mkdir()
    (root / "config.py").write_text(
        "def merge_settings(base, override):\n    '''Deep-merge two config dicts.'''\n"
        "    return {**base, **override}\n",
        encoding="utf-8",
    )
    (root / "README.md").write_text("# Demo\n\nSettings are merged by merge_settings.\n", encoding="utf-8")
    monkeypatch.chdir(root)
    for var in PROXY_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    return root


def _run(*args: str) -> str:
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_full_flow_talks_only_to_ollama(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings(env={})
    models = (settings.embed.model, "fake-llm:1b")
    with fake_ollama(models) as server, only_ollama(monkeypatch, server.server_address[1]) as guard:
        monkeypatch.setenv("OLLAMA_HOST", server.url)
        _run("add", ".")
        assert "file" in _run("status")
        assert "config.py" in _run("search", "how are settings merged")
        _run("model", "use", "--project", "fake-llm:1b")
        out = _run("ask", "--one-shot", "how are settings merged?")
        assert "merge_settings" in out and "Sources" in out
        out = _run("ask", "how are settings merged?")  # model without tool support -> one-shot fallback
        assert "no tool calling" in out
        _run("model", "list")
    assert guard.blocked == [], f"unexpected network access: {guard.blocked}"
    assert guard.allowed > 0
    assert ("POST", "/api/embed") in server.calls and ("POST", "/api/chat") in server.calls


def test_guard_really_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_ollama() as server, only_ollama(monkeypatch, server.server_address[1]) as guard:
        with pytest.raises(OSError):
            socket.create_connection(("93.184.216.34", 80), timeout=1)
        with pytest.raises(OSError):
            socket.getaddrinfo("example.com", 443)
    assert guard.blocked == ["93.184.216.34:80", "dns:example.com"]
