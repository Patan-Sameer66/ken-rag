"""A tiny HTTP stand-in for Ollama on 127.0.0.1 (stdlib only), so ken's REAL HTTP client can be tested offline.

Implements what ken calls: GET /api/version, GET /api/tags, POST /api/embed, POST /api/show,
POST /api/chat (streaming NDJSON, or a single JSON object when "stream" is false).
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DIM = 16
ANSWER_TOKENS = ("The answer ", "is in ", "`merge_settings` ", "[1].")


def vector(text: str, dim: int = DIM) -> list[float]:
    raw: list[float] = []
    counter = 0
    while len(raw) < dim:
        digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
        raw.extend((b - 127.5) / 127.5 for b in digest)
        counter += 1
    values = raw[:dim]
    norm = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / norm for v in values]


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format: str, *args: Any) -> None:  # keep test output clean
        pass

    def do_GET(self) -> None:
        self.server.calls.append(("GET", self.path))
        if self.path == "/api/version":
            self._json({"version": "0.0.0-fake"})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": m} for m in self.server.models]})
        else:
            self._json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        self.server.calls.append(("POST", self.path))
        if self.path == "/api/embed":
            self._json({"embeddings": [vector(t) for t in body.get("input", [])]})
        elif self.path == "/api/show":
            capabilities = ["completion", "tools"] if self.server.tools else ["completion"]
            self._json({"model_info": {"fake.context_length": 8192}, "capabilities": capabilities})
        elif self.path == "/api/chat":
            self._chat(body)
        else:
            self._json({"error": "not found"}, status=404)

    def _chat(self, body: dict[str, Any]) -> None:
        if not body.get("stream", True):
            self._json({"message": {"role": "assistant", "content": "".join(ANSWER_TOKENS)}, "done": True})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for token in ANSWER_TOKENS:
            self.wfile.write((json.dumps({"message": {"content": token}, "done": False}) + "\n").encode())
        self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())

    def _json(self, data: dict[str, Any], status: int = 200) -> None:
        payload = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, models: tuple[str, ...], tools: bool) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.models, self.tools = models, tools
        self.calls: list[tuple[str, str]] = []

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


@contextmanager
def fake_ollama(models: tuple[str, ...] = (), *, tools: bool = False) -> Iterator[_Server]:
    server = _Server(models, tools)
    thread = threading.Thread(target=server.serve_forever, name="fake-ollama", daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
