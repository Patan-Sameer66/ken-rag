"""Thin Ollama HTTP client: one place that maps transport/HTTP failures to user-facing errors."""

from __future__ import annotations

import json
import ssl
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import httpx

from ken.config import OllamaSettings
from ken.errors import KenError, ModelNotPulled, OllamaNotRunning, OllamaRequestFailed
from ken.log import get_logger

_log = get_logger("ollama")

DEFAULT_RETRIES = 3
DEFAULT_BACKOFF_S = 0.5


class _Retryable(Exception):
    """Internal: transient failure worth another attempt."""


def safe_ssl_context() -> ssl.SSLContext:
    """Verified TLS context that ignores SSLKEYLOGFILE.

    `ssl.create_default_context()` (used by httpx) honours SSLKEYLOGFILE; some antivirus suites set it
    to a named pipe, which makes the bundled OpenSSL abort the process on Windows ("no OPENSSL_Applink").
    """
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # check_hostname + CERT_REQUIRED by default
    context.load_default_certs()
    return context


class OllamaClient:
    def __init__(
        self,
        host: str,
        timeout_s: float,
        *,
        transport: httpx.BaseTransport | None = None,
        retries: int = DEFAULT_RETRIES,
        backoff_s: float = DEFAULT_BACKOFF_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.host = host.rstrip("/")
        self._timeout_s = timeout_s
        self._retries = max(1, retries)
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._http = httpx.Client(
            trust_env=False,  # never route Ollama traffic (code, queries) through an env/registry proxy
            base_url=self.host, timeout=timeout_s, transport=transport, verify=safe_ssl_context()
        )

    @classmethod
    def from_settings(cls, settings: OllamaSettings, **kwargs: Any) -> OllamaClient:
        return cls(settings.host, settings.timeout_s, **kwargs)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OllamaClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- public API ---------------------------------------------------------------------------

    def version(self) -> str:
        return str(self._request("GET", "/api/version", None, model=None).get("version", ""))

    def is_running(self) -> bool:
        try:
            self.version()
        except KenError:
            return False
        return True

    def list_models(self) -> tuple[str, ...]:
        models = self._request("GET", "/api/tags", None, model=None).get("models", [])
        return tuple(str(m.get("name", "")) for m in models if isinstance(m, dict))

    def post(self, path: str, payload: Mapping[str, Any], *, model: str | None = None) -> dict[str, Any]:
        return self._request("POST", path, payload, model=model)

    def stream(self, path: str, payload: Mapping[str, Any], *, model: str | None = None) -> Iterator[dict]:
        """POST with streaming NDJSON response. Not retried: tokens may already have been consumed."""
        try:
            with self._http.stream("POST", path, json=dict(payload)) as response:
                if response.status_code >= 400:
                    response.read()
                    _raise_for_status(response, model)
                for line in response.iter_lines():
                    if line.strip():
                        yield _parse_event(line)
        except httpx.ConnectError as exc:
            raise self._not_running() from exc
        except httpx.TimeoutException as exc:
            raise OllamaRequestFailed(f"Ollama timed out after {self._timeout_s:.0f}s") from exc
        except httpx.TransportError as exc:
            raise OllamaRequestFailed(f"Connection to Ollama broke mid-stream: {exc}") from exc

    # -- internals ----------------------------------------------------------------------------

    def _request(
        self, method: str, path: str, payload: Mapping[str, Any] | None, *, model: str | None
    ) -> dict[str, Any]:
        last_error = ""
        for attempt in range(1, self._retries + 1):
            try:
                return self._attempt(method, path, payload, model)
            except _Retryable as exc:
                last_error = str(exc)
                _log.debug("ollama %s %s attempt %d failed: %s", method, path, attempt, exc)
                if attempt < self._retries:
                    self._sleep(self._backoff_s * 2 ** (attempt - 1))
        raise OllamaRequestFailed(f"Ollama request {path} failed after {self._retries} attempts: {last_error}")

    def _attempt(
        self, method: str, path: str, payload: Mapping[str, Any] | None, model: str | None
    ) -> dict[str, Any]:
        try:
            response = self._http.request(method, path, json=dict(payload) if payload is not None else None)
        except httpx.ConnectError as exc:
            raise self._not_running() from exc
        except httpx.TimeoutException as exc:
            raise _Retryable(f"timeout after {self._timeout_s:.0f}s") from exc
        except httpx.TransportError as exc:
            raise _Retryable(str(exc)) from exc
        if response.status_code >= 500:
            raise _Retryable(f"HTTP {response.status_code}: {_error_text(response)}")
        _raise_for_status(response, model)
        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaRequestFailed(f"Ollama returned invalid JSON for {path}") from exc
        if not isinstance(data, dict):
            raise OllamaRequestFailed(f"Ollama returned unexpected JSON for {path}")
        return data

    def _not_running(self) -> OllamaNotRunning:
        return OllamaNotRunning(f"Cannot reach Ollama at {self.host}.")


def _parse_event(line: str) -> dict[str, Any]:
    try:
        event = json.loads(line)
    except ValueError as exc:
        raise OllamaRequestFailed("Ollama sent a malformed stream event") from exc
    if not isinstance(event, dict):
        raise OllamaRequestFailed("Ollama sent an unexpected stream event")
    if "error" in event:
        raise OllamaRequestFailed(f"Ollama error: {event['error']}")
    return event


def _raise_for_status(response: httpx.Response, model: str | None) -> None:
    if response.status_code < 400:
        return
    text = _error_text(response)
    if response.status_code == 404 and "not found" in text.lower() and model:
        raise ModelNotPulled(model)
    if response.status_code >= 500:
        raise OllamaRequestFailed(f"Ollama server error (HTTP {response.status_code}): {text}")
    raise KenError(f"Ollama rejected the request (HTTP {response.status_code}): {text}")


def _error_text(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(data, dict) and "error" in data:
        return str(data["error"])
    return response.text[:200]
