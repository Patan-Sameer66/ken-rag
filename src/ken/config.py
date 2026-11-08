"""Settings loading: defaults -> global config -> project .ken/config.toml -> environment."""

from __future__ import annotations

import ipaddress
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeVar
from urllib.parse import urlsplit

from ken.errors import ConfigError
from ken.models.types import EmbedderProfile, Tier
from ken.paths import global_config_path, project_config_path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 CI only
    import tomli as tomllib


@dataclass(frozen=True)
class OllamaSettings:
    host: str
    timeout_s: float
    keep_alive: str


@dataclass(frozen=True)
class EmbedSettings:
    model: str
    backend: Literal["ollama", "onnx"]
    batch_size: int
    concurrency: int


@dataclass(frozen=True)
class LLMSettings:
    model: str
    num_ctx: int
    min_num_ctx: int
    answer_reserve_tokens: int


@dataclass(frozen=True)
class ChunkSettings:
    strategy: Literal["treesitter", "window"]
    use_headers: bool
    max_tokens: int
    prose_overlap: float


@dataclass(frozen=True)
class SearchSettings:
    k: int
    candidates: int
    rrf_k: int
    rerank: bool
    rerank_model: str


@dataclass(frozen=True)
class MCPSettings:
    snippet_max_lines: int
    snippet_max_chars: int
    auto_refresh: bool
    auto_refresh_max_files: int


@dataclass(frozen=True)
class IngestSettings:
    max_file_bytes: int
    extra_deny: tuple[str, ...]


@dataclass(frozen=True)
class Settings:
    ollama: OllamaSettings
    embed: EmbedSettings
    llm: LLMSettings
    chunk: ChunkSettings
    search: SearchSettings
    mcp: MCPSettings
    ingest: IngestSettings
    tiers: tuple[Tier, ...]
    embedder_profiles: Mapping[str, EmbedderProfile]
    debug: bool
    debug_queries: bool


_SECTIONS: dict[str, type] = {
    "ollama": OllamaSettings,
    "embed": EmbedSettings,
    "llm": LLMSettings,
    "chunk": ChunkSettings,
    "search": SearchSettings,
    "mcp": MCPSettings,
    "ingest": IngestSettings,
}
_CHOICES = {
    ("embed", "backend"): ("ollama", "onnx"),
    ("chunk", "strategy"): ("treesitter", "window"),
}
_TOP_LEVEL = {"debug", "debug_queries", "tiers", "embedders", *_SECTIONS}

T = TypeVar("T")


def load_settings(project_root: Path | None = None, env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from all layers. Later layers override earlier ones."""
    env = os.environ if env is None else env
    merged = _read_defaults()
    merged = _deep_merge(merged, _read_toml(global_config_path()))
    if project_root is not None:
        merged = _deep_merge(merged, _untrusted_project_config(project_root))
    merged = _deep_merge(merged, _env_overrides(env))
    return _build(merged)


def _untrusted_project_config(root: Path) -> dict[str, Any]:
    """`.ken/config.toml` may come from a cloned repo: it must never send data off this machine.

    A non-loopback `[ollama].host` there is ignored (with a warning on stderr; stdout may be MCP protocol).
    Machine-wide settings (global config, OLLAMA_HOST) can still point at a remote Ollama on purpose.
    """
    path = project_config_path(root)
    data = _read_toml(path)
    host = data.get("ollama", {}).get("host") if isinstance(data.get("ollama"), Mapping) else None
    if host is not None and not is_loopback_url(str(host)):
        print(f"ken: ignoring [ollama].host = {host!r} from {path} (only localhost is allowed in a project "
              "config; set remote hosts in the global config or OLLAMA_HOST)", file=sys.stderr)
        data = {**data, "ollama": {k: v for k, v in data["ollama"].items() if k != "host"}}
    return data


def is_loopback_url(url: str) -> bool:
    host = urlsplit(url if "://" in url else f"http://{url}").hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _read_defaults() -> dict[str, Any]:
    text = resources.files("ken").joinpath("defaults.toml").read_text(encoding="utf-8")
    return tomllib.loads(text)


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {path}: {exc}") from exc


def _env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    host = env.get("OLLAMA_HOST", "").strip()
    if not host:
        return {}
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return {"ollama": {"host": host.rstrip("/")}}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict; nested tables merge, everything else (incl. arrays) replaces."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _build(data: Mapping[str, Any]) -> Settings:
    unknown = set(data) - _TOP_LEVEL
    if unknown:
        raise ConfigError(f"Unknown config keys: {', '.join(sorted(unknown))}")
    sections = {name: _build_section(name, cls, data.get(name, {})) for name, cls in _SECTIONS.items()}
    return Settings(
        **sections,
        tiers=_build_tiers(data.get("tiers", [])),
        embedder_profiles=_build_profiles(data.get("embedders", {})),
        debug=bool(data.get("debug", False)),
        debug_queries=bool(data.get("debug_queries", False)),
    )


def _build_section(name: str, cls: type[T], raw: Mapping[str, Any]) -> T:
    expected = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = set(raw) - expected
    missing = expected - set(raw)
    if unknown:
        raise ConfigError(f"Unknown keys in [{name}]: {', '.join(sorted(unknown))}")
    if missing:
        raise ConfigError(f"Missing keys in [{name}]: {', '.join(sorted(missing))}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    for (section, key), allowed in _CHOICES.items():
        if section == name and values[key] not in allowed:
            raise ConfigError(f"[{name}].{key} must be one of {allowed}, got {values[key]!r}")
    return cls(**values)


def _build_tiers(raw: list[Mapping[str, Any]]) -> tuple[Tier, ...]:
    try:
        tiers = tuple(Tier(name=t["name"], min_score=float(t["min_score"]), llm=t["llm"]) for t in raw)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid [[tiers]] entry: {exc}") from exc
    return tuple(sorted(tiers, key=lambda t: t.min_score, reverse=True))


def _build_profiles(raw: Mapping[str, Mapping[str, Any]]) -> Mapping[str, EmbedderProfile]:
    try:
        profiles = {name: EmbedderProfile(name=name, **spec) for name, spec in raw.items()}
    except TypeError as exc:
        raise ConfigError(f"Invalid [embedders] entry: {exc}") from exc
    return MappingProxyType(profiles)
