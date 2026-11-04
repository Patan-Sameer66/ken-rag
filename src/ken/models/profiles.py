"""Embedder profiles: per-model prompt templates and input limits. No model logic lives elsewhere."""

from __future__ import annotations

import dataclasses
import hashlib
import sys
from collections.abc import Mapping
from functools import lru_cache
from importlib import resources
from types import MappingProxyType

from ken.errors import ConfigError
from ken.models.types import EmbedderProfile

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

TEXT_PLACEHOLDER = "{text}"


@lru_cache(maxsize=1)
def builtin_profiles() -> Mapping[str, EmbedderProfile]:
    text = resources.files("ken.models").joinpath("profiles.toml").read_text(encoding="utf-8")
    raw = tomllib.loads(text).get("embedders", {})
    try:
        profiles = {name: validate(EmbedderProfile(name=name, **spec)) for name, spec in raw.items()}
    except TypeError as exc:
        raise ConfigError(f"Invalid built-in embedder profile: {exc}") from exc
    return MappingProxyType(profiles)


def get_profile(model: str, overrides: Mapping[str, EmbedderProfile] | None = None) -> EmbedderProfile:
    """Resolve the profile for `model`: user overrides, then built-ins; exact name, then family.

    Unknown models get a generic profile (no prefixes, 2048 tokens) so any embedder works.
    """
    for source in (overrides or {}, builtin_profiles()):
        for key in _candidate_keys(model):
            if key in source:
                return validate(dataclasses.replace(source[key], name=model))
    return EmbedderProfile(name=model)


def profile_hash(profile: EmbedderProfile, backend: str = "ollama") -> str:
    """Identity of the vector space: backend + model + templates. Changing any invalidates vectors.

    `x` and `x:latest` are the same Ollama model, so they hash the same.
    """
    name = profile.name.strip().removesuffix(":latest")
    material = "\x1f".join((backend, name, profile.doc_template, profile.query_template))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def validate(profile: EmbedderProfile) -> EmbedderProfile:
    for field_name in ("query_template", "doc_template"):
        if TEXT_PLACEHOLDER not in getattr(profile, field_name):
            raise ConfigError(f"Embedder profile '{profile.name}': {field_name} must contain {{text}}")
    if profile.max_input_tokens <= 0:
        raise ConfigError(f"Embedder profile '{profile.name}': max_input_tokens must be > 0")
    return profile


def render(template: str, text: str) -> str:
    # str.replace, not str.format: chunk text routinely contains braces.
    return template.replace(TEXT_PLACEHOLDER, text)


def _candidate_keys(model: str) -> tuple[str, ...]:
    name = model.strip()
    without_latest = name.removesuffix(":latest")
    family = name.split(":", 1)[0]
    return tuple(dict.fromkeys((name, without_latest, family)))
