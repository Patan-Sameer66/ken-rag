"""User-facing errors. Every error carries a `fix` telling the user what to do next."""

from __future__ import annotations


class KenError(Exception):
    """Base class for all expected ken failures."""

    default_fix = ""

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fix = fix if fix is not None else self.default_fix

    def __str__(self) -> str:
        return f"{self.message}\n  → {self.fix}" if self.fix else self.message


class ConfigError(KenError):
    default_fix = "Check your ken config files (global config and .ken/config.toml)."


class OllamaNotRunning(KenError):
    default_fix = "Start Ollama with `ollama serve` (install: https://ollama.com/download)."


class OllamaRequestFailed(KenError):
    default_fix = "Check `ollama serve` output; for timeouts raise [ollama].timeout_s or use a smaller model."


class ModelNotPulled(KenError):
    def __init__(self, model: str, fix: str | None = None) -> None:
        super().__init__(f"Model '{model}' is not available locally.", fix or f"Run `ollama pull {model}`.")
        self.model = model


class NoIndex(KenError):
    default_fix = "Run `ken add .` in your project to build an index."


class EmbedderMismatch(KenError):
    def __init__(self, indexed_with: str, requested: str) -> None:
        super().__init__(
            f"Index was built with embedder '{indexed_with}', but '{requested}' is configured.",
            "Run `ken reindex` to rebuild with the new embedder.",
        )
        self.indexed_with = indexed_with
        self.requested = requested


class SchemaMismatch(KenError):
    default_fix = "This index was made by a different ken version. Run `ken reindex`."


class IndexLocked(KenError):
    default_fix = "Another ken process is writing the index. Wait for it to finish and retry."


class ParseError(KenError):
    default_fix = "The file will be indexed with line-window chunking instead."
