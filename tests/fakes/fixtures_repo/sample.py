"""Sample config-loading module used as a golden fixture for code chunking tests."""
from __future__ import annotations

import json

DEFAULT_CONFIG_PATH = "config.json"


def parse_config(raw: str) -> dict:
    """Parse a JSON config string into a dict."""
    return json.loads(raw)


class ConfigLoader:
    """Loads and saves configuration from disk."""

    def __init__(self, path: str = DEFAULT_CONFIG_PATH) -> None:
        self.path = path

    def load(self) -> dict:
        """Read the config file and parse it."""
        with open(self.path, encoding="utf-8") as f:
            return parse_config(f.read())

    def save(self, data: dict) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f)
