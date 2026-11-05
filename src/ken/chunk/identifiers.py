"""Identifier-aware text for full-text search. The same function runs on chunks and on queries.

FTS tokenizers split on punctuation (so `get_user_token` -> get/user/token) but not on case, so
`getUserToken` stays one opaque token. We append the split parts and the joined form of every
compound identifier, so `getUserToken`, `get_user_token` and "get user token" all meet.
"""

from __future__ import annotations

import re

IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[.:]{1,2}[A-Za-z_][A-Za-z0-9_]*)*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z0-9])|[A-Z]?[a-z0-9]+|[A-Z]+|[0-9]+")
MAX_EXPANSIONS = 2000  # bound per text; huge generated files should not explode the index


def identifier_parts(token: str) -> list[str]:
    """`HTTPServer.getUserToken_v2` -> ['http', 'server', 'get', 'user', 'token', 'v2']."""
    parts: list[str] = []
    for piece in re.split(r"[._:]+", token):
        parts.extend(match.lower() for match in _CAMEL.findall(piece))
    return [p for p in parts if p]


def is_compound(token: str) -> bool:
    return len(identifier_parts(token)) > 1


def expansions(text: str) -> list[str]:
    """Split parts + joined forms of compound identifiers in `text`, deduplicated, stable order.

    Dotted paths expand per segment (`self.userId` -> user, id, userid; never `selfuserid`): the
    tokenizer already splits on dots, and joined paths would only add noise terms.
    """
    seen: dict[str, None] = {}
    for match in IDENTIFIER.finditer(text):
        for segment in re.split(r"[.:]+", match.group(0)):
            parts = identifier_parts(segment)
            if len(parts) < 2:
                continue
            for word in (*parts, "".join(parts)):
                seen.setdefault(word, None)
        if len(seen) >= MAX_EXPANSIONS:
            break
    return list(seen)


def search_text(text: str) -> str:
    """Lowercased text plus identifier expansions: what the FTS index sees."""
    extra = expansions(text)
    lowered = text.lower()
    return f"{lowered}\n{' '.join(extra)}" if extra else lowered
