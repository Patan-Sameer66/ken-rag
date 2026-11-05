"""Query planning: identifier-shaped queries lean on keyword search, natural language on vectors."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ken.chunk.identifiers import IDENTIFIER, identifier_parts, search_text

IDENTIFIER_WEIGHTS = (0.4, 0.6)  # (vector, keyword) when the query names code
NATURAL_WEIGHTS = (0.65, 0.35)  # (vector, keyword) for plain-language questions
MAX_FTS_TERMS = 64

_CALL = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\(\)?")
_FTS_TOKEN = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class QueryPlan:
    text: str
    fts_text: str  # sanitized terms for the FTS engine (no operators, quotes or parentheses)
    identifiers: tuple[str, ...]  # identifier-shaped tokens in the query, as typed
    vector_weight: float
    fts_weight: float

    @property
    def is_identifier_query(self) -> bool:
        return bool(self.identifiers)


def plan_query(query: str) -> QueryPlan:
    identifiers = tuple(dict.fromkeys(_identifier_tokens(query)))
    vector_weight, fts_weight = IDENTIFIER_WEIGHTS if identifiers else NATURAL_WEIGHTS
    return QueryPlan(
        text=query,
        fts_text=fts_terms(query),
        identifiers=identifiers,
        vector_weight=vector_weight,
        fts_weight=fts_weight,
    )


def fts_terms(query: str) -> str:
    """Same expansion as indexing (`search_text`), reduced to bare terms the FTS parser can't misread."""
    terms = list(dict.fromkeys(_FTS_TOKEN.findall(search_text(query))))
    return " ".join(terms[:MAX_FTS_TERMS])


def _identifier_tokens(query: str) -> list[str]:
    found = [m.group(0).rstrip("()") for m in _CALL.finditer(query) if m.group(0).endswith(("(", "()"))]
    for match in IDENTIFIER.finditer(query):
        token = match.group(0)
        if "." in token or "::" in token or "_" in token.strip("_") or len(identifier_parts(token)) > 1:
            found.append(token)
    return found
