"""LanceDB row schema for chunks. The vector width comes from the embedder probe, never a constant."""

from __future__ import annotations

from collections.abc import Sequence

import pyarrow as pa

from ken.chunk.types import Chunk

SCHEMA_VERSION = 2  # v2: `symbols` column (contained definitions with line ranges)
TABLE_NAME = "chunks"


def chunk_schema(dim: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("chunk_id", pa.string(), nullable=False),
            pa.field("rel_path", pa.string(), nullable=False),
            pa.field("language", pa.string()),
            pa.field("chunk_index", pa.int32(), nullable=False),
            pa.field("text", pa.string(), nullable=False),
            pa.field("embed_text", pa.string(), nullable=False),
            pa.field("search_text", pa.string(), nullable=False),
            pa.field("chunk_hash", pa.string(), nullable=False),
            pa.field("line_start", pa.int32(), nullable=False),
            pa.field("line_end", pa.int32(), nullable=False),
            pa.field("page_start", pa.int32()),
            pa.field("page_end", pa.int32()),
            pa.field("cell", pa.int32()),
            pa.field("symbol_name", pa.string()),
            pa.field("symbol_type", pa.string()),
            pa.field("parent_symbol", pa.string()),
            pa.field("is_fallback", pa.bool_(), nullable=False),
            pa.field("symbols", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), dim)),  # null until embedded (P4b progressive)
        ]
    )


def chunk_rows(chunks: Sequence[Chunk], vectors: Sequence[Sequence[float] | None], schema: pa.Schema) -> pa.Table:
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    columns: dict[str, list] = {name: [] for name in schema.names}
    for chunk, vector in zip(chunks, vectors, strict=True):
        for name in schema.names:
            value = (list(vector) if vector is not None else None) if name == "vector" else getattr(chunk, name)
            columns[name].append(value)
    return pa.Table.from_pydict(columns, schema=schema)
