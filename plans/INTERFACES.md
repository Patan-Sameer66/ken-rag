# ken-rag — Interface contracts

> Cross-phase contracts. Changing one = plan mutation (record in PROGRESS "Change log"). All dataclasses `frozen=True`.

## Settings (`ken/config.py`, created complete in P0)
```python
@dataclass(frozen=True)
class OllamaSettings:  host: str; timeout_s: float; keep_alive: str
@dataclass(frozen=True)
class EmbedSettings:   model: str; backend: Literal["ollama", "onnx"]; batch_size: int; concurrency: int
@dataclass(frozen=True)
class LLMSettings:     model: str; num_ctx: int; min_num_ctx: int; answer_reserve_tokens: int
@dataclass(frozen=True)
class ChunkSettings:   strategy: Literal["treesitter", "window"]; use_headers: bool; max_tokens: int; prose_overlap: float
@dataclass(frozen=True)
class SearchSettings:  k: int; candidates: int; rrf_k: int; rerank: bool; rerank_model: str
@dataclass(frozen=True)
class MCPSettings:     snippet_max_lines: int; snippet_max_chars: int; auto_refresh: bool; auto_refresh_max_files: int
@dataclass(frozen=True)
class IngestSettings:  max_file_bytes: int; extra_deny: tuple[str, ...]
@dataclass(frozen=True)
class Settings:
    ollama: OllamaSettings; embed: EmbedSettings; llm: LLMSettings; chunk: ChunkSettings
    search: SearchSettings; mcp: MCPSettings; ingest: IngestSettings
    tiers: tuple[Tier, ...]; embedder_profiles: Mapping[str, EmbedderProfile]
    debug: bool; debug_queries: bool
def load_settings(project_root: Path | None) -> Settings
```

## Errors (`ken/errors.py`, P0) — each has `.fix: str`
`KenError` ← `OllamaNotRunning`, `OllamaRequestFailed`, `ModelNotPulled(model, fix=None)`, `NoIndex`, `EmbedderMismatch`, `SchemaMismatch`, `IndexLocked`, `ConfigError`, `ParseError`

## Models (P1)
```python
@dataclass(frozen=True)
class EmbedderProfile: name: str; query_template: str; doc_template: str; max_input_tokens: int
class Embedder(Protocol):            # ken.models.embedder
    profile: EmbedderProfile          # impls also expose `backend: str` ("ollama" | "onnx") and close()
    def dim(self) -> int: ...
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
def create_embedder(settings, client=None) -> Embedder
def get_profile(model, overrides) -> EmbedderProfile        # ken.models.profiles
def profile_hash(profile, backend="ollama") -> str           # vector-space identity; x == x:latest
class CachedEmbedder(inner: Embedder, cache: EmbeddingCache)  # ken.models.cache; queries never cached
@dataclass(frozen=True)
class ModelInfo: name: str; context_length: int; supports_tools: bool
class LLMBackend(Protocol):          # ken.models.llm (Message, ToolSpec, ToolCall, ToolTurn, GenOptions)
    def info(self) -> ModelInfo: ...
    def num_ctx(self) -> int: ...     # min(model, [llm].num_ctx), floored at [llm].min_num_ctx
    def stream(self, messages: Sequence[Message], options: GenOptions | None = None) -> Iterator[str]: ...
    def chat_with_tools(self, messages, tools, options=None) -> ToolTurn: ...
def create_llm(settings, client=None, hardware=None) -> OllamaLLM
def resolve_llm_model(settings, hardware=None) -> str        # ken.setup.hardware
@dataclass(frozen=True)
class HardwareInfo: ram_gb: float; vram_gb: float | None; apple_silicon: bool
```

## Ingest (P2)
```python
@dataclass(frozen=True)
class SourceFile:
    rel_path: str            # POSIX, relative to root
    abs_path: Path; language: str | None; kind: Literal["code", "prose", "pdf", "notebook"]
    text: str                # normalized LF
    content_hash: str; mtime: float
    pages: tuple[tuple[int, int, int], ...] | None   # (page_no, char_start, char_end)
    cells: tuple[tuple[int, int, int], ...] | None   # (cell_no, line_start, line_end)
def walk(root: Path, settings: Settings) -> Iterator[SourceFile]
```
Notebook `text`: each non-empty cell is preceded by a marker line `# %% [markdown]` or `# %% [code]` (at `line_start - 1`); outputs are dropped. pdf `text`: pages joined by `"\n\n"`, `char_end` exclusive. `walk` takes an optional `on_skip(rel_path, reason)` callback.

## Chunk (P3a/P3b)  — `ken.chunk.types`, entry point `ken.chunk.assemble.chunk_file`
```python
@dataclass(frozen=True)
class Chunk:
    chunk_id: str            # sha256(rel_path  chunk_hash  occurrence)[:32] — position-independent
    rel_path: str; language: str | None; chunk_index: int   # chunk_index = ordering only
    text: str                # raw, shown to users
    embed_text: str          # header + text (what gets embedded); == text when [chunk].use_headers = false
    search_text: str         # lowercased text + identifier expansions (+ symbol, parent, path); FTS column
    chunk_hash: str          # sha256(embed_text) — embedding-cache key
    line_start: int; line_end: int                     # 1-based inclusive
    page_start: int | None; page_end: int | None; cell: int | None
    symbol_name: str | None  # merged tiny siblings: "a, b, c" (max 3) — split on ", " for find_symbol
    symbol_type: Literal["function","method","class","module","doc"] | None
    parent_symbol: str | None; is_fallback: bool
    symbols: str             # encode_symbols(((qualified, start, end), ...)) — all defs inside (schema v2)
@dataclass(frozen=True)
class ChunkedFile: chunks: tuple[Chunk, ...]; warnings: tuple[str, ...]; used_fallback: bool
def chunk_file(f: SourceFile, settings: Settings, profile: EmbedderProfile) -> ChunkedFile
def search_text(text: str) -> str          # ken.chunk.identifiers — SAME function for queries (P5)
```
Identical chunks in one file are all kept (distinct `chunk_id` via occurrence). Secret-bearing spans are dropped; `warnings` name file:line + kind only.

## Store (P4a/P4b)  — `ken.store.{db,indexer,meta,status}`
LanceDB table `chunks` at `.ken/<meta.active_index>/`: all `Chunk` fields + `vector: fixed_size_list<float32>[meta.dim]` (nullable until embedded). FTS index on `search_text`.
```python
def write_lock(root, timeout_s=5.0)                 # ctx manager, `.ken/write.lock`, raises IndexLocked
class Index:                                        # readers only open; only create() makes the table
    @classmethod
    def open(cls, root, settings, *, check_embedder=True) -> Index   # NoIndex / SchemaMismatch / EmbedderMismatch
    @classmethod
    def create(cls, root, settings, dim, backend) -> Index           # under write_lock; overwrites stale table
    meta: Meta; root: Path; table (LanceTable; SchemaMismatch if missing)
    def files(self) -> dict[str, FileEntry]; def save_files(...)
    def count(self, where=None) -> int; def indexed_paths(self) -> set[str]
    def add_chunks(self, chunks, vectors); def delete_files(self, rel_paths); def refresh(self)
    def update_meta(self, **changes)                # re-reads meta.json first
def add_folder(root, settings, embedder, *, progress=None, before_index=None) -> tuple[Index, AddReport]
def compute_status(index, settings) -> StatusReport
def sql_string(value) -> str                        # always use for filters on paths/names
# Meta.reindex_required: bool = False  (P10: set by `ken model embedder`, cleared by reindex)
```
P5 adds search helpers on top of `Index.table` (vector / fts / find_symbol / read_lines) in `ken.search`.

## Search (P5)  — `ken.search.{types,query,hybrid,symbols}`
```python
@dataclass(frozen=True)
class SearchFilters: lang: str | None = None; path_glob: str | None = None; symbol_type: str | None = None
@dataclass(frozen=True)
class Explain: vector_rank: int | None; fts_rank: int | None; fused: float; boosts: tuple[str, ...]
@dataclass(frozen=True)
class SearchResult:
    rel_path; line_start; line_end; page; cell; symbol_name; symbol_type; parent_symbol; language
    score: float; snippet: str; truncated: bool; explain: Explain | None; page_end: int | None
    location -> "path:12-40" | "doc.pdf p.3" | "nb.ipynb cell 4 (lines a-b)";  symbol -> "Parent.name"
@dataclass(frozen=True)
class SearchResponse: query; results: tuple[SearchResult, ...]; degraded: bool; stale_files: int; notes: tuple[str, ...]; reranked: bool
    def to_json(self) -> dict          # `ken search --json` / MCP structured content
def search(index, embedder | None, query, k=5, filters=None, explain=False, rerank=None, *,
           config: SearchSettings | None = None, snippet_lines=40, snippet_chars=1500,
           mode="hybrid", reranker: Reranker | None = None) -> SearchResponse
def find_symbol(index, name, symbol_type=None, *, limit=20, snippet_lines=40, snippet_chars=1500) -> list[SearchResult]
```
Vector side: cosine over rows with vectors; FTS side on `fts_terms(query)` (sanitized `search_text`). Weighted RRF (identifier queries 0.4/0.6, natural 0.65/0.35), exact-symbol boost from the `symbols` column, path glob post-filter, overlap dedupe. Embedder down -> `degraded=True`, keyword results. `find_symbol` returns the matched definition's own lines (method inside a whole-class chunk).

`rerank` (default `config.rerank`) reorders the top `RERANK_TOP`=30 deduped candidates with a cross-encoder (`ken.search.rerank`: `Reranker.score(query, docs) -> list[float]`, `FastembedReranker`, `get_reranker(model)`, `download_reranker`). Failure -> fused order + note, `reranked=False`. Reranked head scores = 1 + sigmoid(logit) (always above RRF tail scores < 1).

## Answer context (P8)  — `ken.answer.{context,repomap}`
```python
@dataclass(frozen=True)
class ContextPiece: rel_path; location; line_start; line_end; symbol; language; body: str; outline: str = ""
@dataclass(frozen=True)
class ContextBlock: piece; body; text; truncated: bool; with_outline: bool
@dataclass(frozen=True)
class ContextPack: blocks; budget: int; dropped: int;  render() -> str;  tokens -> int
def context_budget(num_ctx, answer_reserve, overhead_tokens) -> int
def count_tokens(text) -> int                         # conservative (code) estimate used for all budgets
def pack(pieces, budget) -> ContextPack               # count_tokens(render()) <= budget, rank order kept
def build_context(index, results: Sequence[SearchResult], budget) -> ContextPack   # small-to-big
def build_repo_map(index, budget) -> str              # tree + top-level symbols, degrades to fit
```
Blocks are numbered `### [n] location · symbol` — P9 citations refer to these numbers.

## Ask (P9)  — `ken.answer.{prompt,oneshot,agent,tools,citations}`
```python
def prepare(index, embedder, llm, settings, question, *, with_map=True) -> Prepared   # messages, sources, notes, num_ctx
def stream_answer(llm, prepared, settings) -> Iterator[str]
def run_agent(index, embedder, llm, settings, question, *, with_map=True, on_step=None) -> AgentOutcome
    # AgentOutcome: answer | None, final_messages | None (stream these), sources, steps, capped, num_ctx
@dataclass(frozen=True) class Source: number; location; symbol; body
def check(answer, sources) -> CitationReport        # cited, invalid, unverified, uncited
```
P11 `ken chat` reuses these (repo map only on the first question: `with_map=False` afterwards).
