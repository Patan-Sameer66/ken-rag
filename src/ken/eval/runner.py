"""Run a dataset across configs (embedder x retrieval mode x chunking x headers) plus the grep baseline."""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ken import __version__
from ken.config import Settings
from ken.errors import KenError
from ken.eval.baselines import grep_ranking
from ken.eval.dataset import Dataset, Question
from ken.eval.metrics import Hit, Scores, file_ranking, first_hit_rank, median_ms, score
from ken.ingest.git import _SAFE_CONFIG, _git_env
from ken.models.cache import CachedEmbedder, EmbeddingCache
from ken.models.embedder import Embedder, create_embedder
from ken.models.types import EmbedderProfile
from ken.paths import global_cache_dir, ken_dir
from ken.search.hybrid import search
from ken.setup.hardware import detect_hardware
from ken.store.indexer import add_folder
from ken.sysexec import find_executable

MODES = ("hybrid", "vector", "fts", "grep")
TOP_K = 10
GIT_TIMEOUT_S = 600
EmbedderFactory = Callable[[Settings], Embedder]
ProgressFn = Callable[[str], None]


@dataclass(frozen=True)
class EvalConfig:
    embedder: str
    mode: str
    chunking: str = "treesitter"
    headers: bool = True
    rerank: bool = False  # cross-encoder over the top hybrid candidates (P8)

    @property
    def label(self) -> str:
        if self.mode == "grep":
            return "ripgrep baseline"
        if self.mode == "fts":
            return f"keyword only · {self.chunking}"
        suffix = ("" if self.headers else " · no headers") + (" · rerank" if self.rerank else "")
        return f"{self.mode} · {self.embedder} · {self.chunking}{suffix}"


@dataclass(frozen=True)
class ConfigResult:
    config: EvalConfig
    file_scores: Scores
    symbol_scores: Scores | None
    by_type: dict[str, Scores]
    median_query_ms: float
    build_seconds: float | None
    index_mb: float | None
    misses: tuple[str, ...]  # question ids with no file hit in the top 10


@dataclass(frozen=True)
class EvalRun:
    dataset: str
    commit: str | None
    ken_version: str
    hardware: str
    questions: int
    results: tuple[ConfigResult, ...] = field(default_factory=tuple)


def run_eval(
    dataset: Dataset,
    settings: Settings,
    configs: Sequence[EvalConfig],
    *,
    embedder_factory: EmbedderFactory = create_embedder,
    cache_dir: Path | None = None,
    progress: ProgressFn | None = None,
) -> EvalRun:
    say = progress or (lambda message: None)
    base = cache_dir or global_cache_dir() / "eval"
    work = _working_copy(prepare_repo(dataset, base, say), base / "work" / dataset.name)
    hw = detect_hardware()
    results = []
    with EmbeddingCache(base / "embeddings.sqlite") as cache:
        for config in configs:
            say(f"running {config.label}")
            run = _run_grep if config.mode == "grep" else _run_ken
            results.append(run(config, dataset, work, settings, embedder_factory, cache))
    return EvalRun(
        dataset=dataset.name,
        commit=dataset.commit,
        ken_version=__version__,
        hardware=f"{hw.ram_gb} GB RAM, GPU {hw.vram_gb or 0} GB{', Apple Silicon' if hw.apple_silicon else ''}",
        questions=len(dataset.questions),
        results=tuple(results),
    )


def prepare_repo(dataset: Dataset, base: Path, say: ProgressFn) -> Path:
    """Local `repo_path`, or a shallow clone of `repo_url` at the pinned commit (cached)."""
    if dataset.repo_path is not None:
        if not dataset.repo_path.is_dir():
            raise KenError(f"Eval repo_path {dataset.repo_path} does not exist.")
        return dataset.repo_path
    if not (dataset.repo_url and dataset.commit):
        raise KenError(f"Eval dataset {dataset.name} needs `repo_path`, or `repo_url` + `commit`.")
    target = base / "repos" / f"{dataset.name}-{dataset.commit[:12]}"
    if (target / ".git").is_dir() and _git(target, "rev-parse", "HEAD").startswith(dataset.commit):
        return target
    say(f"cloning {dataset.repo_url} @ {dataset.commit[:12]}")
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    _git(target, "init", "-q")
    _git(target, "remote", "add", "origin", dataset.repo_url)
    _git(target, "fetch", "-q", "--depth", "1", "origin", dataset.commit)
    _git(target, "checkout", "-q", "--detach", "FETCH_HEAD")
    return target


def _run_ken(
    config: EvalConfig,
    dataset: Dataset,
    work: Path,
    settings: Settings,
    factory: EmbedderFactory,
    cache: EmbeddingCache,
) -> ConfigResult:
    tuned = dataclasses.replace(
        settings,
        embed=dataclasses.replace(settings.embed, model=config.embedder),
        chunk=dataclasses.replace(settings.chunk, strategy=config.chunking, use_headers=config.headers),
    )
    shutil.rmtree(ken_dir(work), ignore_errors=True)  # every config builds its own index from scratch
    inner = _KeywordOnly() if config.mode == "fts" else factory(tuned)  # fts needs no model at all
    embedder = CachedEmbedder(inner, cache)
    try:
        started = time.perf_counter()
        index, report = add_folder(work, tuned, embedder)
        build = time.perf_counter() - started
        if report.pending and config.mode != "fts":  # never score keyword-only results as vector numbers
            raise KenError(
                f"{config.label}: {report.pending} chunks were not embedded ({report.embedding_error}).",
                "Raise [ollama].timeout_s or lower [embed].batch_size, then rerun the eval.",
            )
        query_embedder = None if config.mode == "fts" else embedder
        rankings, timings = {}, []
        for question in dataset.questions:
            t0 = time.perf_counter()
            response = search(
                index,
                query_embedder,
                question.text,
                k=TOP_K,
                rerank=config.rerank,
                mode=config.mode,
                config=tuned.search,
            )
            timings.append(time.perf_counter() - t0)
            if config.rerank and not response.reranked:  # never report fused results as a rerank row
                raise KenError(
                    f"Reranking did not run for '{config.label}': {'; '.join(response.notes) or 'unknown'}",
                    "Install `ken-rag[onnx]` and run `ken model pull --onnx <[search].rerank_model>`.",
                )
            rankings[question.id] = [(r.rel_path, r.symbol) for r in response.results]
    finally:
        getattr(inner, "close", lambda: None)()
    size = _dir_mb(index.directory)
    return _summarise(config, dataset.questions, rankings, timings, build, size, symbol_level=True)


def _run_grep(
    config: EvalConfig, dataset: Dataset, work: Path, settings: Settings, _f: EmbedderFactory, _c: EmbeddingCache
) -> ConfigResult:
    rankings, timings = {}, []
    for question in dataset.questions:
        t0 = time.perf_counter()
        rankings[question.id] = grep_ranking(work, settings, question.text, TOP_K)
        timings.append(time.perf_counter() - t0)
    return _summarise(config, dataset.questions, rankings, timings, None, None, symbol_level=False)


def _summarise(
    config: EvalConfig,
    questions: Sequence[Question],
    rankings: dict[str, list[Hit]],
    timings: list[float],
    build: float | None,
    size: float | None,
    *,
    symbol_level: bool,
) -> ConfigResult:
    file_ranks = {q.id: first_hit_rank(file_ranking(rankings[q.id]), q, symbol_level=False) for q in questions}
    by_type: dict[str, Scores] = {}
    for kind in sorted({q.type for q in questions}):
        by_type[kind] = score([file_ranks[q.id] for q in questions if q.type == kind])
    symbol = score([first_hit_rank(rankings[q.id], q, symbol_level=True) for q in questions]) if symbol_level else None
    return ConfigResult(
        config=config,
        file_scores=score(list(file_ranks.values())),
        symbol_scores=symbol,
        by_type=by_type,
        median_query_ms=median_ms(timings),
        build_seconds=round(build, 2) if build is not None else None,
        index_mb=size,
        misses=tuple(qid for qid, rank in file_ranks.items() if rank is None),
    )


class _KeywordOnly:
    """Stand-in embedder for keyword-only configs: 1-dim zero vectors, so evals run without Ollama."""

    backend = "none"

    def __init__(self) -> None:
        self.profile = EmbedderProfile(name="keyword-only")

    def dim(self) -> int:
        return 1

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.0]


def _working_copy(source: Path, target: Path) -> Path:
    """Index a copy, never the user's checkout (eval must not write `.ken/` into their repo)."""
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git", ".ken"), symlinks=True)
    return target


def _git(cwd: Path, *args: str) -> str:
    git = find_executable("git")
    if git is None:
        raise KenError("The eval needs git to fetch the dataset repo.", "Install git or use `repo_path:`.")
    try:
        done = subprocess.run(
            [git, *_SAFE_CONFIG, *args],
            cwd=cwd,
            env=_git_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise KenError(f"git {' '.join(args)} failed: {exc}") from exc
    if done.returncode != 0:
        raise KenError(f"git {' '.join(args)} failed: {done.stderr.strip()[:300]}")
    return done.stdout.strip()


def _dir_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / 1_000_000, 2)
