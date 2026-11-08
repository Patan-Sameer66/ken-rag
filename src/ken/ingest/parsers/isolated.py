"""Run a parser on untrusted bytes in a reusable child process, with a hard wall-clock timeout.

Spawn context everywhere (Windows has nothing else; fork + threads is unsafe), so jobs are
`(module-level function, picklable args)`. One child is reused across jobs (spawning costs ~0.5-1 s on
Windows); it is killed on timeout or crash and replaced on the next job, and recycled after
MAX_JOBS_PER_CHILD jobs so a leaky parser cannot grow forever. Jobs are serialized by a lock.

The child never writes to the parent's stdout (the MCP protocol channel in `ken mcp`): fds 1/2 and
sys.stdout/sys.stderr point at os.devnull before any job runs.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import sys
import threading
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

from ken.errors import KenError

MAX_JOBS_PER_CHILD = 50
_STOP_GRACE_S = 2.0
_SPAWN = multiprocessing.get_context("spawn")

Reply = tuple[str, Any]  # ("ok", value) | ("ken_error", message) | ("error", "Type: message")


class WorkerTimeout(Exception):
    """The job did not finish in time; the child was killed."""


class WorkerDied(Exception):
    """The child exited mid-job (crash, out of memory, killed from outside) or could not start."""


class _Child:
    def __init__(self) -> None:
        self.conn, theirs = _SPAWN.Pipe(duplex=True)
        self.process = _SPAWN.Process(target=_serve, args=(theirs,), daemon=True, name="ken-parser")
        try:
            self.process.start()
        finally:
            theirs.close()
        self.jobs = 0

    def kill(self) -> None:
        self.conn.close()
        if self.process.is_alive():
            self.process.kill()
        self.process.join(_STOP_GRACE_S)

    def stop(self) -> None:
        self.conn.close()  # EOF: the child's loop returns
        self.process.join(_STOP_GRACE_S)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(_STOP_GRACE_S)


class IsolatedRunner:
    def __init__(self, max_jobs: int = MAX_JOBS_PER_CHILD) -> None:
        self._max_jobs = max_jobs
        self._lock = threading.Lock()
        self._child: _Child | None = None

    def run(self, fn: Callable[..., Any], args: tuple[Any, ...], timeout_s: float) -> Reply:
        """`fn(*args)` in the child. Raises WorkerTimeout / WorkerDied; never leaves a stuck child."""
        with self._lock:
            child, self._child = self._child, None  # handed back only after a clean reply
            try:
                child = child or _Child()
                child.conn.send((fn, args))
                if not child.conn.poll(timeout_s):
                    raise WorkerTimeout
                reply: Reply = child.conn.recv()
            except (EOFError, OSError) as exc:
                if child is not None:
                    child.kill()
                raise WorkerDied(type(exc).__name__) from exc
            except BaseException:  # timeout, unpicklable job, Ctrl-C: never keep a child in an unknown state
                if child is not None:
                    child.kill()
                raise
            child.jobs += 1
            if child.jobs < self._max_jobs:
                self._child = child
            else:
                child.stop()
            return reply

    def child_pid(self) -> int | None:
        with self._lock:
            return self._child.process.pid if self._child is not None else None

    def close(self) -> None:
        with self._lock:
            if self._child is not None:
                self._child.stop()
            self._child = None


def _serve(conn: Connection) -> None:
    """Child main loop: one reply per job until the parent closes the pipe."""
    _silence_stdio()
    while True:
        try:
            fn, args = conn.recv()
        except (EOFError, OSError):
            return
        try:
            reply: Reply = ("ok", fn(*args))
        except KenError as exc:
            reply = ("ken_error", exc.message)
        except Exception as exc:  # parsers raise many types on malformed input; the parent decides
            reply = ("error", f"{type(exc).__name__}: {exc}"[:500])
        try:
            conn.send(reply)
        except (OSError, ValueError):
            return


def _silence_stdio() -> None:
    devnull = os.open(os.devnull, os.O_WRONLY)
    for fd in (1, 2):
        with contextlib.suppress(OSError):  # no such fd (e.g. pythonw): nothing to protect
            os.dup2(devnull, fd)
    os.close(devnull)
    sys.stdout = sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - lives for the child
