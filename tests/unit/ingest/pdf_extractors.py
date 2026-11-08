"""Stand-in PDF extractors run inside the spawned parser child (module-level: pickled by reference)."""

from __future__ import annotations

import os
import sys
import time

LEAK = "PDF-CHILD-STDOUT-LEAK"


def slow(data: bytes, max_pages: int, max_chars: int) -> list[str]:
    time.sleep(60)  # a "hostile PDF" that never finishes
    return ["never"]


def crash(data: bytes, max_pages: int, max_chars: int) -> list[str]:
    os._exit(3)


def echo(value: str) -> str:
    return value


def noisy(data: bytes, max_pages: int, max_chars: int) -> list[str]:
    print(LEAK)
    sys.stdout.flush()
    os.write(1, LEAK.encode())
    os.write(2, LEAK.encode())
    return [f"stdout={sys.stdout.name}", f"limits={max_pages},{max_chars}"]
