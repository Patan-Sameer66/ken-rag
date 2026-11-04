from __future__ import annotations

import hashlib
from pathlib import Path

from ken.ingest import read


def test_crlf_and_lone_cr_normalized() -> None:
    assert read.normalize("a\r\nb\rc\n") == "a\nb\nc\n"


def test_utf8_bom_stripped() -> None:
    assert read.decode(b"\xef\xbb\xbfhello") == "hello"


def test_latin1_fallback() -> None:
    text = "Le café du coin sert un très bon crème brûlée, à côté de l'hôtel. " * 4
    assert read.decode(text.encode("latin-1")) == text


def test_utf16_with_bom() -> None:
    assert read.decode("héllo wörld\n".encode("utf-16")) == "héllo wörld\n"


def test_hash_is_after_normalization() -> None:
    lf = read.normalize("x\ny\n")
    crlf = read.normalize("x\r\ny\r\n")
    assert read.content_hash(lf) == read.content_hash(crlf)
    assert read.content_hash(lf) == hashlib.sha256(b"x\ny\n").hexdigest()


def test_read_text_file(tmp_path: Path) -> None:
    p = tmp_path / "w.txt"
    p.write_bytes(b"one\r\ntwo\r\n")
    assert read.read_text(p) == "one\ntwo\n"


def test_long_path_prefix_on_windows() -> None:
    long = Path("C:/" + "d" * 300 + "/f.txt")
    assert read.os_path(long, platform="win32").startswith("\\\\?\\")
    assert read.os_path(Path("C:/short.txt"), platform="win32") == str(Path("C:/short.txt"))
    assert read.os_path(long, platform="linux") == str(long)


def test_long_unc_path_prefix() -> None:
    unc = "\\\\server\\share\\" + "d" * 300
    assert read.os_path(Path(unc), platform="win32").startswith("\\\\?\\UNC\\server")


def test_large_legacy_file_decodes_from_sample_quickly() -> None:
    import time

    text = "Le café du coin sert un très bon crème brûlée, à côté de l'hôtel.\n" * 15_000  # ~1 MB
    started = time.perf_counter()
    assert read.decode(text.encode("latin-1")) == text
    assert time.perf_counter() - started < 3.0
