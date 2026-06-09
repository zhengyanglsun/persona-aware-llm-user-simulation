"""Tests for ``src.common.hashing``."""

from __future__ import annotations

from pathlib import Path

from src.common.hashing import (
    directory_manifest,
    sha256_bytes,
    sha256_directory,
    sha256_file,
    verify_directory_hash,
    write_directory_hash,
)


def test_sha256_bytes_known_value() -> None:
    assert sha256_bytes(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_bytes(b"hello") == (
        "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
    )


def test_sha256_file_roundtrip(tmp_path: Path) -> None:
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    assert sha256_file(f) == sha256_bytes(b"hello")


def test_directory_manifest_sorted_and_excludes(tmp_path: Path) -> None:
    (tmp_path / "b.txt").write_text("B")
    (tmp_path / "a.txt").write_text("A")
    (tmp_path / "sha256.txt").write_text("should-be-excluded")
    manifest = directory_manifest(tmp_path)
    lines = manifest.strip().splitlines()
    paths = [line.split("\t")[0] for line in lines]
    assert paths == ["a.txt", "b.txt"]  # sorted, sha256.txt excluded


def test_write_and_verify_directory_hash(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("hello")
    (tmp_path / "y.txt").write_text("world")
    out = write_directory_hash(tmp_path)
    assert out.exists()
    assert verify_directory_hash(tmp_path)

    # Tamper with a file and verify failure.
    (tmp_path / "x.txt").write_text("HELLO")
    assert not verify_directory_hash(tmp_path)


def test_sha256_directory_deterministic(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("hello")
    h1 = sha256_directory(tmp_path)
    h2 = sha256_directory(tmp_path)
    assert h1 == h2
