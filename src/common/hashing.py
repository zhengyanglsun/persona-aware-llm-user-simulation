"""SHA-256 hashing of files and directories.

The per-run `sha256.txt` is produced by walking the directory in sorted path
order, hashing each file's bytes, concatenating ``path\\tsha256\\n`` lines, and
SHA-256-hashing the resulting manifest. The file ``sha256.txt`` itself is
excluded from the walk.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

_DEFAULT_EXCLUDES: frozenset[str] = frozenset({"sha256.txt"})
_BUF_SIZE = 1 << 20  # 1 MiB


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of *data*."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of the file at *path*."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_BUF_SIZE):
            h.update(chunk)
    return h.hexdigest()


def _iter_files(root: Path, exclude_filenames: frozenset[str]) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name in exclude_filenames:
            continue
        yield p


def directory_manifest(
    root: Path, exclude_filenames: Iterable[str] = _DEFAULT_EXCLUDES
) -> str:
    """Build the ``path\\tsha256\\n`` manifest text for *root*.

    Paths are relative to *root* and sorted lexicographically. Files named in
    *exclude_filenames* are skipped (default: ``sha256.txt``).
    """
    excludes = frozenset(exclude_filenames)
    lines: list[str] = []
    for p in _iter_files(root, excludes):
        rel = p.relative_to(root).as_posix()
        lines.append(f"{rel}\t{sha256_file(p)}\n")
    return "".join(lines)


def sha256_directory(
    root: Path, exclude_filenames: Iterable[str] = _DEFAULT_EXCLUDES
) -> str:
    """Return the SHA-256 hex digest of the directory manifest of *root*."""
    return sha256_bytes(directory_manifest(root, exclude_filenames).encode("utf-8"))


def write_directory_hash(
    root: Path,
    out_filename: str = "sha256.txt",
    exclude_filenames: Iterable[str] = _DEFAULT_EXCLUDES,
) -> Path:
    """Write the directory SHA-256 to ``<root>/<out_filename>`` and return that path."""
    digest = sha256_directory(root, exclude_filenames)
    out = root / out_filename
    out.write_text(digest + "\n", encoding="utf-8")
    return out


def verify_directory_hash(
    root: Path,
    hash_filename: str = "sha256.txt",
    exclude_filenames: Iterable[str] = _DEFAULT_EXCLUDES,
) -> bool:
    """Return True iff ``<root>/<hash_filename>`` matches the recomputed digest."""
    hash_path = root / hash_filename
    if not hash_path.exists():
        return False
    expected = hash_path.read_text(encoding="utf-8").strip()
    actual = sha256_directory(root, exclude_filenames)
    return expected == actual
