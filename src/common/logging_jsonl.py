"""Streaming JSONL logger for the simulator and the NRMS trainer.

Wraps a gzip-compressed JSONL writer in a context manager. Each ``emit`` call
serializes the record, appends a newline, and writes to the underlying gzip
stream (which buffers internally).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import TracebackType
from typing import IO, Any


class JsonlGzWriter:
    """Append-mode gzip JSONL writer."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: IO[str] | None = None

    def __enter__(self) -> "JsonlGzWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # mode "at" => append text; gzip handles compression frames per write.
        self._fh = gzip.open(self.path, "at", encoding="utf-8")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def emit(self, record: dict[str, Any]) -> None:
        if self._fh is None:
            raise RuntimeError("JsonlGzWriter must be used as a context manager")
        json.dump(record, self._fh, ensure_ascii=False)
        self._fh.write("\n")


class JsonlWriter:
    """Append-mode plain JSONL writer (no compression)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh: IO[str] | None = None

    def __enter__(self) -> "JsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def emit(self, record: dict[str, Any]) -> None:
        if self._fh is None:
            raise RuntimeError("JsonlWriter must be used as a context manager")
        json.dump(record, self._fh, ensure_ascii=False)
        self._fh.write("\n")
