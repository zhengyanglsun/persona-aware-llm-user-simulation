"""PHASE-2 RESERVED — free-text persona summarizer (≤120 tokens)."""

from . import _phase2_disabled


def __getattr__(name: str) -> object:
    _phase2_disabled("free_text_summarizer." + name)
    raise AttributeError(name)
