"""PHASE-2 RESERVED — condition dispatcher for C1..C10 and C8a..C8i sub-conditions."""

from . import _phase2_disabled


def __getattr__(name: str) -> object:
    _phase2_disabled("conditions." + name)
    raise AttributeError(name)
