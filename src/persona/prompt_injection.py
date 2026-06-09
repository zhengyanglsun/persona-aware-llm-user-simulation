"""PHASE-2 RESERVED — insert the persona block into the Park 2025 prompt template."""

from . import _phase2_disabled


def __getattr__(name: str) -> object:
    _phase2_disabled("prompt_injection." + name)
    raise AttributeError(name)
