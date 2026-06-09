"""PHASE-2 RESERVED — persona-inference LLM client."""

from . import _phase2_disabled


def __getattr__(name: str) -> object:
    _phase2_disabled("inference_client." + name)
    raise AttributeError(name)
