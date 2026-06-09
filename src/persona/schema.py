"""PHASE-2 RESERVED — seven structured behavior-control schemas + formulas.

See ``docs/persona_design.md`` for the locked design (signed off at M1)."""

from . import _phase2_disabled


def __getattr__(name: str) -> object:
    _phase2_disabled("schema." + name)
    raise AttributeError(name)
