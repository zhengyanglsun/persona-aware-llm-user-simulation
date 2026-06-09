"""PHASE-2 RESERVED. All entry points refuse to run in Phase 1.

This package is populated only after the MIND reproduction gate passes (or
after explicit user approval for a partial reproduction).
"""


class PersonaPhaseError(RuntimeError):
    """Raised when Phase-2 persona modules are invoked during Phase 1."""


def _phase2_disabled(name: str) -> None:
    raise PersonaPhaseError(
        f"src.persona.{name} is Phase-2 only. The MIND reproduction gate "
        "(see docs/protocol_checklist.md §6) must pass first."
    )
