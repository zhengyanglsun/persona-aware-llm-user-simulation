"""Statistical-plan SHA freeze.

Computes SHA-256 of ``docs/statistical_plan.md`` and records it into
``docs/endpoints_lock.json::statistical_plan_sha``. This is a pre-flight gate
for the real-only NRMS supervised baseline (Phase-1 step 5).

Refuses to overwrite an already-recorded SHA unless ``force=True`` is passed,
in which case the previous SHA must be logged as a deviation in
``docs/deviations.md`` by the caller (the CLI prints the reminder).
"""

from __future__ import annotations

from pathlib import Path

from ..common.hashing import sha256_file
from ..common.io import read_json, write_json


class PlanShaFrozenError(RuntimeError):
    """Raised when attempting to overwrite a recorded statistical_plan_sha."""


def record_plan_sha(*, endpoints_lock_path: Path, plan_path: Path, force: bool = False) -> str:
    """Record SHA-256 of *plan_path* into ``endpoints_lock.json``. Returns the SHA."""
    lock = read_json(endpoints_lock_path)
    if not isinstance(lock, dict):
        raise TypeError(f"endpoints_lock at {endpoints_lock_path} must be an object")

    new_sha = sha256_file(plan_path)
    existing = lock.get("statistical_plan_sha")

    if existing and not force:
        if existing == new_sha:
            return existing
        raise PlanShaFrozenError(
            f"statistical_plan_sha already recorded as {existing!r}; "
            f"refusing to overwrite with {new_sha!r}. Use force=True only after "
            "documenting the change in docs/deviations.md."
        )

    lock["statistical_plan_sha"] = new_sha
    write_json(endpoints_lock_path, lock)
    return new_sha


def assert_plan_sha_recorded(*, endpoints_lock_path: Path) -> str:
    """Return the recorded SHA, or raise if not set. Used as a pre-flight guard."""
    lock = read_json(endpoints_lock_path)
    sha = lock.get("statistical_plan_sha") if isinstance(lock, dict) else None
    if not sha:
        raise RuntimeError(
            "statistical_plan_sha is not recorded in docs/endpoints_lock.json. "
            "Run `paus freeze-plan` after committing docs/statistical_plan.md "
            "(this is the pre-flight gate for Phase-1 step 5)."
        )
    return sha


def assert_plan_sha_matches_current(*, endpoints_lock_path: Path, plan_path: Path) -> str:
    """Return the SHA if it matches the current plan file; raise otherwise."""
    recorded = assert_plan_sha_recorded(endpoints_lock_path=endpoints_lock_path)
    current = sha256_file(plan_path)
    if recorded != current:
        raise RuntimeError(
            f"statistical_plan.md has changed since freeze. "
            f"recorded={recorded!r} current={current!r}. "
            "Either revert the file or document the change in docs/deviations.md "
            "and re-record with `paus freeze-plan --force`."
        )
    return recorded
