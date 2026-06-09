"""Reconstructed Park 2025 prompt template (PAPER-AMBIGUITY A31).

The template is pinned by SHA-256 at startup; the SHA appears in the simulator
config and in every per-run ``manifest.json::prompt_sha``. Any change requires
incrementing ``TEMPLATE_ID``, re-pinning the SHA, and recording the deviation
in ``docs/deviations.md``.

The exact wording is reconstructed from Park 2025 Figure 1 and §3.1. The
literal string below is the v1 reconstruction; further refinement may follow
in Phase-1 step 8 once integration tests against rendered MIND examples confirm
the prompt is well-formed and token-budget-safe.
"""

from __future__ import annotations

import hashlib

TEMPLATE_ID: str = "park2025_fig1_reconstruction_v1"

# v1 reconstruction. History block uses arrow chaining as shown in Figure 1.
# Candidates labeled with single-letter identifiers A..T (L=20, assumption A11).
# Final prompt ends with "\nAnswer: " (assumption A13).
PARK2025_FIG1_TEMPLATE_V1: str = (
    "You are an assistant designed to predict the next news article a person "
    "will read, given the list of news articles they have read so far in "
    "chronological order. Based on the order of the articles read by this "
    "person (oldest first), select the most appropriate next article from the "
    "candidate list to follow.\n"
    "\n"
    "### History (oldest -> newest)\n"
    "{history_chain}\n"
    "\n"
    "### Candidates\n"
    "{candidate_block}\n"
    "\n"
    "Which candidate is the user most likely to click next? Answer with a "
    "single letter.\n"
    "Answer: "
)


def template_sha() -> str:
    """SHA-256 of the pinned template string."""
    return hashlib.sha256(PARK2025_FIG1_TEMPLATE_V1.encode("utf-8")).hexdigest()


def assert_template_sha(expected_sha: str) -> None:
    """Raise if the pinned template SHA differs from *expected_sha*."""
    actual = template_sha()
    if actual != expected_sha:
        raise RuntimeError(
            f"Prompt template SHA mismatch. expected={expected_sha} actual={actual}. "
            "Either the template was edited without bumping TEMPLATE_ID, or the "
            "config is stale. Record the deviation in docs/deviations.md."
        )
