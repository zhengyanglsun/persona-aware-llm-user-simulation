"""Simulator main loop.

Per Park 2025 §3 LLM Inference and ``docs/protocol_checklist.md`` §2:
- For each of the 10,000 simulated users, iterate M=25 steps.
- At each step:
    1. Construct L=20 candidates (random sampler or Contriever retrieval per
       the per-user candidate-sampler assignment, A24).
    2. Generate T=3 distinct permutations of the L=20 candidates (A25/A26).
    3. Render T prompts using the pinned Park 2025 template (A31).
    4. Submit T prompts to the LLM; extract first-token logits over the L=20
       identifier tokens (FIRST, A15).
    5. Restricted-softmax to T length-L probability vectors.
    6. Arithmetic-average back into candidate-id space (A27).
    7. Sample the next click from the averaged P_i (A28 temperature 1.0; A30
       numpy `choice` tie-breaking).
    8. Append the sampled click to the user history.
- Persist per-step records to JSONL.gz per the schema in
  ``docs/protocol_checklist.md`` and in the artifact spec.

Status: SKELETON. TODO before MIND simulator:
- TODO[simulator_loop-1] wire candidate-sampler dispatch (random vs Contriever per A24)
- TODO[simulator_loop-2] async LLM client integration; batched T*N prompts
- TODO[simulator_loop-3] per-step JSONL emission via `src.common.logging_jsonl.JsonlGzWriter`
- TODO[simulator_loop-4] manifest writing on completion
"""

from __future__ import annotations

from typing import Any


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Run the LAUS simulator for one condition on one dataset for one seed.

    Returns a summary suitable for the run manifest (counts, paths, hashes).
    """
    raise NotImplementedError(
        "TODO[simulator_loop-1..4]: implement Park 2025 simulator. Phase-1 step 10."
    )
