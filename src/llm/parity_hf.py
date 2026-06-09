"""vLLM-vs-HF parity check.

Runs the same 50 prompts through HuggingFace Transformers eager-mode forward
and through vLLM with greedy decoding; asserts per-prompt restricted-softmax
maximum-absolute-difference < 1e-4 (assumption A02 + sanity test T-12).

Status: SKELETON. Marked ad-hoc — only run pre-milestone on a real GPU node.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def run_parity_check(prompts: Sequence[str], *, config: dict[str, Any]) -> dict[str, Any]:
    """Compute per-prompt logit divergence between vLLM and HF Transformers.

    Returns a JSON-serializable summary suitable for writing to
    ``artifacts/_parity/llama70b_vs_hf.json``.
    """
    raise NotImplementedError(
        "TODO[parity_hf-1]: implement vLLM vs HF parity. Phase-1 step 9 / sanity test T-12."
    )
