"""Async vLLM client for Llama-3.1-70B-Instruct (assumptions A01, A02).

Status: SKELETON. TODO before MIND simulator:
- TODO[vllm_client-1] async batched submission; respect ``logprobs=20`` (config A02)
- TODO[vllm_client-2] expose `generate_first_token_logprobs(prompts) -> list[dict[token, logprob]]`
- TODO[vllm_client-3] capture per-call latency + prompt/completion token counts
  for the per-run manifest
- TODO[vllm_client-4] honour `seed` argument on vLLM `LLM` construction so the
  full pipeline is deterministic under fixed seeds
- TODO[vllm_client-5] surface model + revision SHAs from `LLM.llm_engine.model_config`
  for `env/hf_revisions.json`
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class VllmClient:
    """Thin async wrapper around the vLLM `LLM.generate` API."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        raise NotImplementedError(
            "TODO[vllm_client-1..5]: implement vLLM client. Phase-1 step 9."
        )

    async def first_token_logprobs(self, prompts: Sequence[str]) -> list[dict[str, float]]:
        """Return one dict {token: logprob} per prompt for the first generated token."""
        raise NotImplementedError("TODO[vllm_client-2]")

    @property
    def revision(self) -> str | None:
        raise NotImplementedError("TODO[vllm_client-5]")
