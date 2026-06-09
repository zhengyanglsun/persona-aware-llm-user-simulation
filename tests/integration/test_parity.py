"""Integration sanity tests (Phase-1 small fixtures + Phase-2 ad-hoc placeholders)."""

from __future__ import annotations

import pytest


@pytest.mark.phase2
def test_T12_vllm_hf_parity_50_prompts() -> None:
    pytest.skip("Phase-2 ad-hoc: requires GPU + both vLLM and HF Transformers loaded.")


@pytest.mark.phase2
def test_T24_simulator_determinism_10_users_real_llm() -> None:
    pytest.skip("Phase-2 ad-hoc: requires real Llama-3.1-70B; covered in Phase 1 by the monkeypatched-LLM variant.")


def test_T24_simulator_determinism_10_users_fixture() -> None:
    pytest.skip("Phase-1 scaffold: implement after src.simulator.loop.run is wired with a dummy LLM seam.")


@pytest.mark.phase2
def test_T25_nrms_batch_invariance_loose() -> None:
    pytest.skip("Phase-2 ad-hoc: batch 1 vs 64 metric invariance within 2 sigma.")
