"""Tests for first-token logit extraction (sanity test T-10).

The extractor itself is a SKELETON in Phase-1 (it requires a real tokenizer).
Marked ``phase2`` so Phase-1 CI skips it.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.phase2


def test_T10_first_token_logits_extracted() -> None:
    pytest.skip("Phase-1 scaffold: implement after src.llm.first_token_decoder.extract_identifier_distribution lands.")
