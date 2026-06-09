"""Tests for ``src.candidates.contriever_retriever`` (sanity tests T-02, T-03).

Phase-1 status: the retriever is not yet implemented. These tests are marked
``phase2`` so the Phase-1 CI suite skips them. They are activated when the
Contriever retriever lands.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.phase2


def test_T02_contriever_topL_by_cosine_with_mean_pool() -> None:
    pytest.skip("Phase-1 scaffold: implement after src.candidates.contriever_retriever is wired.")


def test_T03_contriever_excludes_user_history() -> None:
    pytest.skip("Phase-1 scaffold: implement after src.candidates.contriever_retriever is wired.")
