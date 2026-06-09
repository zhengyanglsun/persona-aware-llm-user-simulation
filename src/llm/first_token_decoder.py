"""FIRST single-token probability decoder (Park 2025 §3, ref [22]).

Implements the candidate-letter identifier extraction:

1. The L=20 candidate identifiers are uppercase letters A..T (assumption A11).
2. At startup, assert each identifier maps to a single token under the loaded
   tokenizer for the chosen leading-character convention (assumption A12; the
   prompt ends with "\\nAnswer: " per A13 so the model's first generated token
   is the letter without leading whitespace).
3. Given a dict {token: logprob} from the LLM for the first generated token,
   extract the logprobs at the 20 identifier-token ids and softmax over those
   20 only (assumption A15: restricted softmax).

Status: SKELETON. TODO before MIND simulator:
- TODO[first_token_decoder-1] startup tokenizer assertion (uppercase A..T single-token)
- TODO[first_token_decoder-2] extract identifier logprobs and restricted-softmax to L=20
"""

from __future__ import annotations

import math
from collections.abc import Sequence

IDENTIFIER_LETTERS_L20: str = "ABCDEFGHIJKLMNOPQRST"  # A11; L=20


def restricted_softmax(logits: Sequence[float]) -> list[float]:
    """Softmax over exactly the L identifier-token logits (A15 default)."""
    if not logits:
        raise ValueError("logits must be non-empty")
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    z = sum(exps)
    return [e / z for e in exps]


def assert_single_token_letters(tokenizer: object, letters: str = IDENTIFIER_LETTERS_L20) -> None:
    """Assert each letter tokenizes to a single token under *tokenizer* (A12).

    Status: SKELETON.
    """
    raise NotImplementedError(
        "TODO[first_token_decoder-1]: startup assertion that A..T are single tokens. "
        "Phase-1 step 9."
    )


def extract_identifier_distribution(
    logprobs_by_token: dict[str, float],
    letters: str = IDENTIFIER_LETTERS_L20,
) -> list[float]:
    """Return a length-L probability distribution over the L identifier letters.

    Status: SKELETON.
    """
    raise NotImplementedError(
        "TODO[first_token_decoder-2]: extract A..T logprobs and restricted-softmax. "
        "Phase-1 step 9."
    )
