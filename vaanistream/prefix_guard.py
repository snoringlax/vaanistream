# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Stable partial transcripts and prefix-drift checks for v6 prefill."""

from __future__ import annotations

import re

_SPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_transcript(text: str) -> str:
    cleaned = _PUNCT.sub(" ", (text or "").lower())
    return _SPACE.sub(" ", cleaned).strip()


def stable_partial(text: str) -> str:
    """Drop the last token so prefill starts on a prefix the final STT can extend."""
    tokens = (text or "").strip().split()
    if len(tokens) <= 3:
        return (text or "").strip()
    return " ".join(tokens[:-1])


def prefix_holds(partial: str, final: str) -> bool:
    """True when the final transcript matches or extends the speculative prefix."""
    left = normalize_transcript(partial)
    right = normalize_transcript(final)
    if not left or not right:
        return False
    if right == left or right.startswith(left + " ") or right.startswith(left):
        return True
    # Allow the final transcript to revise only the unstable tail token.
    left_tokens = left.split()
    right_tokens = right.split()
    if len(left_tokens) >= 2 and right_tokens[: len(left_tokens) - 1] == left_tokens[:-1]:
        return True
    return False
