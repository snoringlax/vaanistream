# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Two-stage partial stability gate for speculative TTS.

LLM prefill may start on an early partial. TTS waits until two consecutive
partials agree on a prefix, or a short hold passes with no trailing filler.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from vaanistream.asr_normalize import HESITATION_CUES, normalize_asr_transcript
from vaanistream.prefix_guard import normalize_transcript

STABILITY_HOLD_MS = 70.0


def partial_prefix(text: str) -> str:
    tokens = normalize_transcript(normalize_asr_transcript(text)).split()
    if len(tokens) <= 2:
        return " ".join(tokens)
    return " ".join(tokens[:-1])


def trailing_filler(text: str) -> bool:
    tokens = normalize_transcript(normalize_asr_transcript(text)).split()
    return bool(tokens) and tokens[-1] in HESITATION_CUES


def unstable_partial(text: str) -> bool:
    """True when a partial still looks mid-turn, including a cue that is not last."""
    raw = (text or "").strip()
    if raw.endswith(("...", "…")):
        return True
    tokens = normalize_transcript(normalize_asr_transcript(raw)).split()
    if not tokens:
        return True
    if tokens[-1] in HESITATION_CUES:
        return True
    return any(token in HESITATION_CUES for token in tokens)


@dataclass
class StabilityGate:
    hold_ms: float = STABILITY_HOLD_MS
    partials: list[str] = field(default_factory=list)
    opened: bool = False
    reason: str = "waiting"
    _last_change_ms: float | None = None

    def observe(self, partial: str, now_ms: float, *, repeat_counts: bool = True) -> bool:
        cleaned = (partial or "").strip()
        if not cleaned:
            return self.opened
        previous = self.partials[-1] if self.partials else ""
        agreed = bool(previous) and partial_prefix(previous) == partial_prefix(cleaned)
        if not previous or previous != cleaned:
            self.partials.append(cleaned)
            if not agreed:
                self._last_change_ms = now_ms
        elif not repeat_counts:
            agreed = False
        if agreed and not unstable_partial(cleaned):
            self.opened = True
            self.reason = "agreeing-prefixes"
            return True
        held = (
            self._last_change_ms is not None
            and (now_ms - self._last_change_ms) >= self.hold_ms
            and not unstable_partial(cleaned)
            and len(normalize_transcript(cleaned).split()) >= 3
        )
        if held:
            self.opened = True
            self.reason = "stability-hold"
        return self.opened
