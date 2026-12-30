# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Normalize real saaras:v4 transcripts before hesitation and EOT gating.

ASR often appends '.', '।', or '...' after a hesitation filler. Those marks
make an incomplete turn look finished. Strip the spurious mark only when the
last spoken token is a known hesitation or conjunction.
"""

from __future__ import annotations

from vaanistream.eot_fastpath import HESITATION_MARKERS
from vaanistream.prism_eot import INCOMPLETE_TAILS

FILLERS = set(HESITATION_MARKERS) | set(INCOMPLETE_TAILS)
# Strong hesitation cues. Short function words like "ke" are excluded so a
# finished request is not treated as a mid-turn pause.
HESITATION_CUES = {
    "matlab",
    "wait",
    "umm",
    "uh",
    "um",
    "lekin",
    "toh",
}
TRAILING_MARKS = (".", "।", "॥", "...", "…", ",", ";", ":")


def _last_token(text: str) -> str:
    parts = (text or "").strip().split()
    if not parts:
        return ""
    return parts[-1].strip(".,?!।;:…").lower()


def normalize_asr_transcript(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return ""
    core = stripped
    changed = True
    while changed and core:
        changed = False
        for mark in TRAILING_MARKS:
            if core.endswith(mark):
                candidate = core[: -len(mark)].rstrip()
                if _last_token(candidate) in FILLERS or not candidate:
                    core = candidate
                    changed = True
                    break
    # Keep an explicit ellipsis when the filler itself was the hesitation cue
    # and ASR replaced "..." with a period. The gate treats a bare filler as incomplete.
    return core or stripped
