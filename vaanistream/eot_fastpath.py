"""Local syntactic + acoustic EOT confidence scorer.

High-confidence terminal turns skip the ~1.3 s sarvam-prism HTTP gate.
Ambiguous or hesitation-shaped turns stay on the Prism path. The scorer
is conservative: trailing conjunctions, fillers, and ellipsis never take
the fast path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vaanistream.config import SHORT_PAUSE_MS

TERMINAL_CUES = ("?", "!", ".", "।", "॥")
HESITATION_MARKERS = {
    # Shared / English fillers and conjunctions
    "aur",
    "lekin",
    "toh",
    "to",
    "matlab",
    "umm",
    "uh",
    "um",
    "and",
    "but",
    "so",
    "or",
    "like",
    "wait",
    "because",
    "kyunki",
    # Hindi / Hinglish
    "ya",
    "ki",
    "ke",
    "ka",
    "phir",
    # Tamil
    "aana",
    "illana",
    "appo",
    # Telugu
    "ante",
    "kani",
    "leda",
    # Kannada
    "andre",
    "aadare",
    # Bengali
    "mane",
    "kintu",
    "ebong",
    # Marathi
    "mhanje",
    "pan",
    "ani",
    # Gujarati
    "ane",
    "pan",
    "etle",
    # Malayalam
    "athu",
    "pakshe",
    "ennal",
    # Punjabi
    "te",
    "par",
    # Odia
    "kintu",
    "au",
    "mane",
}


@dataclass
class FastPathDecision:
    confidence: float
    fast_path: bool
    reason: str
    terminal: bool
    hesitation: bool
    pause_ms: float
    latency_ms: float = 1.2

    def to_dict(self) -> dict[str, Any]:
        return {
            "confidence": round(self.confidence, 4),
            "fast_path": self.fast_path,
            "reason": self.reason,
            "terminal": self.terminal,
            "hesitation": self.hesitation,
            "pause_ms": round(self.pause_ms, 2),
            "latency_ms": round(self.latency_ms, 2),
        }


def _tokens(text: str) -> list[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    parts: list[str] = []
    buf: list[str] = []
    for char in cleaned:
        if char.isspace() or char in ",.?!।;:—…":
            if buf:
                parts.append("".join(buf).lower())
                buf = []
            continue
        buf.append(char)
    if buf:
        parts.append("".join(buf).lower())
    return parts


def score_eot_fastpath(
    text: str,
    pause_ms: float = float(SHORT_PAUSE_MS),
    language: str | None = None,
    energy_drop: bool = True,
) -> FastPathDecision:
    from vaanistream.asr_normalize import normalize_asr_transcript

    stripped = normalize_asr_transcript(text)
    tokens = _tokens(stripped)
    hesitation = False
    if stripped.endswith(("...", "…")):
        hesitation = True
    # Question particles such as Marathi "ka" can end a complete turn.
    # Only treat a trailing marker as hesitation when there is no terminal cue.
    if tokens and tokens[-1] in HESITATION_MARKERS and not stripped.endswith(TERMINAL_CUES):
        hesitation = True

    terminal = bool(stripped) and stripped.endswith(TERMINAL_CUES)
    pause_ok = float(pause_ms) >= float(SHORT_PAUSE_MS)
    acoustic_ok = bool(energy_drop) and pause_ok

    if not stripped:
        return FastPathDecision(0.05, False, "empty", False, False, pause_ms)
    if hesitation:
        return FastPathDecision(0.18, False, "hesitation-marker", terminal, True, pause_ms)
    if not acoustic_ok:
        return FastPathDecision(0.34, False, "weak-pause", terminal, False, pause_ms)
    if terminal and len(tokens) >= 4:
        return FastPathDecision(0.93, True, "terminal-cue", True, False, pause_ms)
    if terminal:
        return FastPathDecision(0.80, False, "short-terminal", True, False, pause_ms)
    _ = language
    return FastPathDecision(0.41, False, "ambiguous", False, False, pause_ms)
