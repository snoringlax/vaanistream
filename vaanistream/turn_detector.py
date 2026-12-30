# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Compact, CPU-only end-of-turn and hesitation detector for Indian languages.

The detector answers one question at a pause: *given the transcript so far and
how long the speaker has been silent, has the user finished their turn?*

Design (first principles for Indian-language and code-switched speech):

* Indian languages are verb-final (subject-object-verb). A clause is usually
  not finished until the verb or auxiliary arrives, so a pause after an object,
  a postposition (ko, se, mein, ke liye, nundi, theke, ...) or a conjunction
  (aur, lekin, kyunki, toh, agar, ...) is a mid-turn pause, not an end of turn.
* Hesitation fillers (umm, matlab, "ek second", "wo kya kehte hain") signal
  that the speaker is still holding the floor. Paid-language fillers load
  only from the commercial plugin.
* Multi-part dictation (phone numbers, one-time passwords, addresses) has
  natural pauses between digit groups.
* Streaming speech recognition often drops punctuation, so the detector never
  relies on a question mark or full stop being present.

Implementation: a hashed character and word n-gram logistic regression
(4,096 buckets) trained only on the development split, exported as a small
NumPy weight vector. The text probability is fused with the pause duration:

* confident complete  -> commit after a short pause (SHORT_COMMIT_MS)
* uncertain          -> commit after a medium pause (UNCERTAIN_COMMIT_MS)
* confident incomplete -> keep waiting until the safety timeout
  (SAFETY_TIMEOUT_MS), which stops a silent user from hanging forever.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

N_BUCKETS = 4096
MODEL_PATH = Path(__file__).with_name("models") / "turn_detector_weights.npz"

SHORT_COMMIT_MS = 200.0
UNCERTAIN_COMMIT_MS = 800.0
SAFETY_TIMEOUT_MS = 2400.0
HIGH_THRESHOLD = 0.60
LOW_THRESHOLD = 0.25

# Hindi and English tables ship in the free core. Paid-language tables are
# merged at runtime only when the commercial plugin is installed.
FILLERS = {
    "umm", "um", "uh", "uhh", "hmm", "hm", "er", "matlab", "मतलब",
    "actually", "basically", "like", "wait", "second", "minute", "hold",
    "उम्म", "अं",
}
CONTINUATION_WORDS = {
    # Hindi / Hinglish postpositions and conjunctions
    "aur", "और", "lekin", "लेकिन", "kyunki", "क्योंकि", "ki", "कि", "ke", "के", "ka", "का", "ko", "को",
    "se", "से", "mein", "में", "me", "par", "पर", "pe", "पे", "ya", "या", "agar", "अगर", "jab", "जब",
    "phir", "फिर", "toh", "jo", "जो", "tak", "तक", "liye", "लिए", "apne", "mere",
    # English
    "and", "or", "but", "because", "if", "when", "that", "which", "for", "to", "the", "a", "an", "my",
    "of", "with", "from", "about", "was", "at", "in", "on", "by", "whether", "while",
}
DICTATION_CUES = {
    "number", "numbers", "no", "otp", "pin", "code", "mobile", "phone", "account", "pnr",
    "aadhaar", "card", "नंबर", "नम्बर",
}
_TOKEN_RE = re.compile(r"[\w\u0900-\u0d7f]+|…|[?.,!।]")
_PUNCT = {"?", ".", ",", "!", "।"}


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text or "").strip().lower()
    text = text.replace("...", " … ")
    return _TOKEN_RE.findall(text)


def canonical_script(text: str) -> str:
    """Map every Brahmi-derived Indic script onto Devanagari code points.

    Unicode lays out Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil,
    Telugu, Kannada and Malayalam in parallel 128-code-point blocks, so the
    same offset is the same sound. Sharing suffixes across scripts lets a
    verb ending learned in one script help the others.
    """
    out: list[str] = []
    for ch in text or "":
        o = ord(ch)
        if 0x0900 <= o <= 0x0D7F:
            out.append(chr(0x0900 + (o - 0x0900) % 0x80))
        else:
            out.append(ch)
    return "".join(out).replace("़", "")


def bucket(feature: str) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little") % N_BUCKETS


def features(text: str) -> dict[int, float]:
    """Hashed feature map for one transcript."""
    raw = unicodedata.normalize("NFKC", text or "").strip()
    toks = tokenize(raw)
    feats: dict[int, float] = {}

    def add(name: str, value: float = 1.0) -> None:
        index = bucket(name)
        feats[index] = feats.get(index, 0.0) + value

    add("bias")
    words = [t for t in toks if t not in _PUNCT and t != "…"]
    if not words:
        add("empty")
        return feats
    last = words[-1]
    prev = words[-2] if len(words) > 1 else "<s>"
    prev2 = words[-3] if len(words) > 2 else "<s>"
    count = len(words)

    add("last=" + last)
    add("prev=" + prev)
    add("prev_last=" + prev + "_" + last)
    add("prev2_prev=" + prev2 + "_" + prev)
    for k in (1, 2, 3, 4):
        if len(last) >= k:
            add("suf%d=%s" % (k, last[-k:]))
        if len(prev) >= k and k <= 3:
            add("psuf%d=%s" % (k, prev[-k:]))
    canon_last = canonical_script(last)
    if not last.isascii():
        add("xlast=" + canon_last)
        for k in (1, 2, 3, 4):
            if len(canon_last) >= k:
                add("xsuf%d=%s" % (k, canon_last[-k:]))
    if prev != "<s>":
        add("xprev_last=" + canonical_script(prev) + "_" + canon_last)
    tail = " ".join(words[-3:])
    padded = "^" + tail + "$"
    for k in (2, 3, 4, 5):
        for i in range(max(0, len(padded) - k + 1)):
            add("c%d=%s" % (k, padded[i:i + k]))

    if raw.endswith(("...", "…")):
        add("ellipsis")
    if raw.endswith("?"):
        add("qmark")
    if raw.endswith((".", "।", "॥")):
        add("period")
    if raw.endswith(","):
        add("comma")

    if last.isdigit():
        add("last_digit")
        groups = 0
        for word in reversed(words):
            if word.isdigit():
                groups += 1
            else:
                break
        digits = sum(len(w) for w in words[-groups:])
        add("digit_groups", min(groups, 6) / 6.0)
        add("digits_short" if digits < 10 else "digits_long")
        if any(w in DICTATION_CUES for w in words[:-groups]):
            add("dictation_cue_digits")
    if last in DICTATION_CUES and count >= 3:
        add("ends_dictation_cue")
    if last in FILLERS:
        add("last_filler")
    if last in CONTINUATION_WORDS:
        add("last_continuation")
    if any(w in FILLERS for w in words[-2:]):
        add("filler_in_last2")
    # Multi-word hesitation idiom: "wo kya kehte hain" / "वो क्या कहते हैं".
    joined = " ".join(words[-4:])
    if "kya kehte" in joined or "क्या कहते" in joined:
        add("idiom_kya_kehte")
    add("len=%d" % min(count, 8))
    if count <= 2:
        add("short")
    latin = sum(1 for w in words if w.isascii())
    add("latin_share", latin / count)
    return feats


def vectorize(texts: list[str]) -> np.ndarray:
    matrix = np.zeros((len(texts), N_BUCKETS), dtype=np.float32)
    for row, text in enumerate(texts):
        for index, value in features(text).items():
            matrix[row, index] += value
    return matrix


def ends_with_hesitation(text: str) -> bool:
    """Trailing ellipsis or a trailing hesitation filler means the speaker is holding the floor."""
    raw = unicodedata.normalize("NFKC", text or "").strip()
    if raw.endswith(("...", "…")):
        return True
    words = [w for w in tokenize(raw) if w not in _PUNCT]
    return bool(words) and words[-1] in FILLERS


def terminal_punctuation_complete(text: str) -> bool:
    """A final '.', '?', '!' or danda is a strong completion cue, unless the
    utterance ends in an ellipsis or the last spoken word is a filler or a
    continuation word (speech recognition sometimes punctuates those)."""
    raw = unicodedata.normalize("NFKC", text or "").strip()
    if not raw or raw.endswith(("...", "…")):
        return False
    if not raw.endswith((".", "?", "!", "।", "॥")):
        return False
    words = [w for w in tokenize(raw) if w not in _PUNCT and w != "…"]
    if not words:
        return False
    last = words[-1]
    return last not in FILLERS and last not in CONTINUATION_WORDS


@dataclass
class TurnDecision:
    end_of_turn: bool
    probability: float
    reason: str
    pause_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "end_of_turn": self.end_of_turn,
            "probability": round(self.probability, 4),
            "reason": self.reason,
            "pause_ms": round(float(self.pause_ms), 1),
        }


class IndicTurnDetector:
    """Hashed n-gram end-of-turn classifier fused with pause duration."""

    def __init__(self, model_path: Path | str = MODEL_PATH) -> None:
        data = np.load(str(model_path))
        self.weights = data["weights"].astype(np.float32)
        self.bias = float(data["bias"])
        self.high = float(data["high"]) if "high" in data else HIGH_THRESHOLD
        self.low = float(data["low"]) if "low" in data else LOW_THRESHOLD
        self.short_commit_ms = float(data["short_commit_ms"]) if "short_commit_ms" in data else SHORT_COMMIT_MS
        self.uncertain_commit_ms = (
            float(data["uncertain_commit_ms"]) if "uncertain_commit_ms" in data else UNCERTAIN_COMMIT_MS
        )
        self.safety_timeout_ms = (
            float(data["safety_timeout_ms"]) if "safety_timeout_ms" in data else SAFETY_TIMEOUT_MS
        )

    def probability(self, text: str) -> float:
        from vaanistream.asr_normalize import normalize_asr_transcript

        text = normalize_asr_transcript(text) or text
        feats = features(text)
        logit = self.bias + float(sum(self.weights[i] * v for i, v in feats.items()))
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        if ends_with_hesitation(text):
            return min(prob, 0.05)
        if terminal_punctuation_complete(text):
            prob = max(prob, 0.99)
        return prob

    def decide(self, text: str, pause_ms: float) -> TurnDecision:
        prob = self.probability(text)
        pause = float(pause_ms)
        if pause >= self.safety_timeout_ms:
            return TurnDecision(True, prob, "safety-timeout", pause)
        if prob >= self.high:
            if pause >= self.short_commit_ms:
                return TurnDecision(True, prob, "confident-complete", pause)
            return TurnDecision(False, prob, "pause-too-short", pause)
        if prob <= self.low:
            return TurnDecision(False, prob, "confident-incomplete", pause)
        if pause >= self.uncertain_commit_ms:
            return TurnDecision(True, prob, "uncertain-long-pause", pause)
        return TurnDecision(False, prob, "uncertain-wait", pause)

    def predict(self, text: str, pause_ms: float, language: str | None = None) -> tuple[bool, float]:
        decision = self.decide(text, pause_ms)
        return decision.end_of_turn, decision.probability

    def footprint_bytes(self) -> int:
        return Path(MODEL_PATH).stat().st_size


def set_model_path(path: Path | str) -> None:
    """Point the detector at a different weight file and drop the cache."""
    global MODEL_PATH
    MODEL_PATH = Path(path)
    default_detector.cache_clear()


@lru_cache(maxsize=1)
def default_detector() -> IndicTurnDetector:
    from vaanistream.licensing import load_commercial_plugin

    load_commercial_plugin()
    return IndicTurnDetector()


def decide_end_of_turn(text: str, pause_ms: float) -> TurnDecision:
    return default_detector().decide(text, pause_ms)
