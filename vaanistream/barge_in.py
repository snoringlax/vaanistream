# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Backchannel-aware interruption (barge-in) controller for VaaniStream.

While the assistant is speaking, the listener's microphone carries three very
different kinds of sound:

* a real interruption ("Ruko", "Wait, stop", "Nahi nahi Mumbai nahi Pune"),
  where playback must stop as fast as possible;
* an Indian listener backchannel ("haan", "ji", "accha", "seri", "avunu"),
  a short acknowledgement that must NOT stop playback;
* a short ambient burst (cough, click, keyboard, door), under about 120 ms,
  with no speech, which must NOT stop playback.

Industry defaults sit at two extremes. A naive acoustic barge-in cancels as
soon as the voice detector hears about 100 ms of sound, so every "haan" kills
the reply. A transcript-gated barge-in (the usual advice in LiveKit Agents and
Pipecat when false interruptions hurt) waits for a speech-recognition
transcript before cancelling, so the user talks over the assistant for
roughly 300-550 ms.

This controller combines both signals:

1. Every 20 ms microphone frame goes through the local voice detector.
2. On the first voiced frame the controller soft-ducks playback (lowers the
   assistant volume) instead of stopping it. Ducking is a local gain change,
   so the listener hears the assistant yield within one frame.
3. If the voiced run keeps going past ``sustained_ms`` (280 ms) and no
   backchannel transcript has arrived, it is treated as a real interruption
   and playback is cancelled. The cancel itself is a local task cancel.
4. If the voiced run ends before 280 ms, the controller waits briefly for the
   streaming transcript:
   * only backchannel words  -> resume full volume, playback continues;
   * any other words         -> real short interruption ("Ruko"), cancel;
   * no words and the burst was shorter than ``noise_max_ms`` (120 ms)
     -> noise, resume;
   * no words after ``transcript_wait_ms`` for a longer voiced burst -> cancel
     (safer to stop than to talk over a real short interruption).
5. A backchannel transcript that arrives while the sound is still going marks
   the burst as a backchannel, so a longer "haan haan" is not cancelled at
   280 ms.
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any

FRAME_MS = 20
SUSTAINED_MS = 280
NOISE_MAX_MS = 120
TRANSCRIPT_WAIT_MS = 420
BURST_GAP_MS = 60
DUCK_GAIN = 0.25

# Listener acknowledgements across Indian languages (romanised and native script).
BACKCHANNEL_WORDS: frozenset[str] = frozenset(
    {
        # Hindi / Hinglish / Indian English
        "hmm", "hm", "mmm", "mm", "haan", "han", "haa", "ha", "ji", "jee", "accha", "achha",
        "acha", "theek", "thik", "ok", "okay", "okey", "right", "sahi", "bilkul", "hai", "yes",
        "yeah", "yep", "uhhuh", "acha", "mm",
        "हाँ", "हां", "हा", "जी", "अच्छा", "ठीक", "सही", "हम्म", "हूँ", "बिल्कुल", "ओके",
        # Tamil
        "aama", "aamaa", "ama", "seri", "sari", "aan", "ஆமா", "ஆமாம்", "சரி", "ம்",
        # Telugu
        "avunu", "avuna", "sare", "అవును", "సరే", "ఆ",
        # Bengali
        "hyan", "hya", "হ্যাঁ", "আচ্ছা", "ঠিক", "হুম",
        # Marathi
        "ho", "hoy", "bara", "हो", "होय", "बरं", "बर",
        # Kannada
        "haudu", "howdu", "ಹೌದು", "ಸರಿ", "ಹೂಂ",
        # Malayalam
        "athe", "sheri", "aanu", "അതെ", "ശരി", "ആ",
        # Gujarati
        "saras", "હા", "સારું", "બરાબર", "અચ્છા",
        # Punjabi
        "haanji", "hanji", "ਹਾਂ", "ਹਾਂਜੀ", "ਅੱਛਾ", "ਠੀਕ", "ਜੀ",
    }
)

# Words that signal a real interruption even inside a short burst.
INTERRUPT_WORDS: frozenset[str] = frozenset(
    {
        "ruko", "rukiye", "ruk", "stop", "wait", "hold", "cancel", "nahi", "nahin", "no",
        "suno", "bas", "arre", "actually", "sorry", "excuse", "galat",
        "रुको", "रुकिए", "नहीं", "सुनो", "बस", "स्टॉप",
        "nillu", "niruthu", "vendaam", "illai", "நில்லு", "வேண்டாம்", "இல்லை",
        "aagu", "aagandi", "vaddu", "kadu", "ఆగు", "వద్దు", "కాదు",
        "thamo", "থামো", "না",
        "thamba", "nako", "थांबा", "नको",
        "nillisi", "beda", "ನಿಲ್ಲಿಸಿ", "ಬೇಡ",
        "nilkku", "venda", "നിൽക്കൂ", "വേണ്ട",
        "ubha", "nathi", "ઊભા રહો", "નથી",
        "ਰੁਕੋ", "ਨਹੀਂ",
    }
)

_SPLIT = re.compile(r"[\s,\.\?!।;:\-—…]+")


def tokenize(text: str) -> list[str]:
    raw = unicodedata.normalize("NFKC", text or "").lower().strip()
    return [tok for tok in _SPLIT.split(raw) if tok]


def classify_transcript(text: str) -> str:
    """Return 'empty', 'backchannel' or 'interruption' for a listener transcript."""
    tokens = tokenize(text)
    if not tokens:
        return "empty"
    if any(tok in INTERRUPT_WORDS for tok in tokens):
        return "interruption"
    if len(tokens) <= 3 and all(tok in BACKCHANNEL_WORDS for tok in tokens):
        return "backchannel"
    return "interruption"


@dataclass
class BargeInAction:
    time_ms: float
    action: str  # "duck", "unduck", "cancel", "ignore"
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"time_ms": round(self.time_ms, 2), "action": self.action, "reason": self.reason}


@dataclass
class BackchannelAwareBargeIn:
    """Streaming controller. Feed microphone frames and transcripts in time order."""

    sustained_ms: int = SUSTAINED_MS
    noise_max_ms: int = NOISE_MAX_MS
    transcript_wait_ms: int = TRANSCRIPT_WAIT_MS
    frame_ms: int = FRAME_MS

    assistant_speaking: bool = True
    ducked: bool = False
    cancelled: bool = False
    cancel_time_ms: float | None = None
    cancel_reason: str | None = None
    duck_time_ms: float | None = None

    _in_burst: bool = False
    _voiced_ms: int = 0
    _speechlike_frames: int = 0
    _burst_frames: int = 0
    _burst_ended_ms: float | None = None
    _burst_backchannel: bool = False
    _pending_short: bool = False
    _silence_run_ms: int = 0
    actions: list[BargeInAction] = field(default_factory=list)

    def reset(self, assistant_speaking: bool = True) -> None:
        self.assistant_speaking = assistant_speaking
        self.ducked = False
        self.cancelled = False
        self.cancel_time_ms = None
        self.cancel_reason = None
        self.duck_time_ms = None
        self._reset_burst()
        self.actions = []

    def _reset_burst(self) -> None:
        self._in_burst = False
        self._voiced_ms = 0
        self._speechlike_frames = 0
        self._burst_frames = 0
        self._burst_ended_ms = None
        self._burst_backchannel = False
        self._pending_short = False
        self._silence_run_ms = 0

    def _emit(self, time_ms: float, action: str, reason: str) -> BargeInAction:
        item = BargeInAction(time_ms, action, reason)
        self.actions.append(item)
        return item

    def _cancel(self, time_ms: float, reason: str) -> BargeInAction:
        self.cancelled = True
        self.cancel_time_ms = time_ms
        self.cancel_reason = reason
        return self._emit(time_ms, "cancel", reason)

    def _unduck(self, time_ms: float, reason: str) -> BargeInAction | None:
        self._reset_burst()
        if self.ducked:
            self.ducked = False
            return self._emit(time_ms, "unduck", reason)
        return None

    @property
    def playback_gain(self) -> float:
        if self.cancelled:
            return 0.0
        return DUCK_GAIN if self.ducked else 1.0

    def on_frame(
        self, time_ms: float, is_speech: bool, speechlike: bool | None = None
    ) -> list[BargeInAction]:
        """Process one microphone frame that ends at ``time_ms``."""
        out: list[BargeInAction] = []
        if self.cancelled or not self.assistant_speaking:
            return out
        if speechlike is None:
            speechlike = is_speech
        if is_speech:
            self._silence_run_ms = 0
            if not self._in_burst:
                self._in_burst = True
                self._voiced_ms = 0
                self._burst_frames = 0
                self._speechlike_frames = 0
                self._pending_short = False
                self._burst_ended_ms = None
            self._pending_short = False
            self._voiced_ms += self.frame_ms
            self._burst_frames += 1
            if speechlike:
                self._speechlike_frames += 1
            if not self.ducked:
                self.ducked = True
                self.duck_time_ms = time_ms
                out.append(self._emit(time_ms, "duck", "listener-sound-start"))
            if self._voiced_ms >= self.sustained_ms and not self._burst_backchannel:
                out.append(self._cancel(time_ms, "sustained-speech"))
            return out

        if not self._in_burst:
            return out
        self._silence_run_ms += self.frame_ms
        if self._silence_run_ms < BURST_GAP_MS:
            return out
        if not self._pending_short:
            self._pending_short = True
            self._burst_ended_ms = time_ms - self._silence_run_ms
            if self._burst_backchannel:
                action = self._unduck(time_ms, "backchannel-transcript")
                if action:
                    out.append(action)
                return out
        if self._pending_short and self._burst_ended_ms is not None:
            waited = time_ms - self._burst_ended_ms
            if waited >= self.transcript_wait_ms:
                if self._voiced_ms < self.noise_max_ms:
                    action = self._unduck(time_ms, "short-burst-no-transcript")
                    if action:
                        out.append(action)
                else:
                    out.append(self._cancel(time_ms, "short-burst-timeout"))
        return out

    def on_transcript(self, time_ms: float, text: str, final: bool = False) -> list[BargeInAction]:
        out: list[BargeInAction] = []
        if self.cancelled or not self.assistant_speaking:
            return out
        kind = classify_transcript(text)
        if kind == "empty":
            return out
        if not self._in_burst and not self.ducked:
            return out
        if kind == "backchannel":
            self._burst_backchannel = True
            if self._pending_short:
                action = self._unduck(time_ms, "backchannel-transcript")
                if action:
                    out.append(action)
            else:
                out.append(self._emit(time_ms, "ignore", "backchannel-transcript"))
            return out
        out.append(self._cancel(time_ms, "interruption-transcript"))
        return out


def software_cancel_overhead_us(iterations: int = 2000) -> float:
    """Median microseconds for one controller frame decision."""
    controller = BackchannelAwareBargeIn()
    samples: list[float] = []
    for _ in range(iterations):
        controller.reset()
        t0 = time.perf_counter_ns()
        controller.on_frame(20.0, True)
        samples.append((time.perf_counter_ns() - t0) / 1000.0)
    samples.sort()
    return samples[len(samples) // 2]
