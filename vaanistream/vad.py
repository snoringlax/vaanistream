# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Local 16 kHz acoustic VAD.

Frame-level detector using RMS energy, zero-crossing rate, and an adaptive
noise floor. A small state machine turns those frame labels into turn events
the rest of the pipeline can act on without waiting for a long silence.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable

import numpy as np

from vaanistream.audio import as_float32, iter_frames
from vaanistream.config import FRAME_MS, LONG_SILENCE_MS, PRE_VAD_PAUSE_MS, SAMPLE_RATE, SHORT_PAUSE_MS


class VadEventType(str, Enum):
    SPEECH_START = "SPEECH_START"
    EARLY_PAUSE = "EARLY_PAUSE"
    SHORT_PAUSE = "SHORT_PAUSE"
    LONG_SILENCE = "LONG_SILENCE"
    BARGE_IN = "BARGE_IN"


@dataclass(frozen=True)
class VadEvent:
    type: VadEventType
    time_ms: float
    rms: float
    zcr: float
    noise_floor: float


@dataclass
class VadConfig:
    sample_rate: int = SAMPLE_RATE
    frame_ms: int = FRAME_MS
    short_pause_ms: int = SHORT_PAUSE_MS
    early_pause_ms: int = PRE_VAD_PAUSE_MS
    long_silence_ms: int = LONG_SILENCE_MS
    min_speech_ms: int = 80
    hangover_ms: int = 40
    energy_ratio: float = 3.2
    min_rms: float = 0.012
    zcr_unvoiced_max: float = 0.48
    noise_adapt: float = 0.08
    noise_ceil: float = 0.04


@dataclass
class FrameFeatures:
    rms: float
    zcr: float
    is_speech: bool
    noise_floor: float


class LocalVad:
    """Streaming VAD. Feed 20 ms frames, or a whole PCM buffer."""

    def __init__(self, config: VadConfig | None = None) -> None:
        self.config = config or VadConfig()
        self.reset()

    def reset(self) -> None:
        self.noise_floor = 0.004
        self._speech_run_ms = 0
        self._silence_run_ms = 0
        self._in_speech = False
        self._emitted_short_pause = False
        self._emitted_early_pause = False
        self._assistant_speaking = False
        self._time_ms = 0.0
        self._hangover_left_ms = 0

    @property
    def frame_samples(self) -> int:
        return self.config.sample_rate * self.config.frame_ms // 1000

    def set_assistant_speaking(self, speaking: bool) -> None:
        self._assistant_speaking = bool(speaking)

    def features(self, frame: np.ndarray | bytes) -> FrameFeatures:
        samples = as_float32(frame)
        if samples.size == 0:
            return FrameFeatures(0.0, 0.0, False, self.noise_floor)

        rms = float(np.sqrt(np.mean(np.square(samples)) + 1e-12))
        signs = np.signbit(samples)
        zcr = float(np.mean(signs[1:] != signs[:-1])) if samples.size > 1 else 0.0

        threshold = max(self.config.min_rms, self.noise_floor * self.config.energy_ratio)
        voiced = rms >= threshold and zcr <= 0.30
        unvoiced = rms >= threshold * 0.85 and 0.18 <= zcr <= self.config.zcr_unvoiced_max
        is_speech = voiced or unvoiced

        if not is_speech:
            adapted = (1.0 - self.config.noise_adapt) * self.noise_floor
            adapted += self.config.noise_adapt * rms
            self.noise_floor = float(min(self.config.noise_ceil, max(1e-4, adapted)))

        return FrameFeatures(rms=rms, zcr=zcr, is_speech=is_speech, noise_floor=self.noise_floor)

    def process_frame(self, frame: np.ndarray | bytes) -> list[VadEvent]:
        feats = self.features(frame)
        events: list[VadEvent] = []
        frame_ms = int(self.config.frame_ms)
        self._time_ms += float(frame_ms)

        raw_speech = feats.is_speech
        held_by_hangover = False
        if not raw_speech and self._in_speech and self._hangover_left_ms > 0:
            held_by_hangover = True
            self._hangover_left_ms = max(0, self._hangover_left_ms - frame_ms)

        if raw_speech:
            self._speech_run_ms += frame_ms
            self._silence_run_ms = 0
            self._hangover_left_ms = self.config.hangover_ms
            if not self._in_speech and self._speech_run_ms >= self.config.min_speech_ms:
                self._in_speech = True
                self._emitted_short_pause = False
                self._emitted_early_pause = False
                event_type = (
                    VadEventType.BARGE_IN
                    if self._assistant_speaking
                    else VadEventType.SPEECH_START
                )
                events.append(self._event(event_type, feats))
            elif self._in_speech:
                self._emitted_short_pause = False
                self._emitted_early_pause = False
        else:
            if not held_by_hangover:
                self._speech_run_ms = 0
            if self._in_speech:
                # Count the pause from the first non-speech frame so a 180 ms
                # gap can fire SHORT_PAUSE without waiting out hangover first.
                self._silence_run_ms += frame_ms
                if (
                    not self._emitted_early_pause
                    and self._silence_run_ms >= self.config.early_pause_ms
                ):
                    self._emitted_early_pause = True
                    events.append(self._event(VadEventType.EARLY_PAUSE, feats))
                if (
                    not self._emitted_short_pause
                    and self._silence_run_ms >= self.config.short_pause_ms
                ):
                    self._emitted_short_pause = True
                    events.append(self._event(VadEventType.SHORT_PAUSE, feats))
                if self._silence_run_ms >= self.config.long_silence_ms:
                    events.append(self._event(VadEventType.LONG_SILENCE, feats))
                    self._in_speech = False
                    self._emitted_short_pause = False
                    self._emitted_early_pause = False
                    self._silence_run_ms = 0
                    self._hangover_left_ms = 0

        return events

    def process_pcm(self, pcm: np.ndarray | bytes) -> list[VadEvent]:
        events: list[VadEvent] = []
        for frame in iter_frames(pcm, self.frame_samples):
            events.extend(self.process_frame(frame))
        return events

    def endpoint_ms(
        self,
        pcm: np.ndarray | bytes,
        mode: str = "vaanistream",
    ) -> tuple[list[VadEvent], float]:
        """Return events and the wait used to close the user turn.

        Naive mode waits for LONG_SILENCE. VaaniStream can close on SHORT_PAUSE.
        """
        events = self.process_pcm(pcm)
        wait_ms = 0.0
        if mode == "naive":
            target = VadEventType.LONG_SILENCE
        elif mode == "vaanistream_v5":
            target = VadEventType.EARLY_PAUSE
        else:
            target = VadEventType.SHORT_PAUSE
        for event in events:
            if event.type == target:
                if mode == "naive":
                    wait_ms = float(self.config.long_silence_ms)
                elif mode == "vaanistream_v5":
                    wait_ms = float(self.config.early_pause_ms)
                else:
                    wait_ms = float(self.config.short_pause_ms)
                break
            if event.type == VadEventType.LONG_SILENCE:
                wait_ms = float(self.config.long_silence_ms)
                break
        return events, wait_ms

    def _event(self, event_type: VadEventType, feats: FrameFeatures) -> VadEvent:
        return VadEvent(
            type=event_type,
            time_ms=self._time_ms,
            rms=feats.rms,
            zcr=feats.zcr,
            noise_floor=feats.noise_floor,
        )


def events_of_type(events: Iterable[VadEvent], event_type: VadEventType) -> list[VadEvent]:
    return [event for event in events if event.type == event_type]
