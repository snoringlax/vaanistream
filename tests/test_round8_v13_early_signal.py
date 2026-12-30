# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Round 8 tests: v13 early speech_end at the acoustic end of speech, 60 ms commit boundary."""

import asyncio
import json
import sys
import time
import types

import numpy as np

from vaanistream.config import canonical_mode
from vaanistream.pipeline import (
    PipelineMode,
    V13_COMMIT_GUARD_MS,
    V13_SIGNAL_LEAD_MS,
    VoicePipeline,
)
from vaanistream.stt_realtime import RealtimeEndpointStt

SR = 16000


class FakeSocket:
    """Records client events with arrival times and replays scripted server events."""

    def __init__(self, script):
        self.script = script  # list of (delay_after_speech_end_s, payload)
        self.sent = []
        self.started = time.perf_counter()
        self.speech_end_at = None
        self.queue: asyncio.Queue = asyncio.Queue()
        self.closed = False

    async def send(self, raw):
        payload = json.loads(raw)
        now = time.perf_counter()
        self.sent.append((now, payload.get("event"), payload))
        if payload.get("event") == "speech_end" and self.speech_end_at is None:
            self.speech_end_at = now
            for delay, message in self.script:
                asyncio.get_running_loop().call_later(delay, self.queue.put_nowait, json.dumps(message))

    async def recv(self):
        return await self.queue.get()

    async def close(self):
        self.closed = True


def run_realtime(script, *, endpoint_ms, lead_ms=0.0, guard_ms=0.0, decide=None, duration_ms=1000):
    holder = {}

    async def connect(*_a, **_k):
        holder["ws"] = FakeSocket(script)
        return holder["ws"]

    fake_module = types.SimpleNamespace(connect=connect)
    previous = sys.modules.get("websockets")
    sys.modules["websockets"] = fake_module

    async def go():
        pcm = np.zeros(int(SR * duration_ms / 1000), dtype=np.int16)
        client = RealtimeEndpointStt("test-key")
        started = time.perf_counter()
        result = await client.transcribe(
            pcm,
            language_code="hi-IN",
            endpoint_ms=endpoint_ms,
            decide=decide,
            chunk_ms=40,
            timeout_s=1.5,
            signal_lead_ms=lead_ms,
            commit_guard_ms=guard_ms,
        )
        return result, started

    try:
        result, started = asyncio.run(go())
    finally:
        if previous is None:
            sys.modules.pop("websockets", None)
        else:
            sys.modules["websockets"] = previous
    ws = holder["ws"]
    signal = next(t for t, event, _ in ws.sent if event == "speech_end")
    result["_signal_after_start_ms"] = (signal - started) * 1000.0
    audio = [p for _, event, p in ws.sent if event == "audio_input"]
    import base64

    result["_audio_bytes"] = sum(len(base64.b64decode(p["audio"])) for p in audio)
    return result


def decide_factory(mapping):
    def decide(text):
        return mapping.get(text)

    return decide


class D:
    def __init__(self, complete, source):
        self.complete = complete
        self.source = source


COMPLETE = D(True, "turn-detector-v2:imperative")
HOLD = D(False, "turn-detector-v2:floor-holding:hesitation")


def test_v13_mode_aliases_and_v12_still_parse() -> None:
    assert canonical_mode("v13") == "vaanistream_v13"
    assert canonical_mode("pipeline_v13") == "vaanistream_v13"
    assert PipelineMode.parse("v13") == PipelineMode.VAANISTREAM_V13
    assert PipelineMode.parse("v12") == PipelineMode.VAANISTREAM_V12


def test_v13_uses_v4_detector_and_keeps_60ms_boundary() -> None:
    v13 = VoicePipeline(mode="v13", mock=True)
    assert v13.vad_backend == "neural_v4"
    assert v13.vad.config.early_pause_ms == 60
    assert V13_SIGNAL_LEAD_MS == 60
    assert V13_COMMIT_GUARD_MS == 0
    v12 = VoicePipeline(mode="v12", mock=True)
    v12.set_mode("v13")
    assert v12.vad_backend == "neural_v4"
    assert v12.vad.config.early_pause_ms == 60
    v12.set_mode("v11")
    assert v12.vad_backend == "neural_v4"
    assert v12.vad.config.early_pause_ms == 90
    v11 = VoicePipeline(mode="v11", mock=True)
    v11.set_mode("v13")
    assert v11.vad_backend == "neural_v4"
    assert v11.vad.config.early_pause_ms == 60


def test_v13_local_decisions_match_v12() -> None:
    v13 = VoicePipeline(mode="v13", mock=True)
    for text in (
        "कल सुबह नौ बजे के लिए एक कैब बुक करनी है एयरपोर्ट के लिए",
        "what is my account balance?",
    ):
        decision = v13._local_turn_decision(text)
        assert decision is not None and decision.complete, text
    for text in ("भाई Redis और Memcast में, मतलब", "I wanted to ask about my refund, umm...", "order status."):
        decision = v13._local_turn_decision(text)
        assert decision is not None and not decision.complete, text


def test_v12_signal_waits_for_next_frame_boundary() -> None:
    # Endpoint at 610 ms falls inside the 600-640 ms frame, so v12 sends speech_end
    # only when the next frame starts, about 30 ms late.
    result = run_realtime(
        [(0.05, {"event": "transcript.partial", "text": "done"})],
        endpoint_ms=610,
        decide=decide_factory({"done": COMPLETE}),
    )
    assert result["_signal_after_start_ms"] >= 635


def test_v13_signal_is_sent_at_the_acoustic_end_inside_a_frame() -> None:
    result = run_realtime(
        [(0.05, {"event": "transcript.partial", "text": "done"})],
        endpoint_ms=610,
        lead_ms=60,
        decide=decide_factory({"done": COMPLETE}),
    )
    # Acoustic end is 550 ms, inside the 520-560 ms frame.
    assert 545 <= result["_signal_after_start_ms"] <= 575
    assert result["signal_lead_ms"] == 60
    # All audio, including the tail after speech_end, is still streamed.
    assert result["_audio_bytes"] == int(SR * 1.0) * 2


def test_v13_completion_before_boundary_commits_at_boundary_not_earlier() -> None:
    # Complete interim arrives ~30 ms after the acoustic end, before the 60 ms boundary.
    result = run_realtime(
        [(0.03, {"event": "transcript.partial", "text": "done"})],
        endpoint_ms=600,
        lead_ms=60,
        decide=decide_factory({"done": COMPLETE}),
    )
    assert result["stt_choice"] == "partial-complete-early"
    assert result["latency_ms"] < 5.0  # committed at the endpoint, never before it
    assert result["transcript"] == "done"


def test_v13_early_completion_beats_later_final() -> None:
    result = run_realtime(
        [
            (0.02, {"event": "transcript.partial", "text": "done"}),
            (0.30, {"event": "transcript.final", "text": "done."}),
        ],
        endpoint_ms=600,
        lead_ms=60,
        decide=decide_factory({"done": COMPLETE, "done.": COMPLETE}),
    )
    assert result["stt_choice"] == "partial-complete-early"
    assert result["latency_ms"] < 5.0


def test_v13_completion_cue_before_acoustic_end_is_ignored() -> None:
    # A completion-looking partial that arrives before speech_end is not trusted.
    result = run_realtime(
        [
            (-0.0, {"event": "transcript.partial", "text": "mid clause"}),
            (0.25, {"event": "transcript.final", "text": "done."}),
        ],
        endpoint_ms=600,
        lead_ms=60,
        decide=decide_factory({"mid clause": None, "done.": COMPLETE}),
    )
    assert result["transcript"] == "done."
    assert result["latency_ms"] >= 150


def test_v13_hesitation_hold_before_boundary_is_kept_over_later_final() -> None:
    result = run_realtime(
        [
            (0.03, {"event": "transcript.partial", "text": "matlab"}),
            (0.25, {"event": "transcript.final", "text": "done."}),
        ],
        endpoint_ms=600,
        lead_ms=60,
        decide=decide_factory({"matlab": HOLD, "done.": COMPLETE}),
    )
    assert result["stt_choice"] == "partial-hold"
    assert result["transcript"] == "matlab"


def test_v13_commit_guard_only_shortens_boundary_for_completions() -> None:
    complete = run_realtime(
        [(0.01, {"event": "transcript.partial", "text": "done"})],
        endpoint_ms=600,
        lead_ms=60,
        guard_ms=20,
        decide=decide_factory({"done": COMPLETE}),
    )
    # Boundary moves from 60 ms to 40 ms after the acoustic end.
    # Speech-recognition wait is measured from the endpoint: -20 ms means the
    # commit happened 40 ms after the acoustic end instead of 60 ms.
    assert -25.0 <= complete["latency_ms"] <= -15.0
    hold = run_realtime(
        [(0.005, {"event": "transcript.partial", "text": "matlab"})],
        endpoint_ms=600,
        lead_ms=60,
        guard_ms=20,
        decide=decide_factory({"matlab": HOLD}),
    )
    assert hold["stt_choice"] == "partial-hold"


def test_v13_mock_turn_reports_v4_backend() -> None:
    async def run() -> None:
        pipeline = VoicePipeline(dry_run=True, mode="v13")
        try:
            telemetry = await pipeline.run_prompt_turn(
                {
                    "id": "hi-IN-eot-redis",
                    "text": "भाई radius और memcast में क्या difference है?",
                    "language": "hi-IN",
                    "eot": True,
                }
            )
            assert telemetry.mode == "vaanistream_v13"
            assert telemetry.vad_backend == "neural_v4"
            assert telemetry.vad_ms == 60.0
        finally:
            await pipeline.aclose()

    asyncio.run(run())
