# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Round 6 tests: v11 real-time overlapped streaming speech recognition."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import types

import numpy as np
import pytest

from vaanistream.config import SAMPLE_RATE, canonical_mode
from vaanistream.pipeline import NEURAL_VAD_MODES, PipelineMode, VoicePipeline


def test_v11_mode_aliases_and_v10_still_parse() -> None:
    assert canonical_mode("v11") == "vaanistream_v11"
    assert canonical_mode("pipeline_v11") == "vaanistream_v11"
    assert PipelineMode.parse("v11") == PipelineMode.VAANISTREAM_V11
    assert PipelineMode.parse("v10") == PipelineMode.VAANISTREAM_V10


def test_v11_keeps_neural_vad_and_v10_stack() -> None:
    v11 = VoicePipeline(mode="v11", mock=True)
    assert v11.vad_backend == "neural_v4"
    assert PipelineMode.VAANISTREAM_V11 in NEURAL_VAD_MODES
    v9 = VoicePipeline(mode="v9", mock=True)
    assert v9.vad_backend == "signal_processing"
    v9.set_mode("v11")
    assert v9.vad_backend == "neural_v4"
    v9.set_mode("v10")
    assert v9.vad_backend == "neural_v4"


async def test_v11_holds_dropped_filler_hesitation_like_v10() -> None:
    v11 = VoicePipeline(dry_run=True, mode="v11")
    v10 = VoicePipeline(dry_run=True, mode="v10")
    try:
        a = v11._local_turn_decision("order status.")
        b = v10._local_turn_decision("order status.")
        assert a is not None and b is not None
        assert a.complete is False and b.complete is False
        c = v11._local_turn_decision("कल सुबह 9:00 बजे के लिए एक cab book करनी है, airport के लिए।")
        assert c is not None and c.complete is True
    finally:
        await v11.aclose()
        await v10.aclose()


async def test_v11_mock_turn_reports_neural_backend() -> None:
    pipeline = VoicePipeline(dry_run=True, mode="v11")
    try:
        from vaanistream.prompts import PROMPTS

        telemetry = await pipeline.run_prompt_turn(PROMPTS[0], index=0)
        assert telemetry.mode == "vaanistream_v11"
        assert telemetry.vad_backend == "neural_v4"
        assert not telemetry.errors
    finally:
        await pipeline.aclose()


class _FakeSocket:
    """Minimal Saaras stand-in: emits the first segment transcript `delay` s after flush."""

    def __init__(self, delay: float, early_transcript_after_frames: int | None = None) -> None:
        self.delay = delay
        self.early_after = early_transcript_after_frames
        self.frames = 0
        self.sent_at: list[float] = []
        self.flush_at: float | None = None
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.closed = False

    async def send(self, raw: str) -> None:
        payload = json.loads(raw)
        if payload.get("type") == "flush":
            self.flush_at = time.perf_counter()
            asyncio.get_running_loop().call_later(
                self.delay,
                self.queue.put_nowait,
                json.dumps({"type": "data", "data": {"transcript": "final segment"}}),
            )
            return
        self.frames += 1
        self.sent_at.append(time.perf_counter())
        if self.early_after is not None and self.frames == self.early_after:
            self.queue.put_nowait(json.dumps({"type": "data", "data": {"transcript": "early segment"}}))

    async def recv(self) -> str:
        return await self.queue.get()

    async def close(self) -> None:
        self.closed = True


def _install_fake(monkeypatch: pytest.MonkeyPatch, socket: _FakeSocket) -> None:
    module = types.ModuleType("websockets")

    async def connect(*args, **kwargs):
        await asyncio.sleep(0.05)
        return socket

    module.connect = connect  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "websockets", module)


async def test_overlapped_stt_paces_frames_in_real_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from vaanistream.stt_ws import OverlappedStreamingStt

    socket = _FakeSocket(delay=0.2)
    _install_fake(monkeypatch, socket)
    pcm = np.zeros(SAMPLE_RATE, dtype=np.int16)  # 1.0 s of audio
    started = time.perf_counter()
    result = await OverlappedStreamingStt("k").transcribe(pcm, chunk_ms=40)
    # Frames are not burst: the last 40 ms frame goes out about 1 s after capture start.
    assert socket.sent_at[-1] - started >= 0.95
    assert socket.flush_at is not None and socket.flush_at - started >= 0.95
    assert result["transcript"] == "final segment"
    assert 150 <= result["finalize_ms"] <= 400
    assert result["transcript_before_endpoint"] is False
    assert result["transport"] == "websocket-overlapped"
    assert socket.closed


async def test_overlapped_stt_uses_transcript_that_arrived_before_turn_end(monkeypatch: pytest.MonkeyPatch) -> None:
    from vaanistream.stt_ws import OverlappedStreamingStt

    # 2 s of audio; the first segment transcript arrives after 10 frames (0.4 s).
    socket = _FakeSocket(delay=0.3, early_transcript_after_frames=10)
    _install_fake(monkeypatch, socket)
    pcm = np.zeros(SAMPLE_RATE * 2, dtype=np.int16)
    result = await OverlappedStreamingStt("k").transcribe(pcm, chunk_ms=40)
    assert result["transcript"] == "early segment"
    assert result["finalize_ms"] == 0.0
    assert result["transcript_before_endpoint"] is True
