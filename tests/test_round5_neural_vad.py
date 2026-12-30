# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Round 5 tests: 91.10 KB neural voice activity detector runtime and v10 wiring."""

from __future__ import annotations

import asyncio
import builtins
import wave
from pathlib import Path

import numpy as np
import pytest

from vaanistream import neural_vad_runtime as nvr
from vaanistream.audio import silence_pcm
from vaanistream.neural_vad_runtime import (
    MODEL_PATH,
    NeuralStreamingVad,
    NeuralVadRuntime,
    build_voice_activity_detector,
)
from vaanistream.pipeline import PipelineMode, VoicePipeline
from vaanistream.vad import LocalVad, VadEventType

ROOT = Path(__file__).resolve().parents[1]
SPEECH_WAV = ROOT / "results" / "audio_cache" / "hi-IN-eot-booking.wav"


def _speech_16k() -> np.ndarray:
    if not SPEECH_WAV.exists():
        pytest.skip("cached Hindi speech clip not present")
    with wave.open(str(SPEECH_WAV)) as handle:
        rate = handle.getframerate()
        raw = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    samples = raw.astype(np.float32) / 32768.0
    count = int(samples.size * 16000 / rate)
    positions = np.arange(count) * rate / 16000.0
    resampled = np.interp(positions, np.arange(samples.size), samples)
    return np.clip(resampled * 32768.0, -32768, 32767).astype(np.int16)


def test_model_file_is_about_91_kb() -> None:
    assert MODEL_PATH.exists()
    size = MODEL_PATH.stat().st_size
    assert 90_000 <= size <= 95_000
    assert MODEL_PATH.with_suffix(".onnx.json").exists()


def test_streaming_state_continuity_across_chunks() -> None:
    speech = _speech_16k()
    runtime = NeuralVadRuntime()
    whole = runtime.probabilities(speech, reset=True)

    runtime.reset()
    pieces = []
    hop = 320
    cuts = [0, 17 * hop, 64 * hop, speech.size]
    for start, end in zip(cuts[:-1], cuts[1:]):
        chunk = speech[start:end]
        for offset in range(0, (chunk.size // hop) * hop, hop):
            pieces.append(runtime.infer_prob(chunk[offset : offset + hop]))
    pieces = np.asarray(pieces, dtype=np.float32)
    assert pieces.shape == whole.shape
    np.testing.assert_allclose(pieces, whole, atol=1e-6)
    assert runtime.frames_seen == whole.size

    # A reset must reproduce the same sequence from the start.
    runtime.reset()
    again = runtime.probabilities(speech[: 40 * hop], reset=False)
    np.testing.assert_allclose(again, whole[:40], atol=1e-6)
    assert any(np.any(state != 0) for state in runtime.state_snapshot())


def test_pure_silence_gives_low_probability() -> None:
    runtime = NeuralVadRuntime()
    probs = runtime.probabilities(silence_pcm(2000))
    assert probs.size == 100
    assert float(probs.max()) < 0.1
    assert float(probs.mean()) < 0.05


def test_real_speech_clip_gives_high_probability() -> None:
    speech = _speech_16k()
    runtime = NeuralVadRuntime()
    probs = runtime.probabilities(speech)
    assert float(np.mean(probs >= 0.5)) > 0.4
    assert float(probs.max()) > 0.9


def test_neural_streaming_vad_emits_events_on_real_speech() -> None:
    speech = _speech_16k()
    detector = build_voice_activity_detector(prefer_neural=True)
    assert isinstance(detector, NeuralStreamingVad)
    pcm = np.concatenate([silence_pcm(200), speech, silence_pcm(700)])
    events = detector.process_pcm(pcm)
    types = [event.type for event in events]
    assert VadEventType.SPEECH_START in types
    assert VadEventType.SHORT_PAUSE in types


def test_fallback_when_model_file_missing(tmp_path: Path) -> None:
    detector = build_voice_activity_detector(prefer_neural=True, model_path=tmp_path / "missing.onnx")
    assert type(detector) is LocalVad
    assert detector.backend == "signal_processing"


def test_fallback_when_onnxruntime_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("onnxruntime disabled for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert nvr.neural_vad_available() is False
    detector = build_voice_activity_detector(prefer_neural=True)
    assert type(detector) is LocalVad
    assert detector.backend == "signal_processing"


def test_v10_uses_neural_vad_and_earlier_modes_do_not() -> None:
    v10 = VoicePipeline(mode="v10", mock=True)
    v9 = VoicePipeline(mode="v9", mock=True)
    v8 = VoicePipeline(mode="v8", mock=True)
    assert v10.vad_backend == "neural_v4"
    assert v9.vad_backend == "signal_processing"
    assert v8.vad_backend == "signal_processing"
    v9.set_mode("v10")
    assert v9.vad_backend == "neural_v4"
    v9.set_mode("v8")
    assert v9.vad_backend == "signal_processing"


def test_v10_listener_audio_uses_neural_vad_and_backchannel_controller() -> None:
    speech = _speech_16k()

    async def run() -> tuple[dict, dict]:
        pipeline = VoicePipeline(mode="v10", mock=True)
        pipeline._assistant_speaking = True
        quiet = await pipeline.observe_listener_pcm(silence_pcm(400), start_ms=20.0)
        pipeline2 = VoicePipeline(mode="v10", mock=True)
        pipeline2._assistant_speaking = True
        pipeline2.barge_in_controller.reset()
        loud = await pipeline2.observe_listener_pcm(speech[: 16000 * 2], start_ms=20.0)
        return quiet, loud

    quiet, loud = asyncio.run(run())
    assert quiet["vad_backend"] == "neural_v4"
    assert not any(frame["is_speech"] for frame in quiet["frames"])
    assert quiet["actions"] == []
    assert loud["vad_backend"] == "neural_v4"
    assert any(frame["is_speech"] for frame in loud["frames"])
    assert any(action["action"] == "cancel" for action in loud["actions"])
    assert loud["cancelled"] is True

def test_default_model_is_v4_and_falls_back_to_v3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert MODEL_PATH.name == "vad_v4_int8.onnx"
    detector = build_voice_activity_detector(prefer_neural=True)
    assert isinstance(detector, NeuralStreamingVad)
    assert detector.backend == "neural_v4"
    assert detector.runtime.model_path.name == "vad_v4_int8.onnx"
    assert detector.runtime.model_path.stat().st_size == 93_286

    # Version 4 missing: fall back to the version 3 graph.
    monkeypatch.setattr(nvr, "V4_MODEL_PATH", tmp_path / "vad_v4_int8.onnx")
    monkeypatch.setattr(nvr, "_SHARED_RUNTIME", None)
    assert nvr.resolve_default_model_path() == nvr.V3_MODEL_PATH
    fallback_v3 = build_voice_activity_detector(prefer_neural=True)
    assert isinstance(fallback_v3, NeuralStreamingVad)
    assert fallback_v3.backend == "neural_v3"
    assert fallback_v3.runtime.model_path.name == "vad_v3_int8.onnx"

    # Both missing: fall back to the signal-processing detector.
    monkeypatch.setattr(nvr, "V3_MODEL_PATH", tmp_path / "vad_v3_int8.onnx")
    monkeypatch.setattr(nvr, "_SHARED_RUNTIME", None)
    fallback_signal = build_voice_activity_detector(prefer_neural=True)
    assert type(fallback_signal) is LocalVad
    assert fallback_signal.backend == "signal_processing"
    monkeypatch.setattr(nvr, "_SHARED_RUNTIME", None)
