# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""PCM helpers and synthetic 16 kHz frames for VAD and dry-run turns."""

from __future__ import annotations

import io
import wave
from typing import Iterable

import numpy as np

from vaanistream.config import FRAME_MS, SAMPLE_RATE

FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000


def as_int16(pcm: np.ndarray | bytes | bytearray | memoryview) -> np.ndarray:
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        return np.frombuffer(pcm, dtype=np.int16).copy()
    array = np.asarray(pcm)
    if array.dtype == np.int16:
        return array.reshape(-1)
    if np.issubdtype(array.dtype, np.floating):
        clipped = np.clip(array.astype(np.float32), -1.0, 1.0)
        return (clipped * 32767.0).astype(np.int16)
    return array.astype(np.int16).reshape(-1)


def as_float32(pcm: np.ndarray | bytes) -> np.ndarray:
    samples = as_int16(pcm).astype(np.float32)
    return samples / 32768.0


def iter_frames(
    pcm: np.ndarray | bytes,
    frame_samples: int = FRAME_SAMPLES,
) -> Iterable[np.ndarray]:
    samples = as_int16(pcm)
    if samples.size == 0:
        return
    usable = (samples.size // frame_samples) * frame_samples
    if usable == 0:
        padded = np.zeros(frame_samples, dtype=np.int16)
        padded[: samples.size] = samples
        yield padded
        return
    framed = samples[:usable].reshape(-1, frame_samples)
    for frame in framed:
        yield frame.copy()
    remainder = samples[usable:]
    if remainder.size:
        padded = np.zeros(frame_samples, dtype=np.int16)
        padded[: remainder.size] = remainder
        yield padded


def silence_pcm(duration_ms: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    n = max(0, int(sample_rate * duration_ms / 1000))
    return np.zeros(n, dtype=np.int16)


def tone_pcm(
    duration_ms: int,
    freq_hz: float = 180.0,
    amplitude: float = 0.35,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    n = max(0, int(sample_rate * duration_ms / 1000))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    wave_f = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    # Light harmonic content so ZCR looks more like voiced speech than a pure click.
    wave_f += 0.08 * amplitude * np.sin(2.0 * np.pi * freq_hz * 2.0 * t)
    return as_int16(wave_f)


def speech_pause_pcm(
    speech_ms: int = 640,
    pause_ms: int = 200,
    tail_speech_ms: int = 0,
    freq_hz: float = 180.0,
) -> np.ndarray:
    parts = [silence_pcm(80), tone_pcm(speech_ms, freq_hz=freq_hz), silence_pcm(pause_ms)]
    if tail_speech_ms:
        parts.append(tone_pcm(tail_speech_ms, freq_hz=freq_hz + 20.0))
        parts.append(silence_pcm(pause_ms))
    return np.concatenate(parts)


def pcm_to_wav_bytes(pcm: np.ndarray | bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    samples = as_int16(pcm)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


def wav_bytes_to_pcm(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as handle:
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
        channels = handle.getnchannels()
        width = handle.getsampwidth()
    if width != 2:
        raise ValueError(f"expected 16-bit WAV, got sample width {width}")
    pcm = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return pcm, sample_rate


def tone_wav_bytes(duration_ms: int = 240, freq_hz: float = 220.0) -> bytes:
    return pcm_to_wav_bytes(tone_pcm(duration_ms, freq_hz=freq_hz, amplitude=0.2))
