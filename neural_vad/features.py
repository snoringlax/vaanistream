# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Causal 16 kHz log-mel features for streaming voice activity detection.

Each 20 ms hop produces one 40-bin log-mel vector. The 25 ms analysis window
ends at the current hop boundary and looks only at past samples, so a future
frame can never change a past feature vector.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neural_vad.config import (
    FMAX,
    FMIN,
    FRAME_MS,
    HOP_LENGTH,
    LOG_EPS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    WIN_LENGTH,
)


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def hann_periodic(length: int) -> np.ndarray:
    """Periodic Hann window, matching ``torch.hann_window(..., periodic=True)``."""
    n = np.arange(length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(length))).astype(np.float32)


def mel_filterbank(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    n_freqs = n_fft // 2 + 1
    fft_hz = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_min = float(hz_to_mel(fmin))
    mel_max = float(hz_to_mel(fmax))
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = np.asarray(mel_to_hz(mel_points), dtype=np.float64)
    filters = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        up = (fft_hz - left) / max(center - left, 1e-12)
        down = (right - fft_hz) / max(right - center, 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(up, down))
        enorm = 2.0 / max(hz_points[i + 2] - hz_points[i], 1e-12)
        filters[i] *= enorm
    return filters.astype(np.float32)


def as_float_mono(pcm: np.ndarray | bytes) -> np.ndarray:
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return samples
    array = np.asarray(pcm)
    if array.ndim > 1:
        array = array.mean(axis=-1)
    if array.dtype == np.int16:
        return array.astype(np.float32) / 32768.0
    return array.astype(np.float32).reshape(-1)


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = SAMPLE_RATE
    frame_ms: int = FRAME_MS
    hop_length: int = HOP_LENGTH
    win_length: int = WIN_LENGTH
    n_fft: int = N_FFT
    n_mels: int = N_MELS
    fmin: float = FMIN
    fmax: float = FMAX

    @property
    def left_context(self) -> int:
        return self.win_length - self.hop_length


class CausalLogMel:
    """Batch and streaming causal log-mel extractor."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self.window = hann_periodic(self.config.win_length)
        self.filters = mel_filterbank(
            sample_rate=self.config.sample_rate,
            n_fft=self.config.n_fft,
            n_mels=self.config.n_mels,
            fmin=self.config.fmin,
            fmax=self.config.fmax,
        )
        self._stream_tail = np.zeros(self.config.left_context, dtype=np.float32)

    def reset(self) -> None:
        self._stream_tail = np.zeros(self.config.left_context, dtype=np.float32)

    def _frame_to_logmel(self, window_samples: np.ndarray) -> np.ndarray:
        framed = window_samples.astype(np.float32) * self.window
        if framed.size < self.config.n_fft:
            padded = np.zeros(self.config.n_fft, dtype=np.float32)
            padded[: framed.size] = framed
            framed = padded
        spectrum = np.fft.rfft(framed, n=self.config.n_fft)
        power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
        mel = self.filters @ power
        return np.log(np.maximum(mel, LOG_EPS)).astype(np.float32)

    def extract(self, pcm: np.ndarray | bytes) -> np.ndarray:
        """Return log-mel frames with shape ``[n_frames, n_mels]``."""
        wav = as_float_mono(pcm)
        hop = self.config.hop_length
        win = self.config.win_length
        n_frames = int(wav.size // hop)
        if n_frames <= 0:
            return np.zeros((0, self.config.n_mels), dtype=np.float32)
        usable = wav[: n_frames * hop]
        padded = np.concatenate(
            [np.zeros(self.config.left_context, dtype=np.float32), usable]
        )
        frames = np.empty((n_frames, self.config.n_mels), dtype=np.float32)
        for index in range(n_frames):
            start = index * hop
            frames[index] = self._frame_to_logmel(padded[start : start + win])
        return frames

    def process_frame(self, frame: np.ndarray | bytes) -> np.ndarray:
        """Consume one hop of PCM and return a single log-mel vector."""
        hop_samples = as_float_mono(frame)
        hop = self.config.hop_length
        if hop_samples.size < hop:
            padded = np.zeros(hop, dtype=np.float32)
            padded[: hop_samples.size] = hop_samples
            hop_samples = padded
        elif hop_samples.size > hop:
            hop_samples = hop_samples[:hop]
        window_samples = np.concatenate([self._stream_tail, hop_samples])
        self._stream_tail = window_samples[-self.config.left_context :].copy()
        return self._frame_to_logmel(window_samples)

    def stream_extract(self, pcm: np.ndarray | bytes) -> np.ndarray:
        wav = as_float_mono(pcm)
        hop = self.config.hop_length
        n_frames = int(wav.size // hop)
        self.reset()
        frames = np.empty((n_frames, self.config.n_mels), dtype=np.float32)
        for index in range(n_frames):
            start = index * hop
            frames[index] = self.process_frame(wav[start : start + hop])
        return frames


def extract_logmel(pcm: np.ndarray | bytes, config: FeatureConfig | None = None) -> np.ndarray:
    return CausalLogMel(config).extract(pcm)


def frame_energy_labels(
    pcm: np.ndarray | bytes,
    hop_length: int = HOP_LENGTH,
    percentile: float = 35.0,
    min_rms: float = 0.012,
) -> np.ndarray:
    """Oracle-style frame labels from clean-speech energy.

    Labels are computed on the clean waveform *before* noise mixing so the
    target is whether the talker is active, not whether the mixture is loud.
    """
    wav = as_float_mono(pcm)
    n_frames = int(wav.size // hop_length)
    if n_frames <= 0:
        return np.zeros((0,), dtype=np.float32)
    frames = wav[: n_frames * hop_length].reshape(n_frames, hop_length)
    rms = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-12)
    floor = max(min_rms, float(np.percentile(rms, percentile)) * 0.6)
    labels = (rms >= floor).astype(np.float32)
    # Fill 1-frame holes so brief closures inside a syllable stay speech.
    if n_frames >= 3:
        holes = (labels[1:-1] == 0) & (labels[:-2] == 1) & (labels[2:] == 1)
        labels[1:-1][holes] = 1.0
    return labels
