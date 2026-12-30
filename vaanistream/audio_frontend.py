# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Sub-millisecond streaming 16 kHz audio front-end for noisy Indian environments.

The front-end processes 20 ms slices causally and keeps state between slices so
there are no clicks at slice boundaries:

1. Second-order high-pass filter at 80 Hz removes ceiling-fan, air-conditioner
   and microphone rumble.
2. Lightweight spectral-floor noise suppression: a 32 ms square-root Hann
   window with 50 percent overlap (the previous 10 ms plus the new 20 ms),
   decision-directed a-priori signal-to-noise estimation, a Wiener gain with a
   gain floor, and overlap-add. Output is delayed by one 10 ms hop (10 ms
   algorithmic latency) so every window is fully overlap-added.
3. Adaptive automatic gain control that levels speech toward a target loudness
   using a speech-gated level estimate, with a look-ahead peak limiter so loud
   bursts never clip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SAMPLE_RATE = 16_000
SLICE_SAMPLES = 320  # 20 ms
HOP = 160  # 10 ms
FFT = 320  # 20 ms analysis window, 10 ms hop (50 percent overlap)
EPS = 1e-10


def _highpass_biquad(cutoff_hz: float, sample_rate: int, q: float = math.sqrt(0.5)) -> tuple[np.ndarray, np.ndarray]:
    w0 = 2.0 * math.pi * cutoff_hz / sample_rate
    alpha = math.sin(w0) / (2.0 * q)
    cos_w0 = math.cos(w0)
    b = np.array([(1 + cos_w0) / 2, -(1 + cos_w0), (1 + cos_w0) / 2])
    a = np.array([1 + alpha, -2 * cos_w0, 1 - alpha])
    return b / a[0], a / a[0]


class StreamingHighPass:
    """Stateful second-order high-pass (transposed direct form II)."""

    def __init__(self, cutoff_hz: float = 80.0, sample_rate: int = SAMPLE_RATE) -> None:
        self.b, self.a = _highpass_biquad(cutoff_hz, sample_rate)
        self.z1 = 0.0
        self.z2 = 0.0

    def reset(self) -> None:
        self.z1 = 0.0
        self.z2 = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter

        y, z = lfilter(self.b, self.a, np.asarray(x, dtype=np.float64), zi=np.array([self.z1, self.z2]))
        self.z1, self.z2 = float(z[0]), float(z[1])
        return y


class StreamingSpectralSuppressor:
    """Causal Wiener suppression with minimum-statistics noise floor tracking."""

    def __init__(
        self,
        gain_floor_db: float = -14.0,
        noise_window_frames: int = 150,
        dd_alpha: float = 0.98,
    ) -> None:
        self.window = np.sqrt(np.hanning(FFT + 1)[:FFT]).astype(np.float64)
        # Periodic sqrt-Hann at 50% overlap sums to 1; renormalize for the symmetric variant.
        acc = np.zeros(FFT)
        for k in range(FFT // HOP):
            acc += np.roll(self.window ** 2, k * HOP)
        self.window /= math.sqrt(float(acc.mean()))
        self.gain_floor = 10 ** (gain_floor_db / 20.0)
        self.noise_window = noise_window_frames
        self.dd_alpha = dd_alpha
        self.reset()

    def reset(self) -> None:
        bins = FFT // 2 + 1
        self._prev_tail = np.zeros(HOP)
        self._ola = np.zeros(FFT)
        self._noise = None
        self._ring = np.zeros((self.noise_window, FFT // 2 + 1))
        self._ring_pos = 0
        self._ring_count = 0
        self._prev_gain_power = np.zeros(bins)
        self._prev_post = np.ones(bins)
        self._frames = 0
        self._primed = False

    def _track_noise(self, power: np.ndarray) -> np.ndarray:
        # Ring buffer of recent power spectra; minimum statistics over ~1.5 s.
        self._ring[self._ring_pos] = power
        self._ring_pos = (self._ring_pos + 1) % self.noise_window
        self._ring_count = min(self._ring_count + 1, self.noise_window)
        if self._noise is None:
            self._noise = power.copy()
        else:
            minimum = np.min(self._ring[: self._ring_count], axis=0)
            # Minimum statistics underestimate the mean noise power; compensate.
            candidate = minimum * 1.5
            # Follow drops quickly, rises slowly, so speech does not become "noise".
            rising = self._noise + 0.05 * (candidate - self._noise)
            self._noise = np.where(candidate < self._noise, candidate, rising)
        return np.maximum(self._noise, EPS)

    def _process_hop(self, hop: np.ndarray) -> np.ndarray:
        frame = np.concatenate([self._prev_tail, hop])
        self._prev_tail = hop.copy()
        spec = np.fft.rfft(frame * self.window)
        power = spec.real ** 2 + spec.imag ** 2
        noise = self._track_noise(power)
        post = power / noise
        priori = self.dd_alpha * self._prev_gain_power * self._prev_post + (1 - self.dd_alpha) * np.maximum(post - 1.0, 0.0)
        priori = np.maximum(priori, 1e-3)
        gain = priori / (1.0 + priori)
        # Mild over-subtraction when the frame is noise dominated.
        gain = np.where(post < 1.5, gain * 0.8, gain)
        gain = np.maximum(gain, self.gain_floor)
        # Smooth gain across neighbouring bins to limit musical noise.
        smooth = gain.copy()
        smooth[1:-1] = 0.25 * gain[:-2] + 0.5 * gain[1:-1] + 0.25 * gain[2:]
        gain = smooth
        self._prev_gain_power = gain ** 2
        self._prev_post = post
        out = np.fft.irfft(spec * gain, n=FFT) * self.window
        self._ola += out
        emitted = self._ola[:HOP].copy()
        self._ola = np.concatenate([self._ola[HOP:], np.zeros(HOP)])
        self._frames += 1
        return emitted

    def process(self, x: np.ndarray) -> np.ndarray:
        """Process one 20 ms slice; returns 20 ms delayed by one 10 ms hop."""
        outputs = []
        for start in range(0, x.shape[0], HOP):
            hop = x[start : start + HOP]
            if hop.shape[0] < HOP:
                hop = np.concatenate([hop, np.zeros(HOP - hop.shape[0])])
            emitted = self._process_hop(hop)
            if not self._primed:
                # First hop only filled the analysis window; start emitting after it.
                self._primed = True
                self._pending_skip = True
                outputs.append(None)
                continue
            outputs.append(emitted)
        result = np.zeros(x.shape[0])
        pos = 0
        for item in outputs:
            if item is None:
                # Output the zeros for the first hop (algorithmic delay).
                pos += HOP
                continue
            result[pos : pos + HOP] = item[: max(0, min(HOP, x.shape[0] - pos))]
            pos += HOP
        return result


@dataclass
class AgcConfig:
    target_rms_dbfs: float = -20.0
    max_gain_db: float = 30.0
    min_gain_db: float = -20.0
    attack_ms: float = 60.0
    release_ms: float = 400.0
    limiter_ceiling: float = 0.95
    noise_margin_db: float = 9.0


class StreamingAgc:
    """Speech-gated automatic gain control with a look-ahead soft limiter."""

    def __init__(self, config: AgcConfig | None = None) -> None:
        self.config = config or AgcConfig()
        self.reset()

    def reset(self) -> None:
        self.gain_db = 0.0
        self.speech_level_db = None
        self.noise_floor_db = None
        self._prev_limiter_gain = 1.0
        self._lookahead = np.zeros(HOP)

    def process(self, x: np.ndarray, speech_hint: bool | None = None) -> np.ndarray:
        cfg = self.config
        rms = float(np.sqrt(np.mean(x * x) + EPS))
        level_db = 20 * math.log10(rms + EPS)
        if self.noise_floor_db is None:
            self.noise_floor_db = level_db
        else:
            # Fast down, slow up: tracks the background level between words.
            rate = 0.3 if level_db < self.noise_floor_db else 0.01
            self.noise_floor_db += rate * (level_db - self.noise_floor_db)
        is_speech = speech_hint if speech_hint is not None else level_db > self.noise_floor_db + cfg.noise_margin_db
        if is_speech:
            if self.speech_level_db is None:
                self.speech_level_db = level_db
            else:
                self.speech_level_db += 0.15 * (level_db - self.speech_level_db)
        desired = self.gain_db
        if self.speech_level_db is not None:
            desired = cfg.target_rms_dbfs - self.speech_level_db
        desired = min(cfg.max_gain_db, max(cfg.min_gain_db, desired))
        if is_speech or self.speech_level_db is not None:
            tau = cfg.attack_ms if desired < self.gain_db else cfg.release_ms
            coeff = math.exp(-20.0 / tau)
            self.gain_db = coeff * self.gain_db + (1 - coeff) * desired
        gained = x * (10 ** (self.gain_db / 20.0))
        return self._limit(gained)

    def _limit(self, x: np.ndarray) -> np.ndarray:
        ceiling = self.config.limiter_ceiling
        # Look ahead 10 ms: hold back the previous half slice, inspect current.
        buf = np.concatenate([self._lookahead, x])
        self._lookahead = buf[-HOP:].copy()
        out_len = buf.shape[0] - HOP
        out = buf[:out_len].copy()
        peak_future = float(np.max(np.abs(buf))) if buf.size else 0.0
        target_gain = 1.0 if peak_future <= ceiling else ceiling / peak_future
        start_gain = self._prev_limiter_gain
        if target_gain < start_gain:
            ramp = np.linspace(start_gain, target_gain, out_len)
        else:
            # recover smoothly
            end_gain = start_gain + 0.5 * (target_gain - start_gain)
            ramp = np.linspace(start_gain, end_gain, out_len)
            target_gain = end_gain
        out *= ramp
        self._prev_limiter_gain = float(target_gain)
        # Safety hard clip only for numerical edge cases.
        np.clip(out, -0.999, 0.999, out=out)
        return out


@dataclass
class StreamingAudioFrontend:
    enable_highpass: bool = True
    enable_suppression: bool = True
    enable_agc: bool = True
    highpass_hz: float = 80.0
    highpass: StreamingHighPass = field(init=False)
    suppressor: StreamingSpectralSuppressor = field(init=False)
    agc: StreamingAgc = field(init=False)

    def __post_init__(self) -> None:
        self.highpass = StreamingHighPass(self.highpass_hz)
        self.suppressor = StreamingSpectralSuppressor()
        self.agc = StreamingAgc()

    def reset(self) -> None:
        self.highpass.reset()
        self.suppressor.reset()
        self.agc.reset()

    def process_slice(self, pcm: np.ndarray) -> np.ndarray:
        x = np.asarray(pcm, dtype=np.float64).reshape(-1)
        if self.enable_highpass:
            x = self.highpass.process(x)
        if self.enable_suppression:
            x = self.suppressor.process(x)
        if self.enable_agc:
            x = self.agc.process(x)
        return x

    def process(self, pcm: np.ndarray, slice_samples: int = SLICE_SAMPLES) -> np.ndarray:
        x = np.asarray(pcm, dtype=np.float64).reshape(-1)
        self.reset()
        out = [self.process_slice(x[i : i + slice_samples]) for i in range(0, x.shape[0], slice_samples)]
        return np.concatenate(out) if out else np.zeros(0)

    @property
    def algorithmic_latency_ms(self) -> float:
        return 10.0 if self.enable_suppression else 0.0


def highpass_rms_agc(pcm: np.ndarray) -> np.ndarray:
    """Baseline C: high-pass plus plain root-mean-square automatic gain control."""
    fe = StreamingAudioFrontend(enable_suppression=False)
    return fe.process(pcm)


def peak_normalize(pcm: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Baseline B: fixed-gain peak normalization of the whole clip."""
    x = np.asarray(pcm, dtype=np.float64).reshape(-1)
    m = float(np.max(np.abs(x))) if x.size else 0.0
    if m <= EPS:
        return x
    return x * (peak / m)
