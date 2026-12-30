# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Open-source speech loading, synthetic mixtures, and on-the-fly augmentation.

Supports:
  * labeled voice activity data from LibriVAD/LibriVAD
  * Indian speech from ARTPARK-IISc/Vaani, ai4bharat/kathbath, and
    sorika-labs/vaani-v3-dataset
  * noise and room impulse responses from MUSAN, OpenSLR RIRs, and DEMAND
  * local folders of wav / flac files
  * a fast ``synthetic`` mode that never downloads audio
"""

from __future__ import annotations

import json
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from neural_vad.config import AVA_SPEECH_LABELS, HF_DATASETS, HOP_LENGTH, SAMPLE_RATE
from neural_vad.features import as_float_mono, extract_logmel, frame_energy_labels

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}
NON_SPEECH_DIR_NAMES = {"noise", "musan", "rir", "rirs", "demand", "eval", "rir_noise"}
SPEECH_LABELS = {
    "speech",
    "1",
    "true",
    "spk",
    "voice",
    "clean_speech",
    "speech_with_music",
    "speech_with_noise",
}
NONSPEECH_LABELS = {
    "0",
    "false",
    "silence",
    "nonspeech",
    "non_speech",
    "no_speech",
    "noise",
}
LANGUAGE_ALIASES = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "hi": "hi",
    "hin": "hi",
    "hindi": "hi",
    "hinglish": "hinglish",
    "ta": "ta",
    "tamil": "ta",
    "te": "te",
    "telugu": "te",
    "bn": "bn",
    "bengali": "bn",
    "mr": "mr",
    "marathi": "mr",
    "gu": "gu",
    "gujarati": "gu",
    "kn": "kn",
    "kannada": "kn",
    "ml": "ml",
    "malayalam": "ml",
    "pa": "pa",
    "punjabi": "pa",
}


class LruArrayCache:
    """Tiny LRU cache so noise / impulse-response files cannot pin all of RAM."""

    def __init__(self, max_items: int = 32) -> None:
        self.max_items = max(1, int(max_items))
        self._data: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any | None:
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: Any, value: Any) -> Any:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)
        return value

    def __contains__(self, key: Any) -> bool:
        return key in self._data


def is_speech_label(label: str) -> bool:
    key = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    if key in NONSPEECH_LABELS or key.startswith("no_"):
        return False
    if key in SPEECH_LABELS:
        return True
    mapped = AVA_SPEECH_LABELS.get(str(label).strip().upper())
    if mapped is not None:
        return bool(mapped)
    return "speech" in key and "no_speech" not in key


def infer_language(path: str | Path | None, fallback: str = "unknown") -> str:
    if path is None:
        return fallback
    for part in Path(path).parts:
        key = part.lower().replace("-", "_")
        if key in LANGUAGE_ALIASES:
            return LANGUAGE_ALIASES[key]
        for alias, language in LANGUAGE_ALIASES.items():
            if key.startswith(alias + "_") or key.endswith("_" + alias):
                return language
    return fallback


def infer_snr_db(path: str | Path | None) -> float | None:
    if path is None:
        return None
    text = str(path).lower().replace("-", "_")
    for token in Path(path).parts:
        lowered = token.lower().replace("-", "_")
        if "snr" in lowered:
            digits = "".join(ch if ch.isdigit() or ch in ".-" else " " for ch in lowered)
            for piece in digits.split():
                try:
                    return float(piece)
                except ValueError:
                    continue
        if lowered in {"clean", "snr_clean"}:
            return 99.0
    if "clean" in text and "snr" not in text:
        return None
    return None


def snr_bucket(snr_db: float | None) -> str:
    if snr_db is None or (isinstance(snr_db, float) and np.isnan(snr_db)):
        return "unknown"
    if snr_db >= 40:
        return "clean"
    edges = [(-100.0, 0.0, "<0 dB"), (0.0, 5.0, "0-5 dB"), (5.0, 10.0, "5-10 dB"), (10.0, 20.0, "10-20 dB")]
    for low, high, name in edges:
        if low <= snr_db < high:
            return name
    return ">=20 dB"


def chunk_waveform(
    wav: np.ndarray,
    labels: np.ndarray | None = None,
    max_seconds: float = 8.0,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[np.ndarray, np.ndarray | None]]:
    wav = as_float_mono(wav)
    max_samples = max(HOP_LENGTH * 8, int(max_seconds * sample_rate))
    if wav.size <= max_samples:
        return [(wav, labels)]
    chunks: list[tuple[np.ndarray, np.ndarray | None]] = []
    hop = max_samples
    for start in range(0, wav.size, hop):
        piece = wav[start : start + hop]
        if piece.size < HOP_LENGTH * 8:
            break
        piece_labels = None
        if labels is not None:
            frame_start = start // HOP_LENGTH
            frame_end = frame_start + piece.size // HOP_LENGTH
            piece_labels = labels[frame_start:frame_end]
        chunks.append((piece, piece_labels))
    return chunks or [(wav, labels)]


def resample_linear(wav: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    wav = as_float_mono(wav)
    if orig_sr == target_sr or wav.size == 0:
        return wav.astype(np.float32)
    duration = wav.size / float(orig_sr)
    target_n = max(1, int(round(duration * target_sr)))
    src_x = np.linspace(0.0, 1.0, wav.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, target_n, endpoint=False)
    return np.interp(dst_x, src_x, wav.astype(np.float64)).astype(np.float32)


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    path = Path(path)
    try:
        import soundfile as sf

        wav, sample_rate = sf.read(str(path), always_2d=False)
        return resample_linear(np.asarray(wav), int(sample_rate), target_sr)
    except Exception:
        from scipy.io import wavfile

        sample_rate, wav = wavfile.read(str(path))
        return resample_linear(np.asarray(wav), int(sample_rate), target_sr)


def list_audio_files(root: str | Path | None) -> list[Path]:
    if root is None:
        return []
    root_path = Path(root)
    if not root_path.exists():
        return []
    files = [
        path
        for path in root_path.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES
    ]
    files.sort()
    return files


def peak_normalize(wav: np.ndarray, peak: float = 0.95) -> np.ndarray:
    wav = as_float_mono(wav)
    max_abs = float(np.max(np.abs(wav))) if wav.size else 0.0
    if max_abs < 1e-8:
        return wav
    return (wav * (peak / max_abs)).astype(np.float32)


def rms(wav: np.ndarray) -> float:
    wav = as_float_mono(wav)
    if wav.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(wav)) + 1e-12))


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    speech = as_float_mono(speech)
    noise = as_float_mono(noise)
    if noise.size == 0:
        return speech
    if noise.size < speech.size:
        repeats = int(math.ceil(speech.size / noise.size))
        noise = np.tile(noise, repeats)
    noise = noise[: speech.size]
    speech_rms = rms(speech)
    noise_rms = rms(noise)
    if speech_rms < 1e-8 or noise_rms < 1e-8:
        return speech
    target_noise_rms = speech_rms / (10.0 ** (snr_db / 20.0))
    scaled = noise * (target_noise_rms / noise_rms)
    mixed = speech + scaled
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def apply_rir(wav: np.ndarray, rir: np.ndarray) -> np.ndarray:
    wav = as_float_mono(wav)
    rir = as_float_mono(rir)
    if rir.size == 0:
        return wav
    rir = rir / (np.max(np.abs(rir)) + 1e-8)
    wet = np.convolve(wav, rir, mode="full")[: wav.size]
    return peak_normalize(wet, peak=0.95)


def random_gain(wav: np.ndarray, rng: np.random.Generator, db_min: float = -8.0, db_max: float = 6.0) -> np.ndarray:
    gain_db = float(rng.uniform(db_min, db_max))
    scaled = as_float_mono(wav) * (10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
    if peak > 0.99:
        scaled = scaled * (0.99 / peak)
    return scaled.astype(np.float32)


def telephony_bandpass(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Simulate 8 kHz telephony: band-limit to 300-3400 Hz and resample back."""
    wav = as_float_mono(wav)
    spectrum = np.fft.rfft(wav)
    freqs = np.fft.rfftfreq(wav.size, d=1.0 / sample_rate)
    mask = (freqs >= 300.0) & (freqs <= 3400.0)
    spectrum = spectrum * mask.astype(spectrum.dtype)
    banded = np.fft.irfft(spectrum, n=wav.size).astype(np.float32)
    down = resample_linear(banded, sample_rate, 8000)
    return resample_linear(down, 8000, sample_rate)


def colored_noise(n: int, rng: np.random.Generator, color: str = "pink") -> np.ndarray:
    white = rng.normal(0.0, 1.0, size=n).astype(np.float64)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1] if freqs.size > 1 else 1.0
    if color == "pink":
        spectrum /= np.sqrt(freqs)
    elif color == "brown":
        spectrum /= freqs
    elif color == "babble":
        spectrum /= np.sqrt(freqs)
        noise = np.fft.irfft(spectrum, n=n)
        t = np.arange(n) / SAMPLE_RATE
        for _ in range(4):
            freq = float(rng.uniform(120.0, 280.0))
            noise += 0.15 * np.sin(2.0 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
        return peak_normalize(noise.astype(np.float32), peak=0.3)
    noise = np.fft.irfft(spectrum, n=n)
    return peak_normalize(noise.astype(np.float32), peak=0.3)


def synthetic_rir(rng: np.random.Generator, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    length = int(sample_rate * float(rng.uniform(0.08, 0.28)))
    t = np.arange(length, dtype=np.float32) / float(sample_rate)
    decay = np.exp(-t * float(rng.uniform(8.0, 22.0)))
    rir = rng.normal(0.0, 1.0, size=length).astype(np.float32) * decay
    rir[0] = 1.0
    early = int(sample_rate * float(rng.uniform(0.008, 0.025)))
    if early < length:
        rir[early] += float(rng.uniform(0.2, 0.5))
    return rir


def synthesize_speech(
    duration_s: float,
    rng: np.random.Generator,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Formant-like synthetic speech with syllable envelopes and silence gaps."""
    n = int(duration_s * sample_rate)
    wav = np.zeros(n, dtype=np.float32)
    labels_samples = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    cursor = int(0.05 * sample_rate)
    f0 = float(rng.uniform(90.0, 240.0))
    while cursor < n - int(0.08 * sample_rate):
        if rng.random() < 0.28:
            gap = int(rng.uniform(0.08, 0.28) * sample_rate)
            cursor += gap
            continue
        syllable = int(rng.uniform(0.12, 0.32) * sample_rate)
        end = min(n, cursor + syllable)
        length = end - cursor
        local_t = np.arange(length, dtype=np.float32) / float(sample_rate)
        f0_local = f0 * (1.0 + 0.04 * np.sin(2.0 * np.pi * 3.0 * local_t))
        phase = np.cumsum(2.0 * np.pi * f0_local / sample_rate)
        source = np.zeros(length, dtype=np.float32)
        for harmonic in range(1, 18):
            source += (1.0 / harmonic) * np.sin(harmonic * phase).astype(np.float32)
        formants = [
            (float(rng.uniform(350.0, 850.0)), 80.0),
            (float(rng.uniform(900.0, 1800.0)), 110.0),
            (float(rng.uniform(2100.0, 3200.0)), 160.0),
        ]
        shaped = np.zeros(length, dtype=np.float32)
        for freq, bandwidth in formants:
            shaped += np.sin(2.0 * np.pi * freq * local_t).astype(np.float32) * np.exp(
                -bandwidth * 0.0
            )
            # Mix harmonic source with a light formant carrier.
            source += 0.08 * np.sin(2.0 * np.pi * freq * local_t).astype(np.float32)
        envelope = np.hanning(length).astype(np.float32)
        burst = source * envelope
        wav[cursor:end] += 0.22 * burst
        labels_samples[cursor:end] = 1.0
        cursor = end + int(rng.uniform(0.02, 0.08) * sample_rate)
        f0 = float(np.clip(f0 + rng.normal(0.0, 8.0), 80.0, 260.0))
    wav += 0.002 * rng.normal(0.0, 1.0, size=n).astype(np.float32)
    wav = peak_normalize(wav, peak=0.7)
    n_frames = n // HOP_LENGTH
    frame_labels = np.zeros(n_frames, dtype=np.float32)
    for index in range(n_frames):
        start = index * HOP_LENGTH
        frame_labels[index] = 1.0 if labels_samples[start : start + HOP_LENGTH].mean() >= 0.4 else 0.0
    return wav, frame_labels


def synthesize_clip(
    rng: np.random.Generator,
    duration_s: float = 1.6,
    snr_range: tuple[float, float] = (-5.0, 20.0),
    telephony_prob: float = 0.2,
    reverb_prob: float = 0.4,
) -> dict[str, np.ndarray]:
    clean, labels = synthesize_speech(duration_s, rng)
    noise_kind = str(rng.choice(["white", "pink", "brown", "babble"]))
    noise = colored_noise(clean.size, rng, color="pink" if noise_kind == "white" else noise_kind)
    if noise_kind == "white":
        noise = peak_normalize(rng.normal(0.0, 1.0, size=clean.size).astype(np.float32), peak=0.3)
    snr_db = float(rng.uniform(*snr_range))
    mixed = mix_at_snr(clean, noise, snr_db)
    if rng.random() < reverb_prob:
        mixed = apply_rir(mixed, synthetic_rir(rng))
    mixed = random_gain(mixed, rng)
    if rng.random() < telephony_prob:
        mixed = telephony_bandpass(mixed)
    features = extract_logmel(mixed)
    n_frames = min(features.shape[0], labels.shape[0])
    return {
        "waveform": mixed.astype(np.float32),
        "clean": clean.astype(np.float32),
        "features": features[:n_frames],
        "labels": labels[:n_frames],
        "snr_db": np.array([snr_db], dtype=np.float32),
        "language": "synthetic",
    }


def frequency_mask(
    features: np.ndarray,
    rng: np.random.Generator,
    max_width: int = 6,
    n_masks: int = 1,
    mask_prob: float = 0.5,
) -> np.ndarray:
    """Light SpecAugment-style frequency masking on log-mel frames."""
    masked = np.array(features, dtype=np.float32, copy=True)
    if masked.ndim != 2 or masked.shape[1] == 0 or rng.random() >= mask_prob:
        return masked
    n_mels = masked.shape[1]
    width_cap = max(1, min(int(max_width), n_mels))
    fill = float(np.mean(masked)) if masked.size else 0.0
    for _ in range(max(1, int(n_masks))):
        width = int(rng.integers(1, width_cap + 1))
        start = int(rng.integers(0, max(1, n_mels - width + 1)))
        masked[:, start : start + width] = fill
    return masked


def make_pure_noise_clip(
    rng: np.random.Generator,
    duration_s: float = 1.6,
    noise: np.ndarray | None = None,
    rir: np.ndarray | None = None,
    silence_prob: float = 0.15,
    reverb_prob: float = 0.45,
    language: str = "noise",
) -> dict[str, np.ndarray | str | float]:
    """Background-only clip with all-zero frame labels."""
    n = max(HOP_LENGTH * 8, int(duration_s * SAMPLE_RATE))
    if rng.random() < silence_prob:
        wav = (0.0015 * rng.normal(0.0, 1.0, size=n)).astype(np.float32)
        kind = "silence"
    elif noise is not None and np.asarray(noise).size:
        noise = as_float_mono(noise)
        if noise.size < n:
            noise = np.tile(noise, int(math.ceil(n / max(noise.size, 1))))
        start = int(rng.integers(0, max(1, noise.size - n + 1)))
        wav = noise[start : start + n].astype(np.float32)
        kind = "noise"
    else:
        color = str(rng.choice(["pink", "brown", "babble", "white"]))
        if color == "white":
            wav = peak_normalize(rng.normal(0.0, 1.0, size=n).astype(np.float32), peak=0.3)
        else:
            wav = colored_noise(n, rng, color=color)
        kind = color
    if rir is not None and rng.random() < reverb_prob:
        wav = apply_rir(wav, rir)
    elif rng.random() < reverb_prob:
        wav = apply_rir(wav, synthetic_rir(rng))
    wav = random_gain(wav, rng, db_min=-12.0, db_max=3.0)
    features = extract_logmel(wav)
    labels = np.zeros(features.shape[0], dtype=np.float32)
    return {
        "waveform": wav.astype(np.float32),
        "clean": np.zeros_like(wav, dtype=np.float32),
        "features": features,
        "labels": labels,
        "snr_db": np.array([-99.0], dtype=np.float32),
        "language": language,
        "kind": kind,
    }


@dataclass
class AugmentConfig:
    snr_min: float = -5.0
    snr_max: float = 20.0
    reverb_prob: float = 0.45
    telephony_prob: float = 0.2
    gain_prob: float = 0.9
    noise_prob: float = 0.9
    label_mode: str = "energy"  # energy | silero | provided


class SpeechAugmenter:
    def __init__(
        self,
        noise_files: list[Path] | None = None,
        rir_files: list[Path] | None = None,
        config: AugmentConfig | None = None,
        seed: int = 0,
        cache_items: int = 32,
    ) -> None:
        self.noise_files = list(noise_files or [])
        self.rir_files = list(rir_files or [])
        self.config = config or AugmentConfig()
        self.rng = np.random.default_rng(seed)
        self._noise_cache = LruArrayCache(cache_items)
        self._rir_cache = LruArrayCache(max(8, cache_items // 2))

    def _load_cached(self, path: Path, cache: LruArrayCache) -> np.ndarray:
        cached = cache.get(path)
        if cached is None:
            cached = cache.put(path, load_audio(path))
        return cached

    def _sample_noise(self, length: int) -> np.ndarray:
        if self.noise_files:
            path = self.noise_files[int(self.rng.integers(0, len(self.noise_files)))]
            noise = self._load_cached(path, self._noise_cache)
            if noise.size < length:
                noise = np.tile(noise, int(math.ceil(length / max(noise.size, 1))))
            start = int(self.rng.integers(0, max(1, noise.size - length + 1)))
            return noise[start : start + length]
        color = str(self.rng.choice(["pink", "brown", "babble"]))
        return colored_noise(length, self.rng, color=color)

    def _sample_rir(self) -> np.ndarray:
        if self.rir_files:
            path = self.rir_files[int(self.rng.integers(0, len(self.rir_files)))]
            return self._load_cached(path, self._rir_cache)
        return synthetic_rir(self.rng)

    def __call__(self, clean: np.ndarray) -> np.ndarray:
        wav = as_float_mono(clean)
        if self.rng.random() < self.config.reverb_prob:
            wav = apply_rir(wav, self._sample_rir())
        if self.rng.random() < self.config.noise_prob:
            snr_db = float(self.rng.uniform(self.config.snr_min, self.config.snr_max))
            wav = mix_at_snr(wav, self._sample_noise(wav.size), snr_db)
        if self.rng.random() < self.config.gain_prob:
            wav = random_gain(wav, self.rng)
        if self.rng.random() < self.config.telephony_prob:
            wav = telephony_bandpass(wav)
        return wav.astype(np.float32)


def labels_from_timestamps(
    timestamps: Iterable[tuple[float, float]],
    n_frames: int,
    frame_ms: int = 20,
) -> np.ndarray:
    labels = np.zeros(n_frames, dtype=np.float32)
    for start_s, end_s in timestamps:
        start = max(0, int(math.floor(start_s * 1000.0 / frame_ms)))
        end = min(n_frames, int(math.ceil(end_s * 1000.0 / frame_ms)))
        labels[start:end] = 1.0
    return labels


def parse_label_file(path: Path, n_frames: int) -> np.ndarray | None:
    if not path.exists():
        return None
    if path.suffix.lower() == ".npy":
        labels = np.load(path).astype(np.float32).reshape(-1)
        if labels.size < n_frames:
            padded = np.zeros(n_frames, dtype=np.float32)
            padded[: labels.size] = labels
            return padded
        return labels[:n_frames]
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict) and "segments" in payload:
            stamps = [(float(item["start"]), float(item["end"])) for item in payload["segments"]]
            return labels_from_timestamps(stamps, n_frames)
        if isinstance(payload, list) and payload and isinstance(payload[0], (int, float)):
            labels = np.asarray(payload, dtype=np.float32)
            return labels[:n_frames]
    stamps: list[tuple[float, float]] = []
    for line in text.splitlines():
        parts = [part.strip() for part in line.replace(",", " ").split() if part.strip()]
        if len(parts) < 2:
            continue
        try:
            start = float(parts[0])
            end = float(parts[1])
        except ValueError:
            continue
        label = parts[2] if len(parts) > 2 else "speech"
        if is_speech_label(label):
            stamps.append((start, end))
    if stamps:
        return labels_from_timestamps(stamps, n_frames)
    return None


def silero_soft_labels(wav: np.ndarray, n_frames: int) -> np.ndarray | None:
    try:
        import torch
        from silero_vad import load_silero_vad
    except Exception:
        return None
    model = load_silero_vad(onnx=True)
    tensor = torch.from_numpy(as_float_mono(wav))
    window = 512
    probs_32: list[float] = []
    model.reset_states()
    for start in range(0, tensor.numel() - window + 1, window):
        chunk = tensor[start : start + window]
        probs_32.append(float(model(chunk, SAMPLE_RATE).item()))
    if not probs_32:
        return None
    # Map 32 ms Silero frames onto the 20 ms training grid by nearest time.
    labels = np.zeros(n_frames, dtype=np.float32)
    for index in range(n_frames):
        time_s = (index + 0.5) * 0.02
        src = min(len(probs_32) - 1, int(time_s / 0.032))
        labels[index] = probs_32[src]
    return labels


def _hf_audio_to_wav(example: dict[str, Any]) -> np.ndarray | None:
    audio = example.get("audio") or example.get("wav") or example.get("speech")
    if audio is None:
        return None
    if isinstance(audio, dict):
        array = audio.get("array")
        sample_rate = int(audio.get("sampling_rate") or SAMPLE_RATE)
        if array is None:
            path = audio.get("path")
            if path:
                return load_audio(path)
            return None
        return resample_linear(np.asarray(array), sample_rate, SAMPLE_RATE)
    if isinstance(audio, (str, Path)):
        return load_audio(audio)
    return resample_linear(np.asarray(audio), SAMPLE_RATE, SAMPLE_RATE)


def iter_hf_speech(
    dataset_id: str,
    split: str = "train",
    max_items: int = 256,
    streaming: bool = True,
) -> Iterator[np.ndarray]:
    from datasets import load_dataset

    kwargs: dict[str, Any] = {"split": split, "streaming": streaming}
    try:
        dataset = load_dataset(dataset_id, **kwargs)
    except Exception:
        dataset = load_dataset(dataset_id, split=split, streaming=False)
        streaming = False
    count = 0
    for example in dataset:
        wav = _hf_audio_to_wav(example if isinstance(example, dict) else dict(example))
        if wav is None or wav.size < SAMPLE_RATE // 4:
            continue
        yield wav
        count += 1
        if count >= max_items:
            break


def discover_local_speech(data_root: Path) -> list[Path]:
    candidates = [
        data_root / "speech",
        data_root / "librivad",
        data_root / "LibriVAD",
        data_root / "vaani",
        data_root / "kathbath",
        data_root,
    ]
    files: list[Path] = []
    seen: set[Path] = set()
    for folder in candidates:
        for path in list_audio_files(folder):
            if path not in seen:
                files.append(path)
                seen.add(path)
    return files


@dataclass
class SpeechSource:
    kind: str
    wav: np.ndarray | None = None
    path: Path | None = None
    labels: np.ndarray | None = None
    language: str = "unknown"
    snr_db: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def split_train_val_indices(
    n_items: int,
    val_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[list[int], list[int]]:
    if n_items <= 0:
        return [], []
    rng = np.random.default_rng(seed)
    order = np.arange(n_items)
    rng.shuffle(order)
    if n_items == 1 or val_fraction <= 0:
        return order.tolist(), []
    n_val = int(round(n_items * float(val_fraction)))
    n_val = min(max(n_val, 1), n_items - 1)
    val_idx = sorted(int(i) for i in order[:n_val])
    train_idx = sorted(int(i) for i in order[n_val:])
    return train_idx, val_idx


def collect_local_speech_sources(data_root: str | Path) -> list[SpeechSource]:
    sources: list[SpeechSource] = []
    root = Path(data_root)
    for path in discover_local_speech(root):
        if any(part.lower() in NON_SPEECH_DIR_NAMES for part in path.parts):
            continue
        sources.append(
            SpeechSource(
                kind="path",
                path=path,
                language=infer_language(path),
                snr_db=infer_snr_db(path),
            )
        )
    return sources


def collect_hf_speech_sources(
    names: list[str],
    max_items: int = 128,
) -> list[SpeechSource]:
    sources: list[SpeechSource] = []
    for name in names:
        dataset_id = HF_DATASETS.get(name, name)
        language = infer_language(name, fallback=name)
        try:
            for wav in iter_hf_speech(dataset_id, max_items=max_items):
                for chunk, _labels in chunk_waveform(wav):
                    sources.append(SpeechSource(kind="wav", wav=chunk, language=language))
        except Exception as exc:
            print(f"skipping Hugging Face dataset {dataset_id}: {exc}", flush=True)
    return sources


def collect_folder_sources(folder: str | Path) -> list[SpeechSource]:
    root = Path(folder)
    sources: list[SpeechSource] = []
    if not root.exists():
        return sources
    for path in list_audio_files(root):
        sources.append(
            SpeechSource(
                kind="path",
                path=path,
                language=infer_language(path),
                snr_db=infer_snr_db(path),
            )
        )
    return sources


class VadDataset:
    """On-the-fly dataset of log-mel frames and speech labels."""

    def __init__(
        self,
        clips: list[dict[str, np.ndarray]] | None = None,
        sources: list[SpeechSource] | None = None,
        synthetic: bool = False,
        n_synth: int = 64,
        duration_s: float = 1.6,
        seed: int = 0,
        data_root: str | Path | None = None,
        hf_datasets: list[str] | None = None,
        max_hf_items: int = 128,
        augment: bool = True,
        label_mode: str = "energy",
        noise_dir: str | Path | None = None,
        rir_dir: str | Path | None = None,
        pure_noise_ratio: float = 0.0,
        spec_augment: bool = False,
        max_ram_clips: int | None = None,
        deterministic: bool = False,
        max_clip_s: float = 8.0,
        lazy: bool | None = None,
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.label_mode = label_mode
        self.augment = bool(augment)
        self.duration_s = float(duration_s)
        self.spec_augment = bool(spec_augment)
        self.deterministic = bool(deterministic)
        self.max_clip_s = float(max_clip_s)
        self.max_ram_clips = None if max_ram_clips is None else max(1, int(max_ram_clips))
        self.items: list[dict[str, np.ndarray]] = []
        self.sources: list[SpeechSource] = list(sources or [])
        noise_files = list_audio_files(noise_dir) if noise_dir else []
        rir_files = list_audio_files(rir_dir) if rir_dir else []
        if data_root:
            root = Path(data_root)
            noise_files = noise_files or list_audio_files(root / "noise") or list_audio_files(root / "musan")
            rir_files = rir_files or list_audio_files(root / "rir") or list_audio_files(root / "rirs")
        self.noise_files = noise_files
        self.rir_files = rir_files
        cache_items = 32 if self.max_ram_clips is None else max(8, min(64, self.max_ram_clips))
        self.augmenter = SpeechAugmenter(
            noise_files=noise_files,
            rir_files=rir_files,
            seed=seed + 17,
            cache_items=cache_items,
        )
        if clips:
            self.items.extend(clips)
        if synthetic:
            for _ in range(n_synth):
                self.items.append(
                    synthesize_clip(
                        self.rng,
                        duration_s=duration_s,
                    )
                )
        if data_root and not sources:
            self.sources.extend(collect_local_speech_sources(data_root))
        if hf_datasets and not sources:
            self.sources.extend(collect_hf_speech_sources(hf_datasets, max_items=max_hf_items))
        use_lazy = bool(self.sources) if lazy is None else bool(lazy)
        self.lazy = use_lazy and bool(self.sources)
        if not self.lazy:
            for source in self.sources:
                self._materialize_source(source)
        self._add_pure_noise(pure_noise_ratio)
        self._cache = LruArrayCache(self.max_ram_clips or 1)
        if not self.items and not self.sources:
            raise RuntimeError(
                "no training clips found; pass synthetic=True, a local data_root, or Hugging Face datasets"
            )

    def _rng_for(self, index: int) -> np.random.Generator:
        if self.deterministic:
            return np.random.default_rng(self.seed + 1009 * (index + 1))
        return self.rng

    def _add_pure_noise(self, pure_noise_ratio: float) -> None:
        ratio = float(pure_noise_ratio)
        if ratio <= 0:
            return
        n_speech = len(self.items) + (len(self.sources) if self.lazy else 0)
        if n_speech <= 0:
            return
        n_noise = int(round(n_speech * ratio / max(1e-6, 1.0 - ratio)))
        n_noise = max(1, n_noise)
        for index in range(n_noise):
            source = SpeechSource(kind="pure_noise", language="noise", extra={"noise_index": index})
            if self.lazy:
                self.sources.append(source)
            else:
                self.items.append(self._render_pure_noise(index, self._rng_for(index)))

    def _sample_noise_array(self, rng: np.random.Generator, length: int) -> np.ndarray | None:
        if not self.noise_files:
            return None
        path = self.noise_files[int(rng.integers(0, len(self.noise_files)))]
        return self.augmenter._load_cached(path, self.augmenter._noise_cache)

    def _sample_rir_array(self, rng: np.random.Generator) -> np.ndarray | None:
        if not self.rir_files:
            return synthetic_rir(rng)
        path = self.rir_files[int(rng.integers(0, len(self.rir_files)))]
        return self.augmenter._load_cached(path, self.augmenter._rir_cache)

    def _render_pure_noise(self, index: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        noise = self._sample_noise_array(rng, int(self.duration_s * SAMPLE_RATE))
        rir = self._sample_rir_array(rng)
        clip = make_pure_noise_clip(
            rng,
            duration_s=self.duration_s,
            noise=noise,
            rir=rir,
        )
        if self.spec_augment and self.augment:
            clip["features"] = frequency_mask(clip["features"], rng)
        return clip

    def _label_clean(self, clean: np.ndarray, provided: np.ndarray | None, n_frames: int) -> np.ndarray:
        if provided is not None:
            labels = provided.astype(np.float32).reshape(-1)
            if labels.size < n_frames:
                padded = np.zeros(n_frames, dtype=np.float32)
                padded[: labels.size] = labels
                return padded
            return labels[:n_frames]
        if self.label_mode == "silero":
            soft = silero_soft_labels(clean, n_frames)
            if soft is not None:
                return soft
        return frame_energy_labels(clean)[:n_frames]

    def _load_source_wav(self, source: SpeechSource) -> tuple[np.ndarray, np.ndarray | None]:
        if source.wav is not None:
            wav = as_float_mono(source.wav)
        elif source.path is not None:
            wav = load_audio(source.path)
        else:
            raise RuntimeError("speech source is missing audio")
        labels = source.labels
        if labels is None and source.path is not None:
            n_frames = wav.size // HOP_LENGTH
            for suffix in (".json", ".csv", ".txt", ".npy"):
                labels = parse_label_file(source.path.with_suffix(suffix), n_frames)
                if labels is not None:
                    break
        chunks = chunk_waveform(wav, labels, max_seconds=self.max_clip_s)
        wav, labels = chunks[0]
        return wav, labels

    def _render_source(self, source: SpeechSource, index: int) -> dict[str, np.ndarray]:
        rng = self._rng_for(index)
        if source.kind == "pure_noise":
            return self._render_pure_noise(int(source.extra.get("noise_index", index)), rng)
        clean, provided = self._load_source_wav(source)
        clean = as_float_mono(clean)
        if clean.size < HOP_LENGTH * 8:
            clean = np.pad(clean, (0, HOP_LENGTH * 8 - clean.size))
        labels_full = self._label_clean(clean, provided, clean.size // HOP_LENGTH)
        if self.augment:
            self.augmenter.rng = rng
            mixed = self.augmenter(clean)
        else:
            mixed = clean
        features = extract_logmel(mixed)
        if self.spec_augment and self.augment:
            features = frequency_mask(features, rng)
        n_frames = min(features.shape[0], labels_full.shape[0])
        item = {
            "waveform": mixed.astype(np.float32),
            "clean": clean.astype(np.float32),
            "features": features[:n_frames],
            "labels": labels_full[:n_frames],
            "language": source.language,
        }
        if source.snr_db is not None:
            item["snr_db"] = np.array([source.snr_db], dtype=np.float32)
        return item

    def _materialize_source(self, source: SpeechSource) -> None:
        try:
            self.items.append(self._render_source(source, len(self.items)))
        except Exception:
            return

    def _add_waveform(
        self,
        clean: np.ndarray,
        provided_labels: np.ndarray | None,
        augment: bool,
    ) -> None:
        source = SpeechSource(kind="wav", wav=as_float_mono(clean), labels=provided_labels)
        previous = self.augment
        self.augment = augment
        try:
            self._materialize_source(source)
        finally:
            self.augment = previous

    def __len__(self) -> int:
        if self.lazy:
            return len(self.items) + len(self.sources)
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        if not self.lazy or index < len(self.items):
            item = self.items[index]
            if self.spec_augment and self.augment and not self.deterministic:
                cloned = dict(item)
                cloned["features"] = frequency_mask(item["features"], self.rng)
                return cloned
            return item
        source_index = index - len(self.items)
        if self.max_ram_clips is not None:
            cached = self._cache.get(index)
            if cached is not None and self.deterministic:
                return cached  # type: ignore[return-value]
        item = self._render_source(self.sources[source_index], index)
        if self.max_ram_clips is not None and self.deterministic:
            self._cache.put(index, item)  # type: ignore[arg-type]
        return item


def collate_batch(batch: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    max_frames = max(item["features"].shape[0] for item in batch)
    n_mels = batch[0]["features"].shape[1]
    features = np.zeros((len(batch), max_frames, n_mels), dtype=np.float32)
    labels = np.zeros((len(batch), max_frames), dtype=np.float32)
    mask = np.zeros((len(batch), max_frames), dtype=np.float32)
    for index, item in enumerate(batch):
        frames = item["features"].shape[0]
        features[index, :frames] = item["features"]
        labels[index, :frames] = item["labels"]
        mask[index, :frames] = 1.0
    return {"features": features, "labels": labels, "mask": mask}


def make_synthetic_eval_set(
    n_clips: int = 12,
    duration_s: float = 1.6,
    seed: int = 123,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    clips = [synthesize_clip(rng, duration_s=duration_s) for _ in range(n_clips)]
    for clip in clips:
        clip["language"] = "synthetic"
    return clips


def parse_ava_speech_csv(path: str | Path) -> dict[str, list[tuple[float, float, str]]]:
    """Parse AVA-Speech CSV rows: video_id, start_sec, end_sec, label."""
    csv_path = Path(path)
    by_file: dict[str, list[tuple[float, float, str]]] = {}
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        parts = [part.strip().strip('"') for part in raw.split(",")]
        if len(parts) < 3:
            continue
        header = parts[0].lower()
        if header in {"video_id", "file", "filename", "wav", "utt", "utterance"}:
            continue
        if parts[0].lower().endswith(tuple(AUDIO_SUFFIXES)):
            filename, start, end = parts[0], parts[1], parts[2]
            label = parts[3] if len(parts) > 3 else "SPEECH"
        else:
            try:
                float(parts[0])
                filename = csv_path.with_suffix(".wav").name
                start, end = parts[0], parts[1]
                label = parts[2] if len(parts) > 2 else "SPEECH"
            except ValueError:
                if len(parts) < 4:
                    continue
                filename, start, end, label = parts[0], parts[1], parts[2], parts[3]
        try:
            by_file.setdefault(filename, []).append((float(start), float(end), label))
        except ValueError:
            continue
    return by_file


def find_labeled_wav(root: Path, filename: str) -> Path | None:
    candidate = Path(filename)
    search = [
        candidate if candidate.is_absolute() else root / filename,
        root / Path(filename).name,
        root / f"{filename}.wav",
        root / f"{Path(filename).stem}.wav",
        root / f"{filename}.flac",
    ]
    for path in search:
        if path.exists() and path.is_file():
            return path
    matches = list(root.rglob(Path(filename).name))
    if matches:
        return matches[0]
    stem_matches = list(root.rglob(f"{Path(filename).stem}.*"))
    for path in stem_matches:
        if path.suffix.lower() in AUDIO_SUFFIXES:
            return path
    return None


def labels_from_ava_stamps(stamps: list[tuple[float, float, str]], n_frames: int) -> np.ndarray:
    speech_stamps = [(start, end) for start, end, label in stamps if is_speech_label(label)]
    return labels_from_timestamps(speech_stamps, n_frames)


def load_ava_or_folder(
    path: str | Path,
    audio_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load AVA-Speech style CSV labels or a folder of wav + sidecar labels."""
    root = Path(path)
    items: list[dict[str, Any]] = []
    csv_files = list(root.rglob("*.csv")) if root.is_dir() else []
    if root.is_file() and root.suffix.lower() == ".csv":
        csv_files = [root]
        root = Path(audio_root) if audio_root else root.parent
    elif audio_root:
        root = Path(audio_root)
    labeled_wavs: set[Path] = set()
    search_root = root if root.is_dir() else root.parent
    for csv_path in csv_files:
        by_file = parse_ava_speech_csv(csv_path)
        for filename, stamps in by_file.items():
            wav_path = find_labeled_wav(csv_path.parent, filename) or find_labeled_wav(search_root, filename)
            if wav_path is None:
                continue
            wav = load_audio(wav_path)
            features = extract_logmel(wav)
            labels = labels_from_ava_stamps(stamps, features.shape[0])
            items.append(
                {
                    "waveform": wav,
                    "features": features,
                    "labels": labels,
                    "language": infer_language(wav_path),
                    "snr_db": infer_snr_db(wav_path),
                    "source": str(wav_path),
                    "video_id": filename,
                }
            )
            labeled_wavs.add(wav_path.resolve())
    for wav_path in list_audio_files(search_root):
        if wav_path.resolve() in labeled_wavs:
            continue
        wav = load_audio(wav_path)
        features = extract_logmel(wav)
        provided = None
        for suffix in (".json", ".csv", ".txt", ".npy"):
            provided = parse_label_file(wav_path.with_suffix(suffix), features.shape[0])
            if provided is not None:
                break
        labels = provided if provided is not None else frame_energy_labels(wav)[: features.shape[0]]
        items.append(
            {
                "waveform": wav,
                "features": features,
                "labels": labels[: features.shape[0]],
                "language": infer_language(wav_path),
                "snr_db": infer_snr_db(wav_path),
                "source": str(wav_path),
            }
        )
    return items


def env_data_root() -> Path | None:
    value = os.environ.get("NEURAL_VAD_DATA")
    return Path(value) if value else None
