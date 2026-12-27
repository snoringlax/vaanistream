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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from neural_vad.config import HF_DATASETS, HOP_LENGTH, SAMPLE_RATE
from neural_vad.features import as_float_mono, extract_logmel, frame_energy_labels

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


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
    ) -> None:
        self.noise_files = list(noise_files or [])
        self.rir_files = list(rir_files or [])
        self.config = config or AugmentConfig()
        self.rng = np.random.default_rng(seed)
        self._noise_cache: dict[Path, np.ndarray] = {}
        self._rir_cache: dict[Path, np.ndarray] = {}

    def _load_cached(self, path: Path, cache: dict[Path, np.ndarray]) -> np.ndarray:
        if path not in cache:
            cache[path] = load_audio(path)
        return cache[path]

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
        label = parts[2].lower() if len(parts) > 2 else "speech"
        if label in {"speech", "1", "true", "spk", "voice"}:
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


class VadDataset:
    """On-the-fly dataset of log-mel frames and speech labels."""

    def __init__(
        self,
        clips: list[dict[str, np.ndarray]] | None = None,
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
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.label_mode = label_mode
        self.items: list[dict[str, np.ndarray]] = []
        noise_files = list_audio_files(noise_dir) if noise_dir else []
        rir_files = list_audio_files(rir_dir) if rir_dir else []
        if data_root:
            root = Path(data_root)
            noise_files = noise_files or list_audio_files(root / "noise") or list_audio_files(root / "musan")
            rir_files = rir_files or list_audio_files(root / "rir") or list_audio_files(root / "rirs")
        self.augmenter = SpeechAugmenter(
            noise_files=noise_files,
            rir_files=rir_files,
            seed=seed + 17,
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
        if data_root:
            self._add_local_folder(Path(data_root), augment=augment)
        if hf_datasets:
            self._add_hf(hf_datasets, max_items=max_hf_items, augment=augment)
        if not self.items:
            raise RuntimeError(
                "no training clips found; pass synthetic=True, a local data_root, or Hugging Face datasets"
            )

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

    def _add_waveform(
        self,
        clean: np.ndarray,
        provided_labels: np.ndarray | None,
        augment: bool,
    ) -> None:
        clean = as_float_mono(clean)
        if clean.size < HOP_LENGTH * 8:
            return
        labels_full = self._label_clean(clean, provided_labels, clean.size // HOP_LENGTH)
        mixed = self.augmenter(clean) if augment else clean
        features = extract_logmel(mixed)
        n_frames = min(features.shape[0], labels_full.shape[0])
        self.items.append(
            {
                "waveform": mixed.astype(np.float32),
                "clean": clean.astype(np.float32),
                "features": features[:n_frames],
                "labels": labels_full[:n_frames],
            }
        )

    def _add_local_folder(self, data_root: Path, augment: bool) -> None:
        for path in discover_local_speech(data_root):
            try:
                wav = load_audio(path)
            except Exception:
                continue
            label_path = path.with_suffix(".json")
            if not label_path.exists():
                label_path = path.with_suffix(".csv")
            if not label_path.exists():
                label_path = path.with_suffix(".txt")
            n_frames = wav.size // HOP_LENGTH
            provided = parse_label_file(label_path, n_frames)
            self._add_waveform(wav, provided, augment=augment)

    def _add_hf(self, names: list[str], max_items: int, augment: bool) -> None:
        for name in names:
            dataset_id = HF_DATASETS.get(name, name)
            try:
                for wav in iter_hf_speech(dataset_id, max_items=max_items):
                    self._add_waveform(wav, None, augment=augment)
            except Exception as exc:
                print(f"skipping Hugging Face dataset {dataset_id}: {exc}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return self.items[index]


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
    return [synthesize_clip(rng, duration_s=duration_s) for _ in range(n_clips)]


def load_ava_or_folder(path: str | Path) -> list[dict[str, np.ndarray]]:
    """Load AVA-Speech style CSV labels or a folder of wav + sidecar labels."""
    root = Path(path)
    items: list[dict[str, np.ndarray]] = []
    csv_files = list(root.rglob("*.csv")) if root.is_dir() else []
    if root.is_file() and root.suffix.lower() == ".csv":
        csv_files = [root]
        root = root.parent
    labeled_wavs: set[Path] = set()
    for csv_path in csv_files:
        rows = csv_path.read_text(encoding="utf-8").splitlines()
        by_file: dict[str, list[tuple[float, float, str]]] = {}
        for line in rows:
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 3:
                continue
            # Accept either file,start,end,label or start,end,label with a sibling wav.
            if parts[0].lower().endswith(tuple(AUDIO_SUFFIXES)):
                filename, start, end = parts[0], parts[1], parts[2]
                label = parts[3] if len(parts) > 3 else "speech"
            else:
                try:
                    float(parts[0])
                except ValueError:
                    continue
                filename = csv_path.with_suffix(".wav").name
                start, end = parts[0], parts[1]
                label = parts[2]
            try:
                by_file.setdefault(filename, []).append((float(start), float(end), label))
            except ValueError:
                continue
        for filename, stamps in by_file.items():
            wav_path = (csv_path.parent / filename) if not Path(filename).is_absolute() else Path(filename)
            if not wav_path.exists():
                wav_path = root / filename
            if not wav_path.exists():
                continue
            wav = load_audio(wav_path)
            features = extract_logmel(wav)
            speech_stamps = [
                (start, end)
                for start, end, label in stamps
                if label.lower() in {"speech", "clean_speech", "1", "voice"}
                or "speech" in label.lower()
            ]
            labels = labels_from_timestamps(speech_stamps, features.shape[0])
            items.append({"waveform": wav, "features": features, "labels": labels})
            labeled_wavs.add(wav_path.resolve())
    search_root = root if root.is_dir() else root.parent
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
        items.append({"waveform": wav, "features": features, "labels": labels[: features.shape[0]]})
    return items


def env_data_root() -> Path | None:
    value = os.environ.get("NEURAL_VAD_DATA")
    return Path(value) if value else None
