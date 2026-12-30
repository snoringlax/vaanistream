# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Streaming runtime for the 91.10 KB neural voice activity detector.

The default model is the version 4 INT8 graph (``vad_v4_int8.onnx``). If that
file is missing, the runtime falls back to the version 3 graph
(``vad_v3_int8.onnx``), and if neither model (or ``onnxruntime``) is
available it falls back to the signal-processing detector.

The model is an INT8 Open Neural Network Exchange graph that scores one
20 ms frame of 16 kHz audio at a time. It carries four pieces of streaming
state between frames (three causal convolution caches and one recurrent
hidden state), so a long call never needs the audio history.

``NeuralVadRuntime`` is the raw frame scorer. ``NeuralStreamingVad`` wraps it
in the same event interface as ``vaanistream.vad.LocalVad``, so the pipeline
and the live microphone server can swap one for the other.
``build_voice_activity_detector`` returns the neural detector when
``onnxruntime`` and the model file are both available, and otherwise falls
back to the signal-processing ``LocalVad``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from vaanistream.audio import iter_frames
from vaanistream.vad import FrameFeatures, LocalVad, VadConfig

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME_MS = 20
HOP_LENGTH = 320
WIN_LENGTH = 400  # 25 ms causal analysis window
N_FFT = 512
N_MELS = 40
FMIN = 20.0
FMAX = 7600.0
LOG_EPS = 1e-10

# Operating point used by the endurance benchmark (threshold 0.5). The lower
# threshold keeps a detected speech stretch alive through brief dips.
DEFAULT_HIGH_THRESHOLD = 0.50
DEFAULT_LOW_THRESHOLD = 0.35

MODEL_DIR = Path(__file__).resolve().parent / "models"
V4_MODEL_PATH = MODEL_DIR / "vad_v4_int8.onnx"
V3_MODEL_PATH = MODEL_DIR / "vad_v3_int8.onnx"
MODEL_PATH = V4_MODEL_PATH


def backend_name_for_model(model_path: str | Path) -> str:
    """``neural_v4`` for the version 4 graph, ``neural_v3`` for version 3."""
    name = Path(model_path).name
    if "v4" in name:
        return "neural_v4"
    if "v3" in name:
        return "neural_v3"
    return "neural"


def resolve_default_model_path() -> Path:
    """Version 4 model when present, otherwise the version 3 model."""
    if V4_MODEL_PATH.is_file():
        return V4_MODEL_PATH
    if V3_MODEL_PATH.is_file():
        return V3_MODEL_PATH
    return V4_MODEL_PATH


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _mel_filterbank() -> np.ndarray:
    n_freqs = N_FFT // 2 + 1
    fft_hz = np.linspace(0.0, SAMPLE_RATE / 2.0, n_freqs, dtype=np.float64)
    points = np.linspace(float(_hz_to_mel(FMIN)), float(_hz_to_mel(FMAX)), N_MELS + 2)
    hz_points = np.asarray(_mel_to_hz(points), dtype=np.float64)
    filters = np.zeros((N_MELS, n_freqs), dtype=np.float64)
    for i in range(N_MELS):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        up = (fft_hz - left) / max(center - left, 1e-12)
        down = (right - fft_hz) / max(right - center, 1e-12)
        filters[i] = np.maximum(0.0, np.minimum(up, down))
        filters[i] *= 2.0 / max(hz_points[i + 2] - hz_points[i], 1e-12)
    return filters.astype(np.float32)


def as_float_mono(pcm: np.ndarray | bytes) -> np.ndarray:
    """Match the training feature extractor: int16 is scaled, float is kept."""
    if isinstance(pcm, (bytes, bytearray, memoryview)):
        return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    array = np.asarray(pcm)
    if array.ndim > 1:
        array = array.mean(axis=-1)
    if array.dtype == np.int16:
        return array.astype(np.float32) / 32768.0
    return array.astype(np.float32).reshape(-1)


_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(WIN_LENGTH) / float(WIN_LENGTH))).astype(np.float32)
_FILTERS = _mel_filterbank()
_LEFT_CONTEXT = WIN_LENGTH - HOP_LENGTH


class CausalLogMel:
    """One 40-bin causal log-mel vector per 20 ms hop, matching training."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._tail = np.zeros(_LEFT_CONTEXT, dtype=np.float32)

    def process_frame(self, hop_samples: np.ndarray) -> np.ndarray:
        hop = np.asarray(hop_samples, dtype=np.float32).reshape(-1)
        if hop.size < HOP_LENGTH:
            hop = np.concatenate([hop, np.zeros(HOP_LENGTH - hop.size, dtype=np.float32)])
        elif hop.size > HOP_LENGTH:
            hop = hop[:HOP_LENGTH]
        window = np.concatenate([self._tail, hop])
        self._tail = window[-_LEFT_CONTEXT:].copy()
        framed = window * _WINDOW
        padded = np.zeros(N_FFT, dtype=np.float32)
        padded[: framed.size] = framed
        spectrum = np.fft.rfft(padded, n=N_FFT)
        power = (spectrum.real ** 2 + spectrum.imag ** 2).astype(np.float32)
        return np.log(np.maximum(_FILTERS @ power, LOG_EPS)).astype(np.float32)


class NeuralVadRuntime:
    """Frame-by-frame ONNX Runtime scorer that keeps its streaming state."""

    def __init__(self, model_path: str | Path = MODEL_PATH) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.architecture = self._load_architecture()
        self.features = CausalLogMel()
        self.reset()

    def _load_architecture(self) -> dict:
        sidecar = self.model_path.with_suffix(self.model_path.suffix + ".json")
        if sidecar.exists():
            try:
                payload = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(payload.get("config"), dict):
                    return payload["config"]
            except Exception:  # pragma: no cover - corrupt sidecar falls back to shapes
                pass
        shapes = {item.name: item.shape for item in self.session.get_inputs()}
        cache1 = shapes.get("cache1") or []
        hidden = shapes.get("h_in") or []
        return {
            "n_mels": N_MELS,
            "conv_channels": int(cache1[1]) if len(cache1) > 1 and isinstance(cache1[1], int) else 104,
            "gru_hidden": int(hidden[-1]) if hidden and isinstance(hidden[-1], int) else 84,
        }

    def reset(self) -> None:
        """Clear feature history and every streaming state tensor."""
        self.features.reset()
        shapes = {item.name: item.shape for item in self.session.get_inputs()}
        channels = int(self.architecture.get("conv_channels") or 104)
        hidden = int(self.architecture.get("gru_hidden") or 84)

        def zeros(name: str, fallback: tuple[int, ...]) -> np.ndarray:
            shape = shapes.get(name)
            if shape is None or len(shape) != len(fallback):
                return np.zeros(fallback, dtype=np.float32)
            resolved = tuple(int(d) if isinstance(d, int) and d > 0 else f for d, f in zip(shape, fallback))
            return np.zeros(resolved, dtype=np.float32)

        self._cache0 = zeros("cache0", (1, N_MELS, 4))
        self._cache1 = zeros("cache1", (1, channels, 8))
        self._cache2 = zeros("cache2", (1, channels, 8))
        self._hidden = zeros("h_in", (1, 1, hidden))
        self._frames_seen = 0

    @property
    def frames_seen(self) -> int:
        return self._frames_seen

    def state_snapshot(self) -> tuple[np.ndarray, ...]:
        return tuple(x.copy() for x in (self._cache0, self._cache1, self._cache2, self._hidden))

    def infer_prob(self, frame: np.ndarray | bytes) -> float:
        """Score one 20 ms frame and advance the streaming state."""
        samples = as_float_mono(frame)
        logmel = self.features.process_frame(samples)
        outputs = self.session.run(
            None,
            {
                "feat": logmel.reshape(1, N_MELS).astype(np.float32),
                "cache0": self._cache0,
                "cache1": self._cache1,
                "cache2": self._cache2,
                "h_in": self._hidden,
            },
        )
        prob, self._cache0, self._cache1, self._cache2, self._hidden = outputs
        self._frames_seen += 1
        return float(np.asarray(prob).reshape(-1)[0])

    def probabilities(self, pcm: np.ndarray | bytes, reset: bool = True) -> np.ndarray:
        if reset:
            self.reset()
        wav = as_float_mono(pcm)
        n_frames = int(wav.size // HOP_LENGTH)
        return np.asarray(
            [self.infer_prob(wav[i * HOP_LENGTH : (i + 1) * HOP_LENGTH]) for i in range(n_frames)],
            dtype=np.float32,
        )


class NeuralStreamingVad(LocalVad):
    """``LocalVad`` event machine driven by the v3 neural speech probability.

    Pause, speech-start and barge-in events keep exactly the same timing rules
    as the signal-processing detector; only the per-frame speech / non-speech
    decision changes.
    """

    backend = "neural_v4"

    def __init__(
        self,
        runtime: NeuralVadRuntime,
        config: VadConfig | None = None,
        high_threshold: float = DEFAULT_HIGH_THRESHOLD,
        low_threshold: float = DEFAULT_LOW_THRESHOLD,
    ) -> None:
        self.runtime = runtime
        self.backend = backend_name_for_model(getattr(runtime, "model_path", MODEL_PATH))
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.last_probability = 0.0
        self._neural_active = False
        super().__init__(config)

    def reset(self) -> None:
        super().reset()
        self.runtime.reset()
        self._neural_active = False
        self.last_probability = 0.0

    def _decide(self, prob: float) -> bool:
        threshold = self.low_threshold if self._neural_active else self.high_threshold
        self._neural_active = prob >= threshold
        self.last_probability = prob
        return bool(self._neural_active)

    def features(self, frame: np.ndarray | bytes) -> FrameFeatures:
        base = super().features(frame)
        is_speech = self._decide(self.runtime.infer_prob(frame))
        return FrameFeatures(
            rms=base.rms,
            zcr=base.zcr,
            is_speech=is_speech,
            noise_floor=base.noise_floor,
        )

    def frame_decisions(self, pcm: np.ndarray | bytes) -> list[tuple[bool, bool]]:
        """Return ``(is_speech, speechlike)`` for each 20 ms frame.

        Used by the interruption path. ``speechlike`` is true only when both
        the neural detector and the signal-processing voiced/unvoiced check
        agree, so a noise burst that fools one of them is still treated as not
        speech-like. The streaming neural state carries across calls.
        """
        out: list[tuple[bool, bool]] = []
        for frame in iter_frames(pcm, self.frame_samples):
            base = LocalVad.features(self, frame)
            is_speech = self._decide(self.runtime.infer_prob(frame))
            out.append((is_speech, bool(is_speech and base.is_speech)))
        return out


def signal_frame_decisions(vad: LocalVad, pcm: np.ndarray | bytes) -> list[tuple[bool, bool]]:
    out: list[tuple[bool, bool]] = []
    for frame in iter_frames(pcm, vad.frame_samples):
        feats = vad.features(frame)
        out.append((bool(feats.is_speech), bool(feats.is_speech)))
    return out


def neural_vad_available(model_path: str | Path | None = None) -> bool:
    path = resolve_default_model_path() if model_path is None else Path(model_path)
    if not path.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


_SHARED_RUNTIME: NeuralVadRuntime | None = None


def build_voice_activity_detector(
    prefer_neural: bool = True,
    model_path: str | Path | None = None,
    config: VadConfig | None = None,
) -> LocalVad:
    """Neural detector when possible, otherwise the signal-processing detector.

    With no explicit ``model_path`` the version 4 model is used, falling back
    to the version 3 model when the version 4 file is missing. An explicit
    ``model_path`` is used as given, with no version fallback.
    """
    global _SHARED_RUNTIME
    resolved = resolve_default_model_path() if model_path is None else Path(model_path)
    model_path = resolved
    if prefer_neural and neural_vad_available(model_path):
        try:
            if _SHARED_RUNTIME is None or _SHARED_RUNTIME.model_path != Path(model_path):
                _SHARED_RUNTIME = NeuralVadRuntime(model_path)
            return NeuralStreamingVad(_SHARED_RUNTIME, config)
        except Exception as exc:  # pragma: no cover - depends on runtime failures
            log.warning(
                "neural voice activity detector unavailable (%s); using signal-processing detector",
                exc,
            )
    fallback = LocalVad(config)
    fallback.backend = "signal_processing"  # type: ignore[attr-defined]
    return fallback
