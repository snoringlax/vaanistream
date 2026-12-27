"""ONNX Runtime streaming wrapper with dual-threshold hysteresis and hangover."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neural_vad.config import (
    DEFAULT_HANGOVER_MS,
    DEFAULT_HIGH_THRESHOLD,
    DEFAULT_LOW_THRESHOLD,
    DEFAULT_MIN_SPEECH_MS,
    FRAME_MS,
    GRU_HIDDEN,
    HOP_LENGTH,
    N_MELS,
    SAMPLE_RATE,
)
from neural_vad.features import CausalLogMel, as_float_mono
from neural_vad.model import NeuralVad


@dataclass
class RuntimeConfig:
    sample_rate: int = SAMPLE_RATE
    frame_ms: int = FRAME_MS
    high_threshold: float = DEFAULT_HIGH_THRESHOLD
    low_threshold: float = DEFAULT_LOW_THRESHOLD
    hangover_ms: int = DEFAULT_HANGOVER_MS
    min_speech_ms: int = DEFAULT_MIN_SPEECH_MS


class NeuralVadRuntime:
    """Frame-by-frame streaming inference that can drop into VaaniStream.

    Feed 20 ms, 16 kHz PCM frames. The runtime extracts causal log-mel
    features, runs the INT8 Open Neural Network Exchange session, and applies
    dual-threshold hysteresis plus hangover so short dips inside a word do not
    chatter the speech flag.
    """

    def __init__(
        self,
        model_path: str | Path,
        config: RuntimeConfig | None = None,
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.config = config or RuntimeConfig()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.features = CausalLogMel()
        self.reset()

    @property
    def frame_samples(self) -> int:
        return self.config.sample_rate * self.config.frame_ms // 1000

    def reset(self) -> None:
        self.features.reset()
        self._in_speech = False
        self._speech_run_ms = 0
        self._hangover_left_ms = 0
        self._cache0 = np.zeros((1, N_MELS, 4), dtype=np.float32)
        self._cache1 = np.zeros((1, 80, 8), dtype=np.float32)
        self._cache2 = np.zeros((1, 80, 8), dtype=np.float32)
        self._hidden = np.zeros((1, 1, GRU_HIDDEN), dtype=np.float32)
        self._init_state_from_session()

    def _init_state_from_session(self) -> None:
        shapes = {item.name: item.shape for item in self.session.get_inputs()}

        def zeros(name: str, fallback: tuple[int, ...]) -> np.ndarray:
            shape = shapes.get(name, fallback)
            resolved = []
            for dim, default in zip(shape, fallback, strict=False):
                resolved.append(int(dim) if isinstance(dim, int) and dim > 0 else default)
            if len(resolved) != len(fallback):
                resolved = list(fallback)
            return np.zeros(tuple(resolved), dtype=np.float32)

        self._cache0 = zeros("cache0", (1, N_MELS, 4))
        self._cache1 = zeros("cache1", (1, 80, 8))
        self._cache2 = zeros("cache2", (1, 80, 8))
        self._hidden = zeros("h_in", (1, 1, GRU_HIDDEN))

    def infer_prob(self, frame: np.ndarray | bytes) -> float:
        logmel = self.features.process_frame(frame)
        feat = logmel.reshape(1, N_MELS).astype(np.float32)
        outputs = self.session.run(
            None,
            {
                "feat": feat,
                "cache0": self._cache0,
                "cache1": self._cache1,
                "cache2": self._cache2,
                "h_in": self._hidden,
            },
        )
        prob, self._cache0, self._cache1, self._cache2, self._hidden = outputs
        return float(np.asarray(prob).reshape(-1)[0])

    def process_frame(self, frame: np.ndarray | bytes) -> dict[str, float | bool]:
        prob = self.infer_prob(frame)
        frame_ms = int(self.config.frame_ms)
        if self._in_speech:
            speaking = prob >= self.config.low_threshold
        else:
            speaking = prob >= self.config.high_threshold

        if speaking:
            self._speech_run_ms += frame_ms
            self._hangover_left_ms = self.config.hangover_ms
            if not self._in_speech and self._speech_run_ms >= self.config.min_speech_ms:
                self._in_speech = True
        else:
            if self._in_speech and self._hangover_left_ms > 0:
                self._hangover_left_ms = max(0, self._hangover_left_ms - frame_ms)
                speaking = True
            else:
                self._in_speech = False
                self._speech_run_ms = 0
                self._hangover_left_ms = 0

        return {
            "probability": prob,
            "is_speech": bool(self._in_speech or speaking),
            "raw_speech": bool(speaking),
        }

    def process_pcm(self, pcm: np.ndarray | bytes) -> np.ndarray:
        wav = as_float_mono(pcm)
        hop = self.frame_samples
        n_frames = int(wav.size // hop)
        probs = np.empty(n_frames, dtype=np.float32)
        self.reset()
        for index in range(n_frames):
            start = index * hop
            probs[index] = self.infer_prob(wav[start : start + hop])
        return probs


class TorchStreamingRuntime:
    """PyTorch streaming path used for parity checks against ONNX Runtime."""

    def __init__(self, model: NeuralVad) -> None:
        import torch

        self.torch = torch
        self.model = model.eval()
        self.features = CausalLogMel()
        self.reset()

    def reset(self) -> None:
        self.features.reset()
        self.state = self.model.init_state(batch=1)

    def infer_prob(self, frame: np.ndarray | bytes) -> float:
        logmel = self.features.process_frame(frame)
        feat = self.torch.from_numpy(logmel.reshape(1, N_MELS))
        with self.torch.no_grad():
            prob, self.state = self.model.forward_stream(feat, self.state)
        return float(prob.reshape(-1)[0].item())

    def process_pcm(self, pcm: np.ndarray | bytes) -> np.ndarray:
        wav = as_float_mono(pcm)
        n_frames = int(wav.size // HOP_LENGTH)
        probs = np.empty(n_frames, dtype=np.float32)
        self.reset()
        for index in range(n_frames):
            start = index * HOP_LENGTH
            probs[index] = self.infer_prob(wav[start : start + HOP_LENGTH])
        return probs
