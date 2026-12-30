# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Industry turn-detector baselines used by the end-of-turn benchmark.

* FixedSilenceTimer: end the turn once silence reaches a fixed duration.
* LiveKitTurnDetector: the real open-weights LiveKit multilingual turn
  detector (livekit/turn-detector, revision v0.4.1-intl, INT8 ONNX) run on
  CPU with the same preprocessing, chat formatting and per-language
  thresholds as livekit-plugins-turn-detector.
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "turn_models"


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    """Return the LiveKit model directory from an argument, env var, or repo path."""
    if model_dir is not None:
        return Path(model_dir)
    env = os.environ.get("VAANI_TURN_MODEL_DIR")
    if env:
        return Path(env)
    return DEFAULT_MODEL_DIR


MODEL_DIR = resolve_model_dir()


class FixedSilenceTimer:
    def __init__(self, silence_ms: float) -> None:
        self.silence_ms = float(silence_ms)

    def predict(self, text: str, pause_ms: float, language: str | None = None) -> tuple[bool, float]:
        return float(pause_ms) >= self.silence_ms, min(1.0, float(pause_ms) / max(self.silence_ms, 1.0))


class LiveKitTurnDetector:
    """Text-only end-of-utterance probability from the LiveKit multilingual model."""

    MIN_DELAY_MS = 500.0   # LiveKit default endpointing min_delay = 0.5 s
    MAX_DELAY_MS = 3000.0  # LiveKit default endpointing max_delay = 3.0 s

    def __init__(self, threads: int = 4, model_dir: str | Path | None = None) -> None:
        import json

        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_dir = resolve_model_dir(model_dir)
        self._np = np
        tok = Tokenizer.from_file(str(self.model_dir / "livekit_tokenizer.json"))
        self._tok = tok.compile() if hasattr(tok, "compile") else tok
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_dir / "livekit_q8.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.languages = json.loads((self.model_dir / "livekit_languages.json").read_text())
        self._cache: dict[str, float] = {}

    @staticmethod
    def normalize(text: str) -> str:
        text = unicodedata.normalize("NFKC", (text or "").lower())
        text = "".join(
            ch for ch in text if not (unicodedata.category(ch).startswith("P") and ch not in ["'", "-"])
        )
        return re.sub(r"\s+", " ", text).strip()

    def probability(self, text: str) -> float:
        if text in self._cache:
            return self._cache[text]
        formatted = "<|im_start|>user\n" + self.normalize(text)
        ids = self._tok.encode(formatted, add_special_tokens=False).ids[-128:]
        out = self._session.run(None, {"input_ids": self._np.array([ids], dtype=self._np.int64)})[0]
        prob = float(out.flatten()[-1])
        self._cache[text] = prob
        return prob

    def threshold(self, language: str | None) -> float:
        # Only Hindi and English are officially supported among our languages.
        if language == "indian_english":
            return float(self.languages["en"]["threshold"])
        return float(self.languages["hi"]["threshold"])

    def predict(self, text: str, pause_ms: float, language: str | None = None) -> tuple[bool, float]:
        prob = self.probability(text)
        if pause_ms >= self.MAX_DELAY_MS:
            return True, prob
        if pause_ms < self.MIN_DELAY_MS:
            return False, prob
        return prob >= self.threshold(language), prob

    def footprint_bytes(self) -> int:
        return sum((self.model_dir / n).stat().st_size for n in ("livekit_q8.onnx", "livekit_tokenizer.json"))
