"""Tests for the causal streaming neural voice activity detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnxruntime = pytest.importorskip("onnxruntime")

from neural_vad.config import HOP_LENGTH, MAX_ONNX_BYTES, N_MELS, PARAM_MAX, PARAM_MIN
from neural_vad.data import make_synthetic_eval_set, synthesize_clip
from neural_vad.export import export_checkpoint, load_model, streaming_parity
from neural_vad.features import CausalLogMel, extract_logmel
from neural_vad.model import NeuralVad, assert_parameter_budget, count_parameters
from neural_vad.runtime import NeuralVadRuntime, TorchStreamingRuntime
from neural_vad.train import main as train_main
from neural_vad.benchmark import main as benchmark_main


def test_parameter_budget() -> None:
    model = NeuralVad()
    n_params = count_parameters(model)
    assert PARAM_MIN <= n_params <= PARAM_MAX
    assert assert_parameter_budget(model) == n_params


def test_feature_extractor_is_causal_and_matches_streaming() -> None:
    rng = np.random.default_rng(0)
    wav = rng.normal(0.0, 0.1, size=HOP_LENGTH * 12).astype(np.float32)
    extractor = CausalLogMel()
    batch = extractor.extract(wav)
    streamed = extractor.stream_extract(wav)
    assert batch.shape == (12, N_MELS)
    np.testing.assert_allclose(batch, streamed, atol=1e-5)

    mutated = wav.copy()
    mutated[HOP_LENGTH * 8 :] = rng.normal(0.0, 0.8, size=mutated.size - HOP_LENGTH * 8)
    mutated_feats = extract_logmel(mutated)
    np.testing.assert_allclose(batch[:8], mutated_feats[:8], atol=1e-6)


def test_causal_streaming_invariance() -> None:
    torch.manual_seed(0)
    model = NeuralVad().eval()
    features = torch.randn(1, 16, N_MELS)
    with torch.no_grad():
        baseline, _ = model(features)
        streamed = model.stream_probs(features)
        mutated = features.clone()
        mutated[:, 10:, :] = torch.randn(1, 6, N_MELS)
        mutated_logits, _ = model(mutated)
        mutated_stream = model.stream_probs(mutated)
    torch.testing.assert_close(torch.sigmoid(baseline), streamed, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(baseline[:, :10], mutated_logits[:, :10], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(streamed[:, :10], mutated_stream[:, :10], atol=1e-5, rtol=1e-5)


def test_synthetic_clip_has_speech_and_silence() -> None:
    clip = synthesize_clip(np.random.default_rng(1), duration_s=1.4)
    labels = clip["labels"]
    assert labels.size > 10
    assert labels.max() == 1.0
    assert labels.min() == 0.0
    assert clip["features"].shape[1] == N_MELS


def test_synthetic_train_export_runtime_and_benchmark(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    rc = train_main(
        [
            "--synthetic",
            "--n-synth",
            "24",
            "--duration-s",
            "1.2",
            "--epochs",
            "3",
            "--qat-epochs",
            "1",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--out",
            str(artifacts),
            "--export",
        ]
    )
    assert rc == 0
    onnx_path = artifacts / "vad_int8.onnx"
    assert onnx_path.exists()
    size_bytes = onnx_path.stat().st_size
    assert size_bytes < MAX_ONNX_BYTES
    assert size_bytes < 100 * 1024

    model = load_model(artifacts / "best.pt")
    clip = make_synthetic_eval_set(n_clips=1, duration_s=1.2, seed=5)[0]
    parity = streaming_parity(model, onnx_path, clip["waveform"], atol=0.35)
    assert parity["frames"] > 0

    runtime = NeuralVadRuntime(onnx_path)
    probs = runtime.process_pcm(clip["waveform"])
    assert probs.shape[0] == clip["waveform"].size // HOP_LENGTH
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    torch_probs = TorchStreamingRuntime(model).process_pcm(clip["waveform"])
    assert torch_probs.shape == probs.shape

    runtime.reset()
    decision = runtime.process_frame(clip["waveform"][:HOP_LENGTH])
    assert "probability" in decision
    assert "is_speech" in decision

    bench_json = tmp_path / "bench.json"
    bench_rc = benchmark_main(
        [
            "--model",
            str(onnx_path),
            "--synthetic",
            "--n-eval",
            "4",
            "--duration-s",
            "1.2",
            "--out",
            str(bench_json),
        ]
    )
    assert bench_rc == 0
    assert bench_json.exists()
    table = bench_json.with_suffix(".md").read_text(encoding="utf-8")
    assert "ROC-AUC" in table
    assert "neural_vad INT8" in table
    assert "VaaniStream DSP" in table
