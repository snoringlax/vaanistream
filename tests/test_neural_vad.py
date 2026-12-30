# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Tests for the causal streaming neural voice activity detector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnxruntime = pytest.importorskip("onnxruntime")

from neural_vad.config import HOP_LENGTH, MAX_ONNX_BYTES, N_MELS, PARAM_MAX, PARAM_MIN, SAMPLE_RATE
from neural_vad.data import (
    VadDataset,
    load_ava_or_folder,
    make_pure_noise_clip,
    make_synthetic_eval_set,
    parse_ava_speech_csv,
    split_train_val_indices,
    synthesize_clip,
)
from neural_vad.export import export_checkpoint, load_model, streaming_parity
from neural_vad.features import CausalLogMel, extract_logmel
from neural_vad.model import NeuralVad, assert_parameter_budget, build_model, count_parameters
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
    assert "Hours" in table
    payload = __import__("json").loads(bench_json.read_text(encoding="utf-8"))
    assert payload["hours"] > 0
    assert payload["frames"] > 0
    assert "by_language" in payload
    assert "by_snr" in payload


def _write_wav(path: Path, wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(wav, dtype=np.float32), sample_rate)


def test_real_validation_split_is_deterministic_and_held_out(tmp_path: Path) -> None:
    speech_dir = tmp_path / "speech"
    rng = np.random.default_rng(0)
    for index in range(10):
        wav = rng.normal(0.0, 0.1, size=SAMPLE_RATE).astype(np.float32)
        wav[2000:8000] += 0.3 * np.sin(2 * np.pi * 180 * np.arange(6000) / SAMPLE_RATE)
        _write_wav(speech_dir / f"utt_{index:02d}.wav", wav)

    train_idx, val_idx = split_train_val_indices(10, val_fraction=0.1, seed=0)
    train_idx_b, val_idx_b = split_train_val_indices(10, val_fraction=0.1, seed=0)
    assert train_idx == train_idx_b
    assert val_idx == val_idx_b
    assert len(val_idx) == 1
    assert set(train_idx).isdisjoint(val_idx)
    assert len(train_idx) + len(val_idx) == 10

    artifacts = tmp_path / "artifacts"
    rc = train_main(
        [
            "--data-root",
            str(tmp_path),
            "--val-fraction",
            "0.2",
            "--pure-noise-ratio",
            "0.15",
            "--max-ram-clips",
            "4",
            "--epochs",
            "1",
            "--qat-epochs",
            "0",
            "--batch-size",
            "4",
            "--duration-s",
            "1.0",
            "--device",
            "cpu",
            "--out",
            str(artifacts),
        ]
    )
    assert rc == 0
    history = __import__("json").loads((artifacts / "history.json").read_text(encoding="utf-8"))
    assert history[0]["val_kind"] == "real"
    assert "val_roc_auc" in history[0]
    payload = torch.load(artifacts / "best.pt", map_location="cpu", weights_only=False)
    assert payload["config"]["preset"] == "small"
    assert payload["preset"] == "small"


def test_pure_noise_negative_clips_have_zero_labels() -> None:
    clip = make_pure_noise_clip(np.random.default_rng(3), duration_s=1.0)
    assert clip["labels"].max() == 0.0
    assert clip["labels"].min() == 0.0
    assert clip["features"].shape[1] == N_MELS

    dataset = VadDataset(
        synthetic=True,
        n_synth=8,
        duration_s=1.0,
        seed=1,
        pure_noise_ratio=0.15,
        augment=True,
        spec_augment=True,
    )
    zero_label_clips = 0
    for index in range(len(dataset)):
        item = dataset[index]
        if float(np.max(item["labels"])) == 0.0:
            zero_label_clips += 1
    assert zero_label_clips >= 1
    assert len(dataset) > 8


def test_max100k_preset_exports_under_100kb_with_streaming_parity(tmp_path: Path) -> None:
    model = build_model("max100k")
    n_params = count_parameters(model)
    assert 65_000 <= n_params <= 75_000
    assert_parameter_budget(model, preset="max100k")

    checkpoint = tmp_path / "max100k.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "preset": "max100k",
            "config": model.architecture_config(),
            "n_mels": model.n_mels,
            "conv_channels": model.conv_channels,
            "gru_hidden": model.gru_hidden,
            "param_count": n_params,
        },
        checkpoint,
    )
    loaded = load_model(checkpoint)
    assert loaded.preset == "max100k"
    assert loaded.conv_channels == model.conv_channels
    assert loaded.gru_hidden == model.gru_hidden

    onnx_path = tmp_path / "vad_max100k_int8.onnx"
    export_checkpoint(checkpoint, onnx_path, calibration_clips=2)
    size_bytes = onnx_path.stat().st_size
    assert size_bytes < MAX_ONNX_BYTES
    assert size_bytes < 100 * 1024

    clip = make_synthetic_eval_set(n_clips=1, duration_s=1.2, seed=9)[0]
    parity = streaming_parity(loaded, onnx_path, clip["waveform"], atol=0.35)
    assert parity["frames"] > 0
    runtime = NeuralVadRuntime(onnx_path)
    probs = runtime.process_pcm(clip["waveform"])
    assert probs.shape[0] == clip["waveform"].size // HOP_LENGTH


def test_ava_speech_csv_maps_human_labels(tmp_path: Path) -> None:
    wav = np.zeros(SAMPLE_RATE, dtype=np.float32)
    wav[3200:9600] = 0.2
    _write_wav(tmp_path / "abc123.wav", wav)
    csv_path = tmp_path / "ava_speech_labels_v1.csv"
    csv_path.write_text(
        "\n".join(
            [
                "video_id,start_sec,end_sec,label",
                "abc123,0.00,0.20,NO_SPEECH",
                "abc123,0.20,0.60,CLEAN_SPEECH",
                "abc123,0.60,0.75,SPEECH_WITH_MUSIC",
                "abc123,0.75,0.90,SPEECH_WITH_NOISE",
                "abc123,0.90,1.00,NO_SPEECH",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed = parse_ava_speech_csv(csv_path)
    assert "abc123" in parsed
    assert parsed["abc123"][1][2] == "CLEAN_SPEECH"

    clips = load_ava_or_folder(csv_path, audio_root=tmp_path)
    assert len(clips) == 1
    labels = clips[0]["labels"]
    # 20 ms frames: speech from 0.20s to 0.90s should be positive.
    assert labels[0] == 0.0
    assert labels[15] == 1.0
    assert labels[35] == 1.0
    assert labels[40] == 1.0
    assert labels[-1] == 0.0
    assert "NO_SPEECH".lower() not in {"clean_speech"}
    # NO_SPEECH must not be treated as speech just because the token contains "speech".
    assert float(labels[:8].max()) == 0.0
