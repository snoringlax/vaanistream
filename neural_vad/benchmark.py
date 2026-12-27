"""Head-to-head benchmark against Silero and the VaaniStream DSP baseline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from neural_vad.config import HOP_LENGTH, MAX_ONNX_BYTES, SAMPLE_RATE
from neural_vad.data import load_ava_or_folder, make_synthetic_eval_set
from neural_vad.features import as_float_mono
from neural_vad.metrics import summarize_scores
from neural_vad.model import NeuralVad, count_parameters
from neural_vad.runtime import NeuralVadRuntime
from vaanistream.vad import LocalVad


def _align_scores(scores: np.ndarray, n_frames: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if scores.size == n_frames:
        return scores
    if scores.size == 0:
        return np.zeros(n_frames, dtype=np.float32)
    src_x = np.linspace(0.0, 1.0, scores.size, endpoint=False)
    dst_x = np.linspace(0.0, 1.0, n_frames, endpoint=False)
    return np.interp(dst_x, src_x, scores).astype(np.float32)


def dsp_scores(wav: np.ndarray) -> tuple[np.ndarray, float]:
    vad = LocalVad()
    hop = vad.frame_samples
    samples = as_float_mono(wav)
    n_frames = samples.size // hop
    scores = np.zeros(n_frames, dtype=np.float32)
    start = time.perf_counter()
    for index in range(n_frames):
        frame = samples[index * hop : (index + 1) * hop]
        feats = vad.features(frame)
        scores[index] = 1.0 if feats.is_speech else 0.0
    elapsed = time.perf_counter() - start
    latency = 1000.0 * elapsed / max(n_frames, 1)
    return scores, latency


def silero_scores(wav: np.ndarray) -> tuple[np.ndarray, float, dict[str, Any]] | None:
    try:
        import torch
        from silero_vad import load_silero_vad
    except Exception:
        try:
            import torch

            model, _utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                trust_repo=True,
            )
        except Exception:
            return None
    else:
        model = load_silero_vad(onnx=True)

    samples = torch.from_numpy(as_float_mono(wav))
    window = 512
    model.reset_states()
    probs: list[float] = []
    start = time.perf_counter()
    for offset in range(0, samples.numel() - window + 1, window):
        chunk = samples[offset : offset + window]
        probs.append(float(model(chunk, SAMPLE_RATE).reshape(-1)[0].item()))
    elapsed = time.perf_counter() - start
    latency = 1000.0 * elapsed / max(len(probs), 1)
    info = {"frame_ms": 32, "parameters": None, "size_kb": None}
    return np.asarray(probs, dtype=np.float32), latency, info


def neural_scores(runtime: NeuralVadRuntime, wav: np.ndarray) -> tuple[np.ndarray, float]:
    samples = as_float_mono(wav)
    n_frames = samples.size // runtime.frame_samples
    runtime.reset()
    start = time.perf_counter()
    scores = np.empty(n_frames, dtype=np.float32)
    for index in range(n_frames):
        frame = samples[index * runtime.frame_samples : (index + 1) * runtime.frame_samples]
        scores[index] = runtime.infer_prob(frame)
    elapsed = time.perf_counter() - start
    latency = 1000.0 * elapsed / max(n_frames, 1)
    return scores, latency


def _concat_eval(
    clips: list[dict[str, np.ndarray]],
    scorer: Callable[[np.ndarray], tuple[np.ndarray, float]],
) -> tuple[np.ndarray, np.ndarray, float]:
    labels_all: list[np.ndarray] = []
    scores_all: list[np.ndarray] = []
    latencies: list[float] = []
    for clip in clips:
        wav = clip["waveform"]
        labels = clip["labels"]
        scores, latency = scorer(wav)
        n = min(labels.shape[0], wav.size // HOP_LENGTH)
        labels_all.append(labels[:n])
        scores_all.append(_align_scores(scores, n))
        latencies.append(latency)
    return (
        np.concatenate(labels_all) if labels_all else np.zeros(0, dtype=np.float32),
        np.concatenate(scores_all) if scores_all else np.zeros(0, dtype=np.float32),
        float(np.mean(latencies) if latencies else 0.0),
    )


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def markdown_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "Model",
        "Model Size (KB)",
        "Parameters",
        "ROC-AUC",
        "F1",
        "FAR @ 1% Miss",
        "FAR @ 5% Miss",
        "CPU Latency (ms/frame)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["name"]),
                    _fmt(row.get("size_kb"), 2),
                    "n/a" if row.get("parameters") is None else str(row["parameters"]),
                    _fmt(row.get("roc_auc")),
                    _fmt(row.get("f1")),
                    _fmt(row.get("far_at_1pct_miss")),
                    _fmt(row.get("far_at_5pct_miss")),
                    _fmt(row.get("latency_ms"), 3),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def load_eval_clips(args: argparse.Namespace) -> list[dict[str, np.ndarray]]:
    if args.synthetic:
        return make_synthetic_eval_set(n_clips=args.n_eval, duration_s=args.duration_s, seed=args.seed)
    if args.eval_dir:
        clips = load_ava_or_folder(args.eval_dir)
        if not clips:
            raise RuntimeError(f"no evaluation audio found in {args.eval_dir}")
        return clips
    raise RuntimeError("provide --synthetic or --eval-dir")


def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"missing ONNX model: {model_path}")
    size_bytes = model_path.stat().st_size
    if size_bytes >= MAX_ONNX_BYTES:
        raise AssertionError(f"model size {size_bytes} is not < {MAX_ONNX_BYTES}")

    clips = load_eval_clips(args)
    runtime = NeuralVadRuntime(model_path)
    n_params = count_parameters(NeuralVad())

    def neural_scorer(wav: np.ndarray) -> tuple[np.ndarray, float]:
        return neural_scores(runtime, wav)

    labels, scores, latency = _concat_eval(clips, neural_scorer)
    neural_metrics = summarize_scores(labels, scores, threshold=0.5)
    rows = [
        {
            "name": "neural_vad INT8",
            "size_kb": size_bytes / 1024.0,
            "parameters": n_params,
            "latency_ms": latency,
            **neural_metrics,
        }
    ]

    dsp_labels, dsp_pred, dsp_latency = _concat_eval(clips, dsp_scores)
    dsp_metrics = summarize_scores(dsp_labels, dsp_pred, threshold=0.5)
    rows.append(
        {
            "name": "VaaniStream DSP",
            "size_kb": 0.0,
            "parameters": 0,
            "latency_ms": dsp_latency,
            **dsp_metrics,
        }
    )

    silero_available = False
    if not args.skip_silero:
        probe = silero_scores(clips[0]["waveform"])
        if probe is None:
            print("Silero voice activity detector is unavailable offline; skipping that row.")
        else:
            silero_available = True

            def silero_scorer(wav: np.ndarray) -> tuple[np.ndarray, float]:
                result = silero_scores(wav)
                if result is None:
                    n_frames = as_float_mono(wav).size // HOP_LENGTH
                    return np.zeros(n_frames, dtype=np.float32), 0.0
                scores_32, latency_ms, _info = result
                return scores_32, latency_ms

            s_labels, s_scores, s_latency = _concat_eval(clips, silero_scorer)
            s_metrics = summarize_scores(s_labels, s_scores, threshold=0.5)
            silero_size = None
            try:
                import silero_vad
                from pathlib import Path as _Path

                package_dir = _Path(silero_vad.__file__).resolve().parent
                onnx_files = list(package_dir.rglob("*.onnx"))
                jit_files = list(package_dir.rglob("*.jit"))
                chosen = onnx_files[0] if onnx_files else (jit_files[0] if jit_files else None)
                if chosen is not None:
                    silero_size = chosen.stat().st_size / 1024.0
            except Exception:
                silero_size = None
            rows.append(
                {
                    "name": "Silero VAD",
                    "size_kb": silero_size,
                    "parameters": None,
                    "latency_ms": s_latency,
                    **s_metrics,
                }
            )

    table = markdown_table(rows)
    print(table)
    payload = {
        "model": str(model_path),
        "size_bytes": size_bytes,
        "n_clips": len(clips),
        "silero_available": silero_available,
        "rows": rows,
        "markdown": table,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text(table + "\n", encoding="utf-8")
    print(f"wrote {out_path} and {md_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark neural VAD against Silero and DSP")
    parser.add_argument("--model", type=str, default="neural_vad/artifacts/vad_int8.onnx")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--eval-dir", type=str, default=None)
    parser.add_argument("--n-eval", type=int, default=12)
    parser.add_argument("--duration-s", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--skip-silero", action="store_true")
    parser.add_argument("--out", type=str, default="results/neural_vad_benchmark.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.synthetic and not args.eval_dir:
        args.synthetic = True
    benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
