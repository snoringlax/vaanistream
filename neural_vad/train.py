# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Train the causal streaming neural voice activity detector."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from neural_vad.config import DEFAULT_PRESET, MAX_ONNX_BYTES
from neural_vad.data import (
    VadDataset,
    collect_folder_sources,
    collect_hf_speech_sources,
    collect_local_speech_sources,
    collate_batch,
    split_train_val_indices,
)
from neural_vad.metrics import roc_auc
from neural_vad.model import NeuralVad, assert_parameter_budget, build_model, count_parameters


class TorchVadDataset(Dataset):
    def __init__(self, dataset: VadDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        return self.dataset[index]


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight: torch.Tensor, num_bits: int = 8) -> torch.Tensor:  # type: ignore[override]
        qmin = -(2 ** (num_bits - 1))
        qmax = 2 ** (num_bits - 1) - 1
        max_abs = weight.detach().abs().max().clamp_min(1e-8)
        scale = max_abs / qmax
        quantized = torch.clamp(torch.round(weight / scale), qmin, qmax) * scale
        return quantized

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore[override]
        return grad_output, None


def apply_qat_weights(model: nn.Module) -> list[tuple[nn.Module, str, torch.Tensor]]:
    """Replace Conv/Linear/GRU weights with fake-quantized copies for QAT."""
    restored: list[tuple[nn.Module, str, torch.Tensor]] = []
    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            if param is None or param.ndim < 1:
                continue
            if not any(key in name for key in ("weight",)):
                continue
            restored.append((module, name, param.data.clone()))
            fake = FakeQuantSTE.apply(param.data)
            param.data.copy_(fake)
    return restored


def restore_weights(restored: list[tuple[nn.Module, str, torch.Tensor]]) -> None:
    for module, name, original in restored:
        getattr(module, name).data.copy_(original)


def masked_bce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
        reduction="none",
        pos_weight=pos_weight,
    )
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def masked_distill(
    logits: torch.Tensor,
    soft_labels: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    loss = nn.functional.mse_loss(probs, soft_labels, reduction="none")
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def iterate_loader(dataset: VadDataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        TorchVadDataset(dataset),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_batch,
        num_workers=0,
    )


def log(message: str) -> None:
    print(message, flush=True)


@torch.no_grad()
def evaluate(model: NeuralVad, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_frames = 0.0
    correct = 0.0
    score_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    for batch in loader:
        features = torch.from_numpy(batch["features"]).to(device)
        labels = torch.from_numpy(batch["labels"]).to(device)
        mask = torch.from_numpy(batch["mask"]).to(device)
        logits, _ = model(features)
        hard_labels = (labels >= 0.5).float()
        loss = masked_bce(logits, hard_labels, mask)
        frames = float(mask.sum().item())
        total_loss += float(loss.item()) * frames
        total_frames += frames
        probs = torch.sigmoid(logits)
        pred = (probs >= 0.5).float()
        correct += float(((pred == hard_labels) * mask).sum().item())
        active = mask.reshape(-1) > 0.5
        score_chunks.append(probs.reshape(-1)[active].detach().cpu().numpy())
        label_chunks.append(hard_labels.reshape(-1)[active].detach().cpu().numpy())
    model.train()
    scores = np.concatenate(score_chunks) if score_chunks else np.zeros(0, dtype=np.float32)
    truths = np.concatenate(label_chunks) if label_chunks else np.zeros(0, dtype=np.float32)
    return {
        "loss": total_loss / max(total_frames, 1.0),
        "accuracy": correct / max(total_frames, 1.0),
        "roc_auc": float(roc_auc(truths, scores)),
        "frames": total_frames,
    }


def save_checkpoint(
    path: Path,
    model: NeuralVad,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "metrics": metrics,
            "param_count": count_parameters(model),
            "n_mels": model.n_mels,
            "conv_channels": model.conv_channels,
            "gru_hidden": model.gru_hidden,
            "preset": model.preset,
            "config": model.architecture_config(),
        },
        path,
    )


def _real_sources(args: argparse.Namespace) -> list:
    sources = []
    if args.data_root:
        sources.extend(collect_local_speech_sources(args.data_root))
    hf_names = [item.strip() for item in args.hf_datasets.split(",") if item.strip()]
    if hf_names:
        sources.extend(collect_hf_speech_sources(hf_names, max_items=args.max_hf_items))
    return sources


def build_train_val_sets(args: argparse.Namespace) -> tuple[VadDataset, VadDataset, str]:
    common = dict(
        duration_s=args.duration_s,
        seed=args.seed,
        label_mode=args.label_mode,
        noise_dir=args.noise_dir,
        rir_dir=args.rir_dir,
        max_ram_clips=args.max_ram_clips or None,
        max_clip_s=args.max_clip_s,
    )
    if args.synthetic:
        train_set = VadDataset(
            synthetic=True,
            n_synth=args.n_synth,
            augment=not args.no_augment,
            pure_noise_ratio=args.pure_noise_ratio,
            spec_augment=not args.no_augment,
            **common,
        )
        val_set = VadDataset(
            synthetic=True,
            n_synth=max(8, args.n_synth // 4),
            duration_s=args.duration_s,
            seed=args.seed + 99,
            augment=False,
            label_mode="energy",
            pure_noise_ratio=0.0,
            spec_augment=False,
        )
        return train_set, val_set, "synthetic"

    sources = _real_sources(args)
    if args.val_dir:
        train_sources = sources
        val_sources = collect_folder_sources(args.val_dir)
        if not val_sources:
            raise RuntimeError(f"no validation audio found in {args.val_dir}")
    else:
        if len(sources) < 2:
            raise RuntimeError("need at least two real-speech clips to make a held-out validation split")
        train_idx, val_idx = split_train_val_indices(len(sources), args.val_fraction, args.seed)
        train_sources = [sources[i] for i in train_idx]
        val_sources = [sources[i] for i in val_idx]
    train_set = VadDataset(
        sources=train_sources,
        data_root=args.data_root,
        augment=not args.no_augment,
        pure_noise_ratio=args.pure_noise_ratio,
        spec_augment=not args.no_augment,
        lazy=True,
        **common,
    )
    val_set = VadDataset(
        sources=val_sources,
        data_root=args.data_root,
        seed=args.seed + 99,
        augment=not args.no_augment,
        pure_noise_ratio=0.0,
        spec_augment=False,
        deterministic=True,
        lazy=True,
        duration_s=args.duration_s,
        label_mode=args.label_mode,
        noise_dir=args.noise_dir,
        rir_dir=args.rir_dir,
        max_ram_clips=args.max_ram_clips or None,
        max_clip_s=args.max_clip_s,
    )
    return train_set, val_set, "real"


def train(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_set, val_set, val_kind = build_train_val_sets(args)

    model = build_model(args.preset).to(device)
    n_params = assert_parameter_budget(model, preset=args.preset)
    log(
        f"device={device} preset={args.preset} parameters={n_params} "
        f"train_clips={len(train_set)} val_clips={len(val_set)} val_kind={val_kind}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    train_loader = iterate_loader(train_set, args.batch_size, shuffle=True)
    val_loader = iterate_loader(val_set, args.batch_size, shuffle=False)

    pos_weight = None
    if args.pos_weight > 0:
        pos_weight = torch.tensor([args.pos_weight], device=device)

    best_score = -math.inf if val_kind == "real" else math.inf
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    history: list[dict[str, Any]] = []

    qat_start = args.epochs - args.qat_epochs if args.qat_epochs > 0 else args.epochs + 1

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0.0
        use_qat = epoch >= qat_start
        for step, batch in enumerate(train_loader, start=1):
            features = torch.from_numpy(batch["features"]).to(device)
            labels = torch.from_numpy(batch["labels"]).to(device)
            mask = torch.from_numpy(batch["mask"]).to(device)
            restored = apply_qat_weights(model) if use_qat else []
            logits, _ = model(features)
            hard_labels = (labels >= 0.5).float() if args.label_mode == "silero" else labels
            loss = masked_bce(logits, hard_labels, mask, pos_weight=pos_weight)
            if args.distill_weight > 0:
                loss = loss + args.distill_weight * masked_distill(logits, labels, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if restored:
                restore_weights(restored)
            optimizer.step()
            frames = float(mask.sum().item())
            running += float(loss.item()) * frames
            seen += frames
            if args.max_steps and step >= args.max_steps:
                break
        scheduler.step()
        train_loss = running / max(seen, 1.0)
        val_metrics = evaluate(model, val_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_roc_auc": val_metrics["roc_auc"],
            "val_kind": val_kind,
            "lr": float(scheduler.get_last_lr()[0]),
            "qat": use_qat,
        }
        history.append(row)
        log(
            f"epoch {epoch:03d} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.3f} "
            f"val_roc_auc={val_metrics['roc_auc']:.3f} qat={use_qat}"
        )
        save_checkpoint(last_path, model, optimizer, epoch, row)
        if val_kind == "real":
            auc = val_metrics["roc_auc"]
            score = auc if not math.isnan(auc) else -val_metrics["loss"]
            improved = score > best_score
        else:
            score = val_metrics["loss"]
            improved = score < best_score
        if improved:
            best_score = score
            save_checkpoint(best_path, model, optimizer, epoch, row)

    if not best_path.exists():
        save_checkpoint(best_path, model, optimizer, args.epochs, history[-1] if history else {})
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"wrote {best_path} and {last_path}")

    if args.export:
        from neural_vad.export import export_checkpoint

        onnx_path = output_dir / "vad_int8.onnx"
        export_checkpoint(best_path, onnx_path, calibration_clips=min(8, len(train_set)))
        size_bytes = onnx_path.stat().st_size
        log(f"exported {onnx_path} ({size_bytes / 1024:.2f} KB)")
        if size_bytes >= MAX_ONNX_BYTES:
            raise SystemExit(f"INT8 ONNX is {size_bytes} bytes; must be < {MAX_ONNX_BYTES}")
    return best_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the streaming neural voice activity detector")
    parser.add_argument("--synthetic", action="store_true", help="train on in-memory synthetic mixtures")
    parser.add_argument("--n-synth", type=int, default=64)
    parser.add_argument("--duration-s", type=float, default=1.6)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--hf-datasets", type=str, default="")
    parser.add_argument("--max-hf-items", type=int, default=128)
    parser.add_argument("--noise-dir", type=str, default=None)
    parser.add_argument("--rir-dir", type=str, default=None)
    parser.add_argument("--label-mode", choices=("energy", "silero"), default="energy")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--preset", choices=("small", "max100k"), default=DEFAULT_PRESET)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--val-dir", type=str, default=None)
    parser.add_argument("--pure-noise-ratio", type=float, default=0.15)
    parser.add_argument("--max-ram-clips", type=int, default=0, help="cap cached processed clips; 0 keeps lazy loading unbounded by count")
    parser.add_argument("--max-clip-s", type=float, default=8.0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--qat-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--pos-weight", type=float, default=1.2)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="neural_vad/artifacts")
    parser.add_argument("--export", action="store_true", help="export INT8 ONNX after training")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.synthetic and not args.data_root and not args.hf_datasets:
        parser.error("provide --synthetic, --data-root, or --hf-datasets")
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
