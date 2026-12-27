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

from neural_vad.config import MAX_ONNX_BYTES
from neural_vad.data import VadDataset, collate_batch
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


@torch.no_grad()
def evaluate(model: NeuralVad, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_frames = 0.0
    correct = 0.0
    for batch in loader:
        features = torch.from_numpy(batch["features"]).to(device)
        labels = torch.from_numpy(batch["labels"]).to(device)
        mask = torch.from_numpy(batch["mask"]).to(device)
        logits, _ = model(features)
        loss = masked_bce(logits, labels, mask)
        frames = float(mask.sum().item())
        total_loss += float(loss.item()) * frames
        total_frames += frames
        pred = (torch.sigmoid(logits) >= 0.5).float()
        correct += float(((pred == labels) * mask).sum().item())
    model.train()
    return {
        "loss": total_loss / max(total_frames, 1.0),
        "accuracy": correct / max(total_frames, 1.0),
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
            "gru_hidden": model.gru_hidden,
        },
        path,
    )


def train(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = resolve_device(args.device)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    hf_names = [item.strip() for item in args.hf_datasets.split(",") if item.strip()]
    train_set = VadDataset(
        synthetic=args.synthetic,
        n_synth=args.n_synth,
        duration_s=args.duration_s,
        seed=args.seed,
        data_root=args.data_root,
        hf_datasets=hf_names or None,
        max_hf_items=args.max_hf_items,
        augment=not args.no_augment,
        label_mode=args.label_mode,
        noise_dir=args.noise_dir,
        rir_dir=args.rir_dir,
    )
    val_set = VadDataset(
        synthetic=True,
        n_synth=max(8, args.n_synth // 4) if args.synthetic else 12,
        duration_s=args.duration_s,
        seed=args.seed + 99,
        augment=False,
        label_mode="energy",
    )

    model = build_model().to(device)
    n_params = assert_parameter_budget(model)
    print(f"device={device} parameters={n_params} train_clips={len(train_set)} val_clips={len(val_set)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    train_loader = iterate_loader(train_set, args.batch_size, shuffle=True)
    val_loader = iterate_loader(val_set, args.batch_size, shuffle=False)

    pos_weight = None
    if args.pos_weight > 0:
        pos_weight = torch.tensor([args.pos_weight], device=device)

    best_val = math.inf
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
            "lr": float(scheduler.get_last_lr()[0]),
            "qat": use_qat,
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.3f} "
            f"qat={use_qat}"
        )
        save_checkpoint(last_path, model, optimizer, epoch, row)
        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            save_checkpoint(best_path, model, optimizer, epoch, row)

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"wrote {best_path} and {last_path}")

    if args.export:
        from neural_vad.export import export_checkpoint

        onnx_path = output_dir / "vad_int8.onnx"
        export_checkpoint(best_path, onnx_path, calibration_clips=min(8, len(train_set)))
        size_bytes = onnx_path.stat().st_size
        print(f"exported {onnx_path} ({size_bytes / 1024:.2f} KB)")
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
