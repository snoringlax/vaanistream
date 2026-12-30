# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Strictly causal streaming neural voice activity detector.

Architecture (~41K parameters):
  40-bin log-mel -> 3 causal depthwise-separable Conv1D blocks
  -> 1-layer GRU (hidden 64) -> linear speech logit.

The GRU hidden state is passed frame to frame as ``h_in`` / ``h_out``.
Convolution caches hold only left context, so inference is strictly causal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from neural_vad.config import (
    CONV_CHANNELS,
    DEFAULT_PRESET,
    DILATIONS,
    GRU_HIDDEN,
    KERNEL_SIZES,
    N_MELS,
    PARAM_MAX,
    PARAM_MIN,
    PRESETS,
)


def count_parameters(module: nn.Module) -> int:
    return int(sum(param.numel() for param in module.parameters() if param.requires_grad))


def resolve_preset(name: str | None = None) -> dict:
    key = (name or DEFAULT_PRESET).strip().lower()
    if key not in PRESETS:
        known = ", ".join(sorted(PRESETS))
        raise ValueError(f"unknown preset {name!r}; expected one of: {known}")
    preset = dict(PRESETS[key])
    preset["kernel_sizes"] = tuple(int(v) for v in preset["kernel_sizes"])
    preset["dilations"] = tuple(int(v) for v in preset["dilations"])
    return preset


def infer_preset_name(conv_channels: int, gru_hidden: int) -> str:
    for name, preset in PRESETS.items():
        if int(preset["conv_channels"]) == int(conv_channels) and int(preset["gru_hidden"]) == int(gru_hidden):
            return name
    return DEFAULT_PRESET


def architecture_config(
    *,
    preset: str | None = None,
    n_mels: int | None = None,
    conv_channels: int | None = None,
    gru_hidden: int | None = None,
    kernel_sizes: Sequence[int] | None = None,
    dilations: Sequence[int] | None = None,
) -> dict:
    base = resolve_preset(preset)
    config = {
        "preset": base["name"],
        "n_mels": int(n_mels if n_mels is not None else base["n_mels"]),
        "conv_channels": int(conv_channels if conv_channels is not None else base["conv_channels"]),
        "gru_hidden": int(gru_hidden if gru_hidden is not None else base["gru_hidden"]),
        "kernel_sizes": [int(v) for v in (kernel_sizes if kernel_sizes is not None else base["kernel_sizes"])],
        "dilations": [int(v) for v in (dilations if dilations is not None else base["dilations"])],
        "param_min": int(base["param_min"]),
        "param_max": int(base["param_max"]),
    }
    if preset is None and (conv_channels is not None or gru_hidden is not None):
        config["preset"] = infer_preset_name(config["conv_channels"], config["gru_hidden"])
        inferred = resolve_preset(config["preset"])
        config["param_min"] = int(inferred["param_min"])
        config["param_max"] = int(inferred["param_max"])
    return config


def config_from_checkpoint(payload: object) -> dict:
    if not isinstance(payload, dict):
        return architecture_config(preset=DEFAULT_PRESET)
    stored = payload.get("config") or payload.get("model_config") or {}
    if not isinstance(stored, dict):
        stored = {}
    preset = stored.get("preset") or payload.get("preset")
    gru_hidden = stored.get("gru_hidden", payload.get("gru_hidden"))
    conv_channels = stored.get("conv_channels", payload.get("conv_channels"))
    if not preset and gru_hidden is not None:
        preset = infer_preset_name(
            int(conv_channels) if conv_channels is not None else -1,
            int(gru_hidden),
        )
        if conv_channels is None:
            for name, candidate in PRESETS.items():
                if int(candidate["gru_hidden"]) == int(gru_hidden):
                    preset = name
                    break
    preset = preset or DEFAULT_PRESET
    return architecture_config(
        preset=str(preset),
        n_mels=stored.get("n_mels", payload.get("n_mels")),
        conv_channels=stored.get("conv_channels", payload.get("conv_channels")),
        gru_hidden=stored.get("gru_hidden", payload.get("gru_hidden")),
        kernel_sizes=stored.get("kernel_sizes"),
        dilations=stored.get("dilations"),
    )


class CausalDWSepBlock(nn.Module):
    """Causal depthwise-separable Conv1D block with left-only padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.pad = (self.kernel_size - 1) * self.dilation
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=self.kernel_size,
            dilation=self.dilation,
            groups=in_channels,
            bias=True,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=True)
        self.norm = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, T]
        padded = F.pad(x, (self.pad, 0))
        hidden = self.depthwise(padded)
        hidden = self.pointwise(hidden)
        hidden = self.norm(hidden)
        return self.act(hidden)

    def forward_stream(self, x: Tensor, cache: Tensor) -> tuple[Tensor, Tensor]:
        # x: [B, C, 1], cache: [B, C, pad]
        if self.pad == 0:
            hidden = self.depthwise(x)
            hidden = self.pointwise(hidden)
            hidden = self.norm(hidden)
            return self.act(hidden), cache
        joined = torch.cat([cache, x], dim=-1)
        hidden = self.depthwise(joined)
        hidden = self.pointwise(hidden)
        hidden = self.norm(hidden)
        new_cache = joined[:, :, -self.pad :]
        return self.act(hidden), new_cache

    def empty_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return torch.zeros(batch, self.depthwise.in_channels, self.pad, device=device, dtype=dtype)


@dataclass
class StreamState:
    caches: list[Tensor]
    hidden: Tensor


class NeuralVad(nn.Module):
    """Causal convolutional-recurrent voice activity detector."""

    def __init__(
        self,
        n_mels: int = N_MELS,
        conv_channels: int = CONV_CHANNELS,
        gru_hidden: int = GRU_HIDDEN,
        kernel_sizes: Sequence[int] = KERNEL_SIZES,
        dilations: Sequence[int] = DILATIONS,
        preset: str = DEFAULT_PRESET,
    ) -> None:
        super().__init__()
        if len(kernel_sizes) != 3 or len(dilations) != 3:
            raise ValueError("expected three convolution kernel sizes and dilations")
        self.n_mels = int(n_mels)
        self.conv_channels = int(conv_channels)
        self.gru_hidden = int(gru_hidden)
        self.kernel_sizes = tuple(int(v) for v in kernel_sizes)
        self.dilations = tuple(int(v) for v in dilations)
        self.preset = str(preset or infer_preset_name(self.conv_channels, self.gru_hidden))
        channels = [self.n_mels, self.conv_channels, self.conv_channels, self.gru_hidden]
        blocks = []
        for index in range(3):
            blocks.append(
                CausalDWSepBlock(
                    channels[index],
                    channels[index + 1],
                    kernel_size=int(self.kernel_sizes[index]),
                    dilation=int(self.dilations[index]),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.gru = nn.GRU(
            input_size=self.gru_hidden,
            hidden_size=self.gru_hidden,
            num_layers=1,
            batch_first=True,
        )
        self.proj = nn.Linear(self.gru_hidden, 1)

    def init_state(
        self,
        batch: int = 1,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> StreamState:
        device = device or next(self.parameters()).device
        caches = [block.empty_cache(batch, device, dtype) for block in self.blocks]
        hidden = torch.zeros(1, batch, self.gru_hidden, device=device, dtype=dtype)
        return StreamState(caches=caches, hidden=hidden)

    def forward(self, features: Tensor, hidden: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Batch forward.

        Args:
            features: ``[B, T, n_mels]`` log-mel frames.
            hidden: optional GRU state ``[1, B, hidden]``.

        Returns:
            logits ``[B, T]`` and the final GRU hidden state.
        """
        if features.dim() != 3:
            raise ValueError(f"expected [B, T, n_mels], got {tuple(features.shape)}")
        x = features.transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = x.transpose(1, 2)
        recurrent, hidden_out = self.gru(x, hidden)
        logits = self.proj(recurrent).squeeze(-1)
        return logits, hidden_out

    def forward_stream(
        self,
        feature_frame: Tensor,
        state: StreamState,
    ) -> tuple[Tensor, StreamState]:
        """One-frame streaming step.

        Args:
            feature_frame: ``[B, n_mels]`` or ``[B, 1, n_mels]``.
            state: convolution caches plus GRU hidden state.

        Returns:
            speech probability ``[B]`` and the updated state.
        """
        if feature_frame.dim() == 2:
            x = feature_frame.unsqueeze(-1)
        elif feature_frame.dim() == 3:
            x = feature_frame.transpose(1, 2)
        else:
            raise ValueError("feature_frame must be [B, n_mels] or [B, 1, n_mels]")
        new_caches: list[Tensor] = []
        for block, cache in zip(self.blocks, state.caches, strict=True):
            x, new_cache = block.forward_stream(x, cache)
            new_caches.append(new_cache)
        recurrent_in = x.transpose(1, 2)
        recurrent, hidden_out = self.gru(recurrent_in, state.hidden)
        logit = self.proj(recurrent).squeeze(-1).squeeze(-1)
        prob = torch.sigmoid(logit)
        return prob, StreamState(caches=new_caches, hidden=hidden_out)

    def stream_probs(self, features: Tensor) -> Tensor:
        """Frame-by-frame streaming probabilities for a batch of sequences."""
        batch, time, _ = features.shape
        state = self.init_state(batch=batch, device=features.device, dtype=features.dtype)
        probs = []
        for index in range(time):
            prob, state = self.forward_stream(features[:, index, :], state)
            probs.append(prob)
        return torch.stack(probs, dim=1)

    def architecture_config(self) -> dict:
        return architecture_config(
            preset=self.preset,
            n_mels=self.n_mels,
            conv_channels=self.conv_channels,
            gru_hidden=self.gru_hidden,
            kernel_sizes=self.kernel_sizes,
            dilations=self.dilations,
        )

    @classmethod
    def from_config(cls, config: dict | None = None) -> "NeuralVad":
        payload = config or {}
        resolved = architecture_config(
            preset=payload.get("preset"),
            n_mels=payload.get("n_mels"),
            conv_channels=payload.get("conv_channels"),
            gru_hidden=payload.get("gru_hidden"),
            kernel_sizes=payload.get("kernel_sizes"),
            dilations=payload.get("dilations"),
        )
        return cls(
            n_mels=int(resolved["n_mels"]),
            conv_channels=int(resolved["conv_channels"]),
            gru_hidden=int(resolved["gru_hidden"]),
            kernel_sizes=tuple(resolved["kernel_sizes"]),
            dilations=tuple(resolved["dilations"]),
            preset=str(resolved["preset"]),
        )


class ManualGRUCell(nn.Module):
    """GRU cell unrolled into Linear ops so INT8 export can quantize the weights.

    ONNX Runtime 1.32 integer kernels cover LSTM and MatMul, not GRU. Copying
    the trained ``nn.GRU`` weights into this cell keeps numerics aligned while
    letting the exporter emit MatMul nodes.
    """

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.weight_ih = nn.Parameter(torch.empty(3 * hidden_size, input_size))
        self.weight_hh = nn.Parameter(torch.empty(3 * hidden_size, hidden_size))
        self.bias_ih = nn.Parameter(torch.empty(3 * hidden_size))
        self.bias_hh = nn.Parameter(torch.empty(3 * hidden_size))

    @classmethod
    def from_gru(cls, gru: nn.GRU) -> "ManualGRUCell":
        if gru.num_layers != 1 or gru.bidirectional:
            raise ValueError("export cell expects a single-layer unidirectional GRU")
        cell = cls(gru.input_size, gru.hidden_size)
        with torch.no_grad():
            cell.weight_ih.copy_(gru.weight_ih_l0)
            cell.weight_hh.copy_(gru.weight_hh_l0)
            cell.bias_ih.copy_(gru.bias_ih_l0)
            cell.bias_hh.copy_(gru.bias_hh_l0)
        return cell

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        # x: [B, input], h: [B, hidden]
        gates_x = F.linear(x, self.weight_ih, self.bias_ih)
        gates_h = F.linear(h, self.weight_hh, self.bias_hh)
        i_r, i_z, i_n = gates_x.chunk(3, dim=-1)
        h_r, h_z, h_n = gates_h.chunk(3, dim=-1)
        reset = torch.sigmoid(i_r + h_r)
        update = torch.sigmoid(i_z + h_z)
        new = torch.tanh(i_n + reset * h_n)
        return (1.0 - update) * new + update * h


class StreamingOnnxModule(nn.Module):
    """ONNX-export wrapper with explicit named state tensors."""

    def __init__(self, model: NeuralVad) -> None:
        super().__init__()
        self.blocks = model.blocks
        self.cell = ManualGRUCell.from_gru(model.gru)
        self.proj = model.proj

    def forward(
        self,
        feat: Tensor,
        cache0: Tensor,
        cache1: Tensor,
        cache2: Tensor,
        h_in: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        x = feat.unsqueeze(-1)
        caches_in = [cache0, cache1, cache2]
        caches_out: list[Tensor] = []
        for block, cache in zip(self.blocks, caches_in, strict=True):
            x, new_cache = block.forward_stream(x, cache)
            caches_out.append(new_cache)
        hidden_in = h_in.squeeze(0)
        hidden_out = self.cell(x.squeeze(-1), hidden_in)
        logit = self.proj(hidden_out).squeeze(-1)
        prob = torch.sigmoid(logit)
        return (
            prob,
            caches_out[0],
            caches_out[1],
            caches_out[2],
            hidden_out.unsqueeze(0),
        )


def build_model(preset: str = DEFAULT_PRESET) -> NeuralVad:
    model = NeuralVad.from_config(architecture_config(preset=preset))
    n_params = count_parameters(model)
    bounds = resolve_preset(preset)
    param_min = int(bounds["param_min"])
    param_max = int(bounds["param_max"])
    if not (param_min <= n_params <= param_max):
        raise RuntimeError(
            f"parameter count {n_params} is outside the {param_min}-{param_max} budget for preset {preset}"
        )
    return model


def assert_parameter_budget(model: nn.Module | None = None, preset: str | None = None) -> int:
    if model is None:
        model = build_model(preset or DEFAULT_PRESET)
        return count_parameters(model)
    n_params = count_parameters(model)
    preset_name = preset or getattr(model, "preset", None) or infer_preset_name(
        int(getattr(model, "conv_channels", CONV_CHANNELS)),
        int(getattr(model, "gru_hidden", GRU_HIDDEN)),
    )
    bounds = resolve_preset(preset_name)
    param_min = int(bounds["param_min"])
    param_max = int(bounds["param_max"])
    if preset_name == DEFAULT_PRESET and preset is None and not hasattr(model, "preset"):
        param_min, param_max = PARAM_MIN, PARAM_MAX
    if not (param_min <= n_params <= param_max):
        raise AssertionError(
            f"parameter count {n_params} is outside the {param_min}-{param_max} budget for preset {preset_name}"
        )
    return n_params
