# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Shared constants for the streaming neural voice activity detector."""

from __future__ import annotations

SAMPLE_RATE = 16_000
FRAME_MS = 20
HOP_LENGTH = SAMPLE_RATE * FRAME_MS // 1000  # 320 samples
WIN_LENGTH = 400  # 25 ms analysis window, causal (looks only backward)
N_FFT = 512
N_MELS = 40
FMIN = 20.0
FMAX = 7600.0
LOG_EPS = 1e-10

CONV_CHANNELS = 80
GRU_HIDDEN = 64
KERNEL_SIZES = (5, 5, 3)
DILATIONS = (1, 2, 4)

PARAM_MIN = 40_000
PARAM_MAX = 65_000
MAX_ONNX_BYTES = 100 * 1024

DEFAULT_PRESET = "small"
PRESETS = {
    "small": {
        "name": "small",
        "n_mels": N_MELS,
        "conv_channels": 80,
        "gru_hidden": 64,
        "kernel_sizes": KERNEL_SIZES,
        "dilations": DILATIONS,
        "param_min": 40_000,
        "param_max": 65_000,
    },
    "max100k": {
        "name": "max100k",
        "n_mels": N_MELS,
        "conv_channels": 104,
        "gru_hidden": 84,
        "kernel_sizes": KERNEL_SIZES,
        "dilations": DILATIONS,
        "param_min": 65_000,
        "param_max": 75_000,
    },
}

DEFAULT_HIGH_THRESHOLD = 0.60
DEFAULT_LOW_THRESHOLD = 0.35
DEFAULT_HANGOVER_MS = 80
DEFAULT_MIN_SPEECH_MS = 40

AVA_SPEECH_LABELS = {
    "CLEAN_SPEECH": 1,
    "SPEECH_WITH_MUSIC": 1,
    "SPEECH_WITH_NOISE": 1,
    "NO_SPEECH": 0,
}

HF_DATASETS = {
    "librivad": "LibriVAD/LibriVAD",
    "vaani": "ARTPARK-IISc/Vaani",
    "kathbath": "ai4bharat/kathbath",
    "vaani_v3": "sorika-labs/vaani-v3-dataset",
}

MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
RIRS_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
DEMAND_URL = "https://zenodo.org/records/1227121/files/DEMAND.zip"
LIBRIVAD_NOISE_URL = (
    "https://huggingface.co/datasets/LibriVAD/LibriVAD/resolve/main/Files/Noises.zip"
)
