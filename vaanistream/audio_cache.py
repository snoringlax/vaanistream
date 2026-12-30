# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Cache Indic prompt WAVs for the --audio-live bench."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from vaanistream.audio import pcm_to_wav_bytes, speech_pause_pcm, wav_bytes_to_pcm

CACHE_DIR = Path("results/audio_cache")


def cache_path(prompt_id: str, cache_dir: Path | None = None) -> Path:
    return (cache_dir or CACHE_DIR) / f"{prompt_id}.wav"


def load_cached_pcm(prompt_id: str, cache_dir: Path | None = None) -> Any | None:
    path = cache_path(prompt_id, cache_dir)
    if not path.exists():
        return None
    pcm, _rate = wav_bytes_to_pcm(path.read_bytes())
    return pcm


def write_cache_wav(prompt_id: str, wav_bytes: bytes, cache_dir: Path | None = None) -> Path:
    path = cache_path(prompt_id, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav_bytes)
    return path


def mock_prompt_wav(prompt: dict[str, Any]) -> bytes:
    pcm = speech_pause_pcm(
        speech_ms=int(prompt.get("speech_ms") or 640),
        pause_ms=200,
        freq_hz=float(prompt.get("freq_hz") or 180.0),
    )
    return pcm_to_wav_bytes(pcm)


async def ensure_prompt_audio(
    prompt: dict[str, Any],
    clients: Any | None = None,
    cache_dir: Path | None = None,
    mock: bool = True,
) -> Any:
    prompt_id = str(prompt["id"])
    cached = load_cached_pcm(prompt_id, cache_dir)
    if cached is not None:
        return cached
    if mock or clients is None:
        wav = mock_prompt_wav(prompt)
    else:
        result = await clients.tts_full(str(prompt["text"]), language_code=str(prompt.get("tts_language") or prompt["language"]))
        wav = base64.b64decode(result["audio_b64"])
    write_cache_wav(prompt_id, wav, cache_dir)
    pcm, _rate = wav_bytes_to_pcm(wav)
    return pcm
