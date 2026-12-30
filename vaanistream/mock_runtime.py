# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Deterministic mock Sarvam runtime with Day-2 live latency numbers.

Control-flow sleeps stay short so CI is fast. Reported stage times match the
public-API observations from the Day-2 live bench.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any, AsyncIterator

from vaanistream.audio import tone_wav_bytes
from vaanistream.config import MOCK_LIVE, canonical_mode


def jitter(index: int, scale: float = 1.7) -> float:
    return float(index) * scale


def mock_stage_timings(mode: str, index: int = 0) -> dict[str, float]:
    canonical = canonical_mode(mode)
    j = jitter(index)
    if canonical == "naive":
        base = MOCK_LIVE["naive"]
        vad_ms = float(base["vad_ms"])
        prism_ms = 0.0
        stt_ms = float(base["stt_ms"]) + j
        llm_ttft_ms = float(base["llm_ttft_ms"]) + j
        tts_ttfb_ms = float(base["tts_ttfb_ms"]) + j
        ttfa_ms = vad_ms + stt_ms + llm_ttft_ms + tts_ttfb_ms
        overlap_ms = 0.0
    elif canonical == "vaanistream_v1":
        base = MOCK_LIVE["vaanistream_v1"]
        vad_ms = float(base["vad_ms"])
        prism_ms = float(base["prism_ms"]) + index * 0.8
        stt_ms = float(base["stt_ms"]) + j
        llm_ttft_ms = float(base["llm_ttft_ms"]) + j
        tts_ttfb_ms = float(base["tts_ttfb_ms"]) + j
        ttfa_ms = vad_ms + prism_ms + stt_ms + llm_ttft_ms + tts_ttfb_ms
        overlap_ms = 0.0
        tts_wait_after_eot_ms = tts_ttfb_ms
    elif canonical in {"vaanistream_v6", "vaanistream_v7", "vaanistream_v8", "vaanistream_v9", "vaanistream_v10", "vaanistream_v11", "vaanistream_v12", "vaanistream_v13"}:
        base = MOCK_LIVE[canonical]
        vad_ms = float(base["vad_ms"])
        prism_ms = float(base["prism_ms"]) + index * 0.8
        stt_ms = float(base["stt_ms"]) + j
        llm_ttft_ms = float(base["llm_ttft_ms"]) + j
        tts_ttfb_ms = float(base["tts_ttfb_ms"]) + j
        lead_ms = float(base["prefill_lead_ms"])
        # Prefill starts 180 ms before speech ends and continues through the 90 ms pause.
        first_chunk_ms = max(0.0, float(base["first_chunk_ms"]) + j - lead_ms)
        tts_ready_ms = first_chunk_ms + tts_ttfb_ms
        hidden = min(prism_ms, lead_ms + vad_ms)
        ttfa_ms = vad_ms + stt_ms + max(prism_ms, tts_ready_ms)
        overlap_ms = hidden
        tts_wait_after_eot_ms = max(0.0, tts_ready_ms - prism_ms)
    elif canonical == "vaanistream_v5":
        base = MOCK_LIVE["vaanistream_v5"]
        vad_ms = float(base["vad_ms"])
        prism_ms = float(base["prism_ms"]) + index * 0.8
        stt_ms = float(base["stt_ms"]) + j
        llm_ttft_ms = float(base["llm_ttft_ms"]) + j
        tts_ttfb_ms = float(base["tts_ttfb_ms"]) + j
        first_chunk_ms = float(base["first_chunk_ms"]) + j
        tts_ready_ms = first_chunk_ms + tts_ttfb_ms
        hidden = min(prism_ms, first_chunk_ms)
        ttfa_ms = vad_ms + stt_ms + max(prism_ms, tts_ready_ms)
        overlap_ms = hidden
        tts_wait_after_eot_ms = max(0.0, tts_ready_ms - prism_ms)
    elif canonical == "vaanistream_v4":
        base = MOCK_LIVE["vaanistream_v4"]
        vad_ms = float(base["vad_ms"])
        prism_ms = float(base["prism_ms"])
        stt_ms = float(base["stt_ms"]) + j
        llm_ttft_ms = float(base["llm_micro_ms"]) + j
        tts_ttfb_ms = float(base["tts_ttfb_ms"]) + j
        # Fast path skips Prism. First audio is the first 4-6 word micro-chunk.
        ttfa_ms = vad_ms + stt_ms + float(base["local_eot_ms"]) + llm_ttft_ms + tts_ttfb_ms
        overlap_ms = 0.0
        tts_wait_after_eot_ms = tts_ttfb_ms
    elif canonical == "vaanistream_v3":
        base = MOCK_LIVE["vaanistream_v3"]
        vad_ms = float(base["vad_ms"])
        prism_ms = float(base["prism_ms"]) + index * 0.8
        stt_ms = float(base["stt_ms"]) + j
        llm_ttft_ms = float(base["llm_ttft_ms"]) + j
        tts_ttfb_ms = float(base["tts_ttfb_ms"]) + j
        # First clause is treated as ready at LLM TTFT. TTS then overlaps
        # the remaining Prism RTT; playback stays gated until EOT confirm.
        first_clause_ms = llm_ttft_ms
        tts_ready_ms = first_clause_ms + tts_ttfb_ms
        hidden = min(prism_ms, llm_ttft_ms)
        ttfa_ms = vad_ms + stt_ms + max(prism_ms, tts_ready_ms)
        overlap_ms = hidden
        tts_wait_after_eot_ms = max(0.0, tts_ready_ms - prism_ms)
    else:
        base = MOCK_LIVE["vaanistream_v2"]
        vad_ms = float(base["vad_ms"])
        prism_ms = float(base["prism_ms"]) + index * 0.8
        stt_ms = float(base["stt_ms"]) + j
        llm_ttft_ms = float(base["llm_ttft_ms"]) + j
        tts_ttfb_ms = float(base["tts_ttfb_ms"]) + j
        # Prism and LLM prefill start together after STT.
        hidden = min(prism_ms, llm_ttft_ms)
        ttfa_ms = vad_ms + stt_ms + max(prism_ms, llm_ttft_ms) + tts_ttfb_ms
        overlap_ms = hidden
        tts_wait_after_eot_ms = tts_ttfb_ms
    if canonical == "naive":
        tts_wait_after_eot_ms = tts_ttfb_ms
    return {
        "vad_ms": vad_ms,
        "prism_ms": prism_ms,
        "stt_ms": stt_ms,
        "llm_ttft_ms": llm_ttft_ms,
        "tts_ttfb_ms": tts_ttfb_ms,
        "tts_wait_after_eot_ms": tts_wait_after_eot_ms,
        "ttfa_ms": ttfa_ms,
        "prism_overlap_ms": overlap_ms,
        "total_ms": ttfa_ms + (36.0 if canonical != "naive" else 80.0),
    }


def token_pieces(text: str) -> list[str]:
    pieces: list[str] = []
    buf = ""
    for char in text:
        buf += char
        if char.isspace() or char in ",.?!।—;:":
            pieces.append(buf)
            buf = ""
    if buf:
        pieces.append(buf)
    return pieces


class MockSarvamRuntime:
    """Stand-in for SarvamClients used by --mock, replay UI, and tests."""

    def __init__(self, token_delay_s: float = 0.008) -> None:
        self.token_delay_s = token_delay_s
        self.cancelled_streams = 0

    async def transcribe(self, pcm: Any, language_code: str = "hi-IN", mode: str = "codemix") -> dict[str, Any]:
        await asyncio.sleep(0.005)
        return {"transcript": "", "language_code": language_code, "latency_ms": MOCK_LIVE["vaanistream_v1"]["stt_ms"]}

    async def chat_complete(self, text: str, reply: str | None = None) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        spoken = reply or f"Theek hai, samajh gaya: {text[:80]}"
        return {
            "text": spoken,
            "latency_ms": MOCK_LIVE["naive"]["llm_full_ms"],
            "ttft_ms": MOCK_LIVE["naive"]["llm_ttft_ms"],
        }

    async def chat_stream(self, text: str, reply: str | None = None) -> AsyncIterator[dict[str, Any]]:
        spoken = reply or f"Theek hai, samajh gaya: {text[:80]}"
        first = True
        try:
            for piece in token_pieces(spoken):
                await asyncio.sleep(self.token_delay_s)
                yield {
                    "token": piece,
                    "ttft_ms": MOCK_LIVE["vaanistream_v1"]["llm_ttft_ms"] if first else None,
                    "elapsed_ms": MOCK_LIVE["vaanistream_v1"]["llm_ttft_ms"],
                }
                first = False
            yield {"token": "", "done": True, "ttft_ms": MOCK_LIVE["vaanistream_v1"]["llm_ttft_ms"]}
        except asyncio.CancelledError:
            self.cancelled_streams += 1
            raise

    async def tts_full(self, text: str, language_code: str = "hi-IN") -> dict[str, Any]:
        await asyncio.sleep(0.01)
        audio = tone_wav_bytes()
        return {
            "audio_b64": base64.b64encode(audio).decode("ascii"),
            "codec": "wav",
            "latency_ms": MOCK_LIVE["naive"]["tts_ttfb_ms"],
            "ttfb_ms": MOCK_LIVE["naive"]["tts_ttfb_ms"],
        }

    async def tts_stream(self, text: str, language_code: str = "hi-IN") -> AsyncIterator[dict[str, Any]]:
        await asyncio.sleep(0.008)
        audio = tone_wav_bytes(180)
        yield {
            "audio_bytes": audio,
            "audio_b64": base64.b64encode(audio).decode("ascii"),
            "codec": "wav",
            "first": True,
            "ttfb_ms": MOCK_LIVE["vaanistream_v1"]["tts_ttfb_ms"],
            "done": False,
        }
        yield {
            "audio_bytes": b"",
            "codec": "wav",
            "first": False,
            "ttfb_ms": None,
            "done": True,
        }
