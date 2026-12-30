# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Per-turn latency telemetry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _round(value: float | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 2)


@dataclass
class TurnTelemetry:
    mode: str
    vad_ms: float | None = None
    prism_ms: float | None = None
    stt_ms: float | None = None
    llm_ttft_ms: float | None = None
    tts_ttfb_ms: float | None = None
    ttfa_ms: float | None = None
    total_ms: float | None = None
    barge_in_ms: float | None = None
    prism_overlap_ms: float | None = None
    tts_wait_after_eot_ms: float | None = None
    prompt_id: str | None = None
    language: str | None = None
    kind: str | None = None
    transcript: str | None = None
    reply: str | None = None
    clauses: list[str] = field(default_factory=list)
    prism: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    dry_run: bool = False
    cancelled: bool = False
    eot_confirmed: bool | None = None
    speculative: bool = False
    speculative_cancels: int = 0
    wasted_tokens: int = 0
    wasted_tts_chars: int = 0
    buffered_tokens: int = 0
    gated_audio_chunks: int = 0
    fast_path: bool = False
    prism_called: bool = False
    prism_calls_saved: int = 0
    false_early_commit: bool = False
    local_eot: dict[str, Any] | None = None
    micro_chunks: list[str] = field(default_factory=list)
    speculative_prefix: str | None = None
    prefix_drift_cancels: int = 0
    prefill_lead_ms: float | None = None
    stt_transport: str | None = None
    stt_frame_ms: int | None = None
    tts_stability_gated: bool = False
    stability_reason: str | None = None
    vad_backend: str | None = None
    stt_connect_ms: float | None = None
    stt_segments: int | None = None
    stt_transcript_before_endpoint: bool | None = None
    stt_choice: str | None = None
    stt_final_transcript: str | None = None
    stt_endpoint_ms: float | None = None
    stt_final_after_endpoint_ms: float | None = None
    stt_signal_after_endpoint_ms: float | None = None
    stt_signal_lead_ms: float | None = None
    stt_presignal_events: list[dict[str, Any]] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in (
            "vad_ms",
            "prism_ms",
            "stt_ms",
            "llm_ttft_ms",
            "tts_ttfb_ms",
            "ttfa_ms",
            "total_ms",
            "barge_in_ms",
            "prism_overlap_ms",
            "tts_wait_after_eot_ms",
        ):
            payload[key] = _round(payload[key])
        return payload


STAGE_KEYS = (
    "vad_ms",
    "prism_ms",
    "stt_ms",
    "llm_ttft_ms",
    "tts_ttfb_ms",
    "tts_wait_after_eot_ms",
    "ttfa_ms",
    "total_ms",
    "barge_in_ms",
    "prism_overlap_ms",
)
