# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Round 3 backchannel-aware barge-in controller and pipeline v9."""

from __future__ import annotations

import pytest

from benchmarks.barge_in_bench import LANGUAGES, build_cases
from vaanistream.barge_in import BackchannelAwareBargeIn, classify_transcript
from vaanistream.config import canonical_mode
from vaanistream.pipeline import PipelineMode, VoicePipeline
from vaanistream.prompts import prompt_by_id


def test_barge_in_benchmark_has_200_cases_across_11_languages() -> None:
    cases = build_cases()
    assert len(cases) >= 200
    assert len(LANGUAGES) == 11
    assert {c.language for c in cases} == set(LANGUAGES)
    categories = {c.category for c in cases}
    assert {"interruption", "backchannel", "noise"} <= categories


def test_transcript_classifier_separates_backchannels_from_interruptions() -> None:
    for text in ("hmm", "haan", "haan haan", "ji", "accha", "theek hai", "ok", "seri", "avunu", "ho", "haa"):
        assert classify_transcript(text) == "backchannel", text
    for text in ("Ruko", "Wait, stop", "Nahi nahi Mumbai nahi Pune", "Hold on", "Ek minute suno", "Cancel that"):
        assert classify_transcript(text) == "interruption", text
    assert classify_transcript("") == "empty"


def test_controller_ducks_then_resumes_on_backchannel_and_cancels_on_sustained_speech() -> None:
    controller = BackchannelAwareBargeIn()
    actions = []
    for i in range(1, 9):
        actions += controller.on_frame(20.0 * i, True)
    assert controller.ducked and not controller.cancelled
    for i in range(9, 16):
        actions += controller.on_frame(20.0 * i, False)
    actions += controller.on_transcript(420.0, "haan ji")
    assert not controller.cancelled
    assert not controller.ducked
    assert controller.playback_gain == 1.0

    controller.reset()
    for i in range(1, 16):
        controller.on_frame(20.0 * i, True)
    assert controller.cancelled
    assert controller.cancel_reason == "sustained-speech"
    assert controller.cancel_time_ms == 280.0


def test_controller_ignores_short_noise_burst() -> None:
    controller = BackchannelAwareBargeIn()
    for i in range(1, 5):
        controller.on_frame(20.0 * i, True, speechlike=False)
    for i in range(5, 40):
        controller.on_frame(20.0 * i, False)
    assert not controller.cancelled
    assert controller.playback_gain == 1.0


def test_v9_mode_aliases_and_earlier_modes_still_parse() -> None:
    assert canonical_mode("v9") == "vaanistream_v9"
    assert canonical_mode("pipeline_v9") == "vaanistream_v9"
    assert PipelineMode.parse("v9") == PipelineMode.VAANISTREAM_V9
    for n in range(1, 9):
        assert PipelineMode.parse(f"v{n}").value == f"vaanistream_v{n}"


@pytest.mark.asyncio
async def test_v9_uses_local_turn_detector_and_prosody_chunker() -> None:
    pipeline = VoicePipeline(dry_run=True, mode="v9")
    done = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    assert done.mode == "vaanistream_v9"
    assert done.eot_confirmed is True
    assert done.fast_path is True
    assert done.prism_calls_saved == 1
    assert str((done.prism or {}).get("source", "")).startswith("turn-detector-v2:")
    assert done.prism_ms is not None and done.prism_ms < 50
    assert done.clauses
    assert not any(chunk.rstrip().endswith(("₹1,", "5:", "Dr.")) for chunk in done.clauses)

    held = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-hesitation"))
    assert held.eot_confirmed is False
    assert held.speculative_cancels >= 1
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v9_ambiguous_booking_falls_back_to_cloud_gate() -> None:
    pipeline = VoicePipeline(dry_run=True, mode="v9")
    booking = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-booking"))
    assert booking.eot_confirmed is True
    assert booking.prism_called is True
    assert str((booking.prism or {}).get("source", "")).startswith("local-ambiguous+")
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v9_barge_in_keeps_playback_on_backchannel_and_cancels_on_interruption() -> None:
    pipeline = VoicePipeline(dry_run=True, mode="v9")
    pipeline.reset_cancel()
    result = {}
    for i in range(1, 9):
        result = await pipeline.observe_listener_frame(20.0 * i, True)
    assert result["gain"] < 1.0 and not result["cancelled"]
    for i in range(9, 16):
        result = await pipeline.observe_listener_frame(20.0 * i, False)
    result = await pipeline.observe_listener_transcript(420.0, "haan")
    assert not result["cancelled"]
    assert result["gain"] == 1.0

    pipeline.reset_cancel()
    for i in range(1, 16):
        result = await pipeline.observe_listener_frame(20.0 * i, True)
    assert result["cancelled"]
    assert pipeline.last_barge_in_ms is not None and pipeline.last_barge_in_ms < 5.0
    await pipeline.aclose()

    legacy = VoicePipeline(dry_run=True, mode="v8")
    legacy.reset_cancel()
    for i in range(1, 6):
        result = await legacy.observe_listener_frame(20.0 * i, True)
    assert result["cancelled"], "v8 still cancels on a short voiced burst"
    await legacy.aclose()
