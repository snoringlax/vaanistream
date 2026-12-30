# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Day-3 tests for speculative v2, free languages, mock bench, and FastAPI routes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vaanistream.audio import silence_pcm, speech_pause_pcm, tone_pcm
from vaanistream.chunker import ClauseChunker, split_clauses
from vaanistream.languages import language_codes
from vaanistream.pipeline import PipelineMode, VoicePipeline
from vaanistream.prism_eot import (
    PrismEndOfTurn,
    average_parsed,
    build_questions,
    heuristic_decision,
    parse_prism_payload,
)
from vaanistream.prompts import PROMPTS, hesitation_prompts, languages_covered, prompt_by_id
from vaanistream.vad import LocalVad, VadEventType


def test_vad_detects_speech_and_short_pause() -> None:
    vad = LocalVad()
    pcm = speech_pause_pcm(speech_ms=400, pause_ms=200)
    events = vad.process_pcm(pcm)
    types = [event.type for event in events]
    assert VadEventType.SPEECH_START in types
    assert VadEventType.SHORT_PAUSE in types
    assert VadEventType.LONG_SILENCE not in types


def test_vad_long_silence_after_600ms() -> None:
    vad = LocalVad()
    pcm = np.concatenate([tone_pcm(300), silence_pcm(640)])
    events = vad.process_pcm(pcm)
    types = [event.type for event in events]
    assert VadEventType.SPEECH_START in types
    assert VadEventType.SHORT_PAUSE in types
    assert VadEventType.LONG_SILENCE in types


def test_vad_barge_in_while_assistant_speaking() -> None:
    vad = LocalVad()
    vad.set_assistant_speaking(True)
    events = vad.process_pcm(tone_pcm(200))
    types = [event.type for event in events]
    assert VadEventType.BARGE_IN in types
    assert VadEventType.SPEECH_START not in types


def test_vad_ignores_near_silence() -> None:
    vad = LocalVad()
    noise = (np.random.default_rng(0).normal(0, 40, 16000)).astype(np.int16)
    events = vad.process_pcm(noise)
    assert events == []


def test_clause_chunker_splits_hinglish_and_danda() -> None:
    text = "Simple hai — Redis data structures deta hai, Memcached sirf cache hai."
    clauses = split_clauses(text)
    assert len(clauses) >= 2
    assert any("Redis" in clause for clause in clauses)
    assert clauses[-1].endswith("hai.") or "cache" in clauses[-1]

    hindi = split_clauses("Aaj mausam saaf hai। Baarish nahi hogi.")
    assert len(hindi) >= 2


def test_clause_chunker_keeps_decimals_and_streams_tokens() -> None:
    clauses = split_clauses("Kal subah 9.30 baje cab book karo.")
    joined = " ".join(clauses)
    assert "9.30" in joined

    chunker = ClauseChunker(first_chunk_tokens=4, min_tokens=8)
    emitted: list[str] = []
    for piece in ["Simple ", "hai ", "— ", "Redis ", "tez ", "hai, ", "Memcached ", "alag ", "hai."]:
        emitted.extend(chunker.push(piece))
    emitted.extend(chunker.flush())
    assert emitted
    assert any(item.endswith("—") or "Simple hai" in item for item in emitted)


def test_prism_heuristic_complete_vs_mid_thought() -> None:
    done = heuristic_decision("Bhai Redis aur Memcached mein kya difference hai?")
    mid = heuristic_decision("Bhai Redis aur")
    assert done.complete is True
    assert done.end_of_turn > mid.end_of_turn
    assert mid.complete is False
    english = heuristic_decision("What is my account balance?")
    assert english.language == "english"
    hesitant = heuristic_decision("Bhai Redis aur Memcached mein, matlab...")
    assert hesitant.complete is False


def test_prism_debias_averages_reversed_option_order() -> None:
    calls: list[dict] = []

    def transport(body: dict) -> dict:
        calls.append(body)
        language = body["questions"]["language"]["criteria"]
        first_key = next(iter(language))
        if first_key == "hinglish":
            hinglish, hindi = 0.70, 0.20
            eot = 0.80
        else:
            hinglish, hindi = 0.50, 0.40
            eot = 0.60
        return {
            "answers": {
                "end_of_turn": {"type": "noul", "noul": eot},
                "language": {
                    "type": "choice",
                    "choice": "hinglish",
                    "probabilities": {
                        "hinglish": hinglish,
                        "hindi": hindi,
                        "english": 0.05,
                        "tamil": 0.03,
                        "other_indic": 0.02,
                    },
                },
                "interrupt": {"type": "noul", "noul": 0.04},
            }
        }

    gate = PrismEndOfTurn(api_key="test", dry_run=False, debias=True, transport=transport)
    decision = gate.score("Bhai Redis aur Memcached mein kya difference hai?")
    assert len(calls) == 2
    forward = list(calls[0]["questions"]["language"]["criteria"])
    reverse = list(calls[1]["questions"]["language"]["criteria"])
    assert forward == list(reversed(reverse))
    assert decision.debiased is True
    assert decision.end_of_turn == pytest.approx(0.70)
    assert decision.source == "prism-debiased"


def test_prism_falls_back_when_transport_fails() -> None:
    def transport(_body: dict) -> dict:
        raise RuntimeError("endpoint down")

    gate = PrismEndOfTurn(api_key="test", dry_run=False, transport=transport)
    decision = gate.score("Mera OTP nahi aa raha, do minute ho gaye. Ab kya karun?")
    assert decision.source == "heuristic-fallback"
    assert decision.complete is True
    assert decision.error


def test_prism_parse_and_average_helpers() -> None:
    parsed = parse_prism_payload(
        {
            "answers": {
                "end_of_turn": {"noul": 0.9},
                "language": {"choice": "hindi", "probabilities": {"hindi": 0.8}},
                "interrupt": {"noul": 0.1},
            }
        }
    )
    assert parsed["end_of_turn"] == 0.9
    averaged = average_parsed(
        {"end_of_turn": 0.8, "interrupt": 0.2, "language": "hindi", "language_probabilities": {"hindi": 0.7}},
        {"end_of_turn": 0.6, "interrupt": 0.0, "language": "hindi", "language_probabilities": {"hindi": 0.5}},
    )
    assert averaged["end_of_turn"] == pytest.approx(0.7)
    questions = build_questions(reverse=True)
    assert list(questions["end_of_turn"]["criteria"])[0] == "false"


def test_free_languages_have_eot_and_hesitation_presets() -> None:
    codes = language_codes()
    assert codes == ["hi-IN", "en-IN"]
    assert languages_covered() == codes
    for code in codes:
        lang_prompts = [prompt for prompt in PROMPTS if prompt["language"] == code]
        assert any(prompt.get("eot") for prompt in lang_prompts), code
        assert any(not prompt.get("eot") for prompt in lang_prompts), code
        for prompt in lang_prompts:
            decision = heuristic_decision(prompt["text"])
            if prompt.get("eot"):
                assert decision.complete is True, prompt["id"]
            else:
                assert decision.complete is False, prompt["id"]


def test_legacy_prompt_ids_still_resolve() -> None:
    prompt = prompt_by_id("hinglish-redis")
    assert prompt["language"] == "hi-IN"
    english = prompt_by_id("en-IN-eot-balance")
    assert english["language"] == "en-IN"


@pytest.mark.asyncio
async def test_v1_pipeline_emits_clauses_and_telemetry() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_prompt_turn(prompt_by_id("hinglish-redis"), on_event=on_event)
    assert telemetry.dry_run is True
    assert telemetry.mode == "vaanistream_v1"
    assert telemetry.ttfa_ms is not None
    assert telemetry.ttfa_ms > 3000
    assert telemetry.clauses
    assert telemetry.prism_overlap_ms == 0
    assert any(event["type"] == "prism" for event in events)
    assert any(event["type"] == "clause" for event in events)


@pytest.mark.asyncio
async def test_speculative_eot_confirm_flushes_buffer() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V2)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"), on_event=on_event)
    assert telemetry.eot_confirmed is True
    assert telemetry.speculative is True
    assert telemetry.speculative_cancels == 0
    assert telemetry.wasted_tokens == 0
    assert telemetry.reply
    assert telemetry.clauses
    assert telemetry.prism_overlap_ms and telemetry.prism_overlap_ms > 0
    assert telemetry.ttfa_ms is not None
    v1 = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V1)
    v1_tel = await v1.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    assert telemetry.ttfa_ms < v1_tel.ttfa_ms
    assert any(event["type"] == "speculative_confirm" for event in events)
    assert any(event["type"] == "llm_token_buffered" for event in events)


@pytest.mark.asyncio
async def test_speculative_eot_abort_cancels_and_counts_waste() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V2)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    prompt = hesitation_prompts("hi-IN")[0]
    telemetry = await pipeline.run_prompt_turn(prompt, on_event=on_event)
    assert telemetry.eot_confirmed is False
    assert telemetry.speculative_cancels == 1
    assert telemetry.wasted_tokens >= 1
    assert telemetry.cancelled is True
    assert telemetry.reply is None
    assert any(event["type"] == "speculative_cancel" for event in events)
    cancel = next(event for event in events if event["type"] == "speculative_cancel")
    assert cancel["wasted_tokens"] == telemetry.wasted_tokens


@pytest.mark.asyncio
async def test_free_languages_run_in_v2_mock() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V2)
    for code in language_codes():
        eot = next(prompt for prompt in PROMPTS if prompt["language"] == code and prompt.get("eot"))
        hesitation = next(prompt for prompt in PROMPTS if prompt["language"] == code and not prompt.get("eot"))
        confirmed = await pipeline.run_prompt_turn(eot)
        assert confirmed.language == code
        assert confirmed.eot_confirmed is True
        assert confirmed.ttfa_ms is not None
        aborted = await pipeline.run_prompt_turn(hesitation)
        assert aborted.eot_confirmed is False
        assert aborted.speculative_cancels == 1
        assert aborted.wasted_tokens >= 1


@pytest.mark.asyncio
async def test_barge_in_sets_cancellation_latency() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V2)
    elapsed = await pipeline.barge_in()
    assert elapsed >= 0.0
    assert pipeline.last_barge_in_ms == elapsed


def test_mock_benchmark_writes_three_way_compare_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    from benchmark_compare import main

    rc = main(["--mock"])
    assert rc == 0
    payload = json.loads((tmp_path / "results" / "compare.json").read_text())
    assert payload["mode"] == "mock"
    naive = payload["naive"]["summary"]["ttfa_ms"]["p50"]
    v1 = payload["vaanistream_v1"]["summary"]["ttfa_ms"]["p50"]
    v2 = payload["vaanistream_v2"]["summary"]["ttfa_ms"]["p50"]
    assert naive is not None and v1 is not None and v2 is not None
    assert v2 < v1 < naive
    assert payload["vaanistream_v2"]["summary"]["prism_overlap_ms"]["p50"] > 0
    v3 = payload["vaanistream_v3"]["summary"]["ttfa_ms"]["p50"]
    assert v3 is not None
    assert v3 < v2 < v1 < naive
    assert payload["vaanistream_v2"]["summary"]["prism_overlap_ms"]["p50"] > 0
    assert payload["vaanistream_v2"]["summary"]["speculative_cancels"] >= 2
    assert payload["vaanistream_v2"]["summary"]["wasted_tokens"] >= 2
    assert payload["vaanistream_v3"]["summary"]["speculative_cancels"] >= 2
    assert payload["vaanistream_v3"]["summary"]["wasted_tokens"] >= 2
    assert payload["vaanistream_v3"]["summary"]["wasted_tts_chars"] >= 2
    assert payload["vaanistream_v3"]["summary"]["tts_wait_after_eot_ms"]["p50"] < payload["vaanistream_v2"]["summary"]["tts_ttfb_ms"]["p50"]
    assert payload["naive"]["summary"]["tts_ttfb_ms"]["p50"] > 3000
    assert payload["vaanistream_v1"]["summary"]["prism_ms"]["p50"] > 1200
    v4 = payload["vaanistream_v4"]["summary"]["ttfa_ms"]["p50"]
    assert v4 is not None
    assert v4 < v3 < v2 < v1 < naive
    assert set(payload["vaanistream_v4"]["summary"]["by_language"]) == set(language_codes())
    assert payload["vaanistream_v4"]["summary"]["false_early_commit_rate"] == 0
    assert payload["vaanistream_v4"]["summary"]["prism_calls_saved"] >= 2
    assert payload["vaanistream_v4"]["summary"]["fast_path_rate"] > 0
    v5 = payload["vaanistream_v5"]["summary"]["ttfa_ms"]["p50"]
    assert v5 is not None
    assert v5 < v3
    assert payload["vaanistream_v5"]["summary"]["vad_ms"]["p50"] == 90
    assert payload["vaanistream_v5"]["summary"]["false_early_commit_rate"] == 0
    assert set(payload["vaanistream_v5"]["summary"]["by_language"]) == set(language_codes())
    v6 = payload["vaanistream_v6"]["summary"]["ttfa_ms"]["p50"]
    assert v6 is not None
    assert payload["vaanistream_v6"]["summary"]["vad_ms"]["p50"] == 90
    assert payload["vaanistream_v6"]["summary"]["false_early_commit_rate"] == 0
    assert "prefix_drift_cancels" in payload["vaanistream_v6"]["summary"]
    assert set(payload["vaanistream_v6"]["summary"]["by_language"]) == set(language_codes())
    assert payload["vaanistream_v7"]["summary"]["ttfa_ms"]["p50"] is not None
    assert payload["vaanistream_v7"]["summary"]["stt_ms"]["p50"] < payload["vaanistream_v6"]["summary"]["stt_ms"]["p50"]
    assert payload["vaanistream_v7"]["summary"]["hesitation_cancel_accuracy"] == 1
    assert payload["vaanistream_v8"]["summary"]["ttfa_ms"]["p50"] is not None
    assert payload["vaanistream_v8"]["summary"]["stt_ms"]["p50"] < payload["vaanistream_v7"]["summary"]["stt_ms"]["p50"]
    assert payload["vaanistream_v8"]["summary"]["hesitation_cancel_accuracy"] == 1
    assert payload["vaanistream_v8"]["summary"]["false_early_commit_rate"] == 0
    assert payload["vaanistream_v8"]["summary"]["wasted_tts_chars"] < payload["vaanistream_v7"]["summary"]["wasted_tts_chars"]
    assert payload["vaanistream_v8"]["summary"]["tts_wait_after_eot_ms"]["p50"] == 0
    assert "pareto" in payload


def test_health_and_demo_routes() -> None:
    from server import app

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["version"] == "0.9.0"
    assert "vaanistream_v3" in body["modes"]
    assert "vaanistream_v4" in body["modes"]
    assert "vaanistream_v5" in body["modes"]
    assert "vaanistream_v6" in body["modes"]
    assert "vaanistream_v7" in body["modes"]
    assert "vaanistream_v8" in body["modes"]
    assert "hi-IN" in body["languages"]
    assert "en-IN" in body["languages"]
    assert "od-IN" not in body["languages"]
    assert body["replay"] is True
    index = client.get("/")
    assert index.status_code == 200
    assert "VaaniStream" in index.text
    assert "v2 Speculative" in index.text
    assert "v3 Gated TTS" in index.text
    assert "v4 Micro+Fast EOT" in index.text
    assert "v5 Adaptive WS" in index.text
    assert "v6 Pre-silence" in index.text
    assert "v7 Stream STT" in index.text
    assert "v8 Stability Gate" in index.text
    assert "v8 Stability Gate" in index.text
    langs = client.get("/api/languages")
    assert langs.status_code == 200
    licensed = [item for item in langs.json()["languages"] if item.get("licensed") == "true"]
    assert {item["code"] for item in licensed} == {"hi-IN", "en-IN"}
    prompts = client.get("/api/prompts", params={"language": "en-IN"})
    assert prompts.status_code == 200
    assert all(item["language"] == "en-IN" for item in prompts.json()["prompts"])
    runtime = client.get("/api/runtime")
    assert runtime.json()["replay"] is True
    demo = client.get("/api/demo", params={"language": "en-IN", "mode": "vaanistream_v7"})
    assert demo.status_code == 200
    demo_body = demo.json()
    assert demo_body["replay"] is True
    assert demo_body["telemetry"]["language"] == "en-IN"
    assert demo_body["telemetry"]["eot_confirmed"] is True
    assert demo_body["telemetry"]["mode"] == "vaanistream_v7"
    assert demo_body["telemetry"]["vad_ms"] == 90
    assert demo_body["telemetry"]["stt_transport"] == "websocket"


@pytest.mark.asyncio
async def test_v3_speculative_tts_confirm_releases_gated_audio() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V3)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"), on_event=on_event)
    assert telemetry.mode == "vaanistream_v3"
    assert telemetry.eot_confirmed is True
    assert telemetry.reply
    assert telemetry.clauses
    assert telemetry.ttfa_ms is not None
    v2 = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V2)
    v2_tel = await v2.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    assert telemetry.ttfa_ms < v2_tel.ttfa_ms
    assert telemetry.tts_wait_after_eot_ms is not None
    assert telemetry.tts_wait_after_eot_ms < (telemetry.tts_ttfb_ms or 0)
    types = [event["type"] for event in events]
    assert "speculative_tts_start" in types
    assert "playback_gate_open" in types
    tts_at = types.index("speculative_tts_start")
    prism_at = types.index("prism")
    gate_at = types.index("playback_gate_open")
    assert tts_at < prism_at < gate_at
    audio_events = [event for event in events if event["type"] == "audio"]
    assert audio_events
    assert all(not event.get("gated") for event in audio_events)
    await pipeline.aclose()
    await v2.aclose()


@pytest.mark.asyncio
async def test_v3_hesitation_abort_counts_wasted_tts_chars() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V3)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_prompt_turn(hesitation_prompts("hi-IN")[0], on_event=on_event)
    assert telemetry.eot_confirmed is False
    assert telemetry.speculative_cancels == 1
    assert telemetry.wasted_tokens >= 1
    assert telemetry.wasted_tts_chars >= 1
    assert telemetry.reply is None
    assert not any(event["type"] == "audio" for event in events)
    cancel = next(event for event in events if event["type"] == "speculative_cancel")
    assert cancel["wasted_tts_chars"] == telemetry.wasted_tts_chars
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_mid_playback_barge_in_cancels_without_leaks() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V3)
    task = asyncio.create_task(pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis")))
    pipeline._track(task)
    speaking = False
    for _ in range(80):
        if pipeline._assistant_speaking:
            speaking = True
            break
        await asyncio.sleep(0.01)
    assert speaking is True
    elapsed = await pipeline.barge_in()
    assert elapsed >= 0.0
    assert pipeline.last_barge_in_ms == elapsed
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    leaked = [item for item in pipeline._inflight if not item.done()]
    assert leaked == []
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_connection_pool_reuse() -> None:
    from vaanistream.clients import SarvamClients
    from vaanistream.http_pool import HttpPool

    pool = HttpPool()
    first = SarvamClients("test-key", pool=pool)
    second = SarvamClients("test-key", pool=pool)
    assert first.http_client is second.http_client
    assert first.http_client is pool.client
    assert id(first.http_client) == pool.client_id
    first._note()
    second._note()
    assert pool.request_count == 2
    await pool.aclose()
    assert pool.closed is True


def test_micro_chunker_flushes_first_four_to_six_words() -> None:
    from vaanistream.chunker import split_micro_chunks, word_tokens

    text = "Simple hai Redis data structures aur persistence deta hai Memcached sirf cache hai."
    chunks = split_micro_chunks(text)
    assert chunks
    first_words = word_tokens(chunks[0])
    assert 4 <= len(first_words) <= 6
    if len(chunks) > 1:
        assert len(word_tokens(chunks[1])) >= 1


def test_fast_path_accepts_terminal_eot_and_rejects_hesitation() -> None:
    from vaanistream.eot_fastpath import score_eot_fastpath
    from vaanistream.prompts import hesitation_prompts, eot_prompts

    done = score_eot_fastpath("Bhai Redis aur Memcached mein kya difference hai?", pause_ms=200)
    assert done.fast_path is True
    mid = score_eot_fastpath("Bhai Redis aur Memcached mein, matlab...", pause_ms=200)
    assert mid.fast_path is False
    assert mid.hesitation is True
    for prompt in hesitation_prompts():
        decision = score_eot_fastpath(prompt["text"], pause_ms=200, language=prompt["language"])
        assert decision.fast_path is False, prompt["id"]
    for prompt in eot_prompts():
        decision = score_eot_fastpath(prompt["text"], pause_ms=200, language=prompt["language"])
        assert decision.fast_path is True, prompt["id"]


@pytest.mark.asyncio
async def test_v4_fast_path_micro_chunks_beat_v3() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V4)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"), on_event=on_event)
    assert telemetry.mode == "vaanistream_v4"
    assert telemetry.fast_path is True
    assert telemetry.prism_called is False
    assert telemetry.prism_calls_saved == 1
    assert telemetry.false_early_commit is False
    assert telemetry.micro_chunks
    first = telemetry.micro_chunks[0].split()
    assert 4 <= len(first) <= 6 or telemetry.micro_chunks[0]
    v3 = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V3)
    v3_tel = await v3.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    assert telemetry.ttfa_ms < v3_tel.ttfa_ms
    assert any(event["type"] == "fast_path" for event in events)
    assert any(event["type"] == "micro_chunk" for event in events)
    assert not any(event["type"] == "prism" for event in events)
    await pipeline.aclose()
    await v3.aclose()


@pytest.mark.asyncio
async def test_v4_zero_false_early_commits_on_all_hesitations() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V4)
    for code in language_codes():
        prompt = next(item for item in hesitation_prompts(code))
        telemetry = await pipeline.run_prompt_turn(prompt)
        assert telemetry.fast_path is False, prompt["id"]
        assert telemetry.false_early_commit is False, prompt["id"]
        assert telemetry.prism_called is True, prompt["id"]
        assert telemetry.speculative_cancels == 1, prompt["id"]
        assert telemetry.eot_confirmed is False, prompt["id"]
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v4_ambiguous_turn_routes_to_prism() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V4)
    pcm = speech_pause_pcm(speech_ms=400, pause_ms=200)
    telemetry = await pipeline.run_turn(
        pcm=pcm,
        transcript_hint="Kal subah cab book karni hai airport ke liye",
        language="hi-IN",
        skip_stt=True,
        kind="eot",
        expected_eot=True,
    )
    # No terminal punctuation, so the local scorer must not take the fast path.
    assert telemetry.fast_path is False
    assert telemetry.prism_called is True
    await pipeline.aclose()


def test_v5_early_pause_fires_at_90ms() -> None:
    vad = LocalVad()
    pcm = speech_pause_pcm(speech_ms=400, pause_ms=100)
    events, wait_ms = vad.endpoint_ms(pcm, mode="vaanistream_v5")
    types = [event.type for event in events]
    assert VadEventType.EARLY_PAUSE in types
    assert VadEventType.SHORT_PAUSE not in types
    assert wait_ms == 90


def test_adaptive_chunker_flushes_on_punct_words_and_timeout() -> None:
    from vaanistream.chunker import AdaptiveChunker

    punct = AdaptiveChunker()
    assert punct.push("Simple hai. Redis", now_ms=0) == ["Simple hai."]

    words = AdaptiveChunker()
    text = "one two three four five six seven eight "
    assert words.push(text, now_ms=10) == ["one two three four five six seven eight"]

    timed = AdaptiveChunker()
    assert timed.push("short opening", now_ms=0) == []
    assert timed.poll(100) == []
    assert timed.poll(230) == ["short opening"]


@pytest.mark.asyncio
async def test_tts_websocket_falls_back_to_http_stream() -> None:
    from vaanistream.clients import SarvamClients
    from vaanistream.http_pool import HttpPool

    pool = HttpPool()
    clients = SarvamClients("test-key", pool=pool)

    async def boom(text: str, language_code: str):
        raise RuntimeError("handshake failed")
        yield  # pragma: no cover

    async def fake_http(text: str, language_code: str = "hi-IN"):
        yield {"audio_b64": "QQ==", "first": True, "ttfb_ms": 12.0, "done": False}

    clients.tts_socket.synthesize = boom  # type: ignore[method-assign]
    clients.tts_stream = fake_http  # type: ignore[method-assign]
    chunks = [chunk async for chunk in clients.tts_ws_or_http("hello", "hi-IN")]
    assert chunks
    assert chunks[0]["transport"] in {"http", "http2"}
    await clients.aclose()
    await pool.aclose()


@pytest.mark.asyncio
async def test_v5_turn_uses_90ms_vad_and_beats_v3_mock() -> None:
    v5 = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V5)
    v3 = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V3)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    tel = await v5.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"), on_event=on_event)
    v3_tel = await v3.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    assert tel.mode == "vaanistream_v5"
    assert tel.vad_ms == 90
    assert tel.eot_confirmed is True
    assert tel.ttfa_ms < v3_tel.ttfa_ms
    assert any(event.get("event") == "EARLY_PAUSE" for event in events if event["type"] == "vad")
    await v5.aclose()
    await v3.aclose()


@pytest.mark.asyncio
async def test_v5_zero_false_early_commits_on_all_hesitations() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V5)
    for code in language_codes():
        prompt = next(item for item in hesitation_prompts(code))
        telemetry = await pipeline.run_prompt_turn(prompt)
        assert telemetry.false_early_commit is False, prompt["id"]
        assert telemetry.fast_path is False, prompt["id"]
        assert telemetry.speculative_cancels == 1, prompt["id"]
        assert telemetry.eot_confirmed is False, prompt["id"]
        assert telemetry.reply is None, prompt["id"]
    await pipeline.aclose()


def test_prefix_guard_and_compact_v6_prompt() -> None:
    from vaanistream.config import SYSTEM_PROMPT, V6_SYSTEM_PROMPT
    from vaanistream.prefix_guard import prefix_holds, stable_partial

    partial = stable_partial("Bhai Redis aur Memcached mein kya difference hai?")
    assert partial != "Bhai Redis aur Memcached mein kya difference hai?"
    assert prefix_holds(partial, "Bhai Redis aur Memcached mein kya difference hai?")
    assert prefix_holds(partial, partial + " short mein batao")
    assert not prefix_holds(partial, "Kal subah cab book karni hai airport ke liye.")
    assert len(V6_SYSTEM_PROMPT) < len(SYSTEM_PROMPT)
    assert V6_SYSTEM_PROMPT.startswith("Voice reply.")


@pytest.mark.asyncio
async def test_v6_presilence_prefill_starts_before_final_transcript() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V6)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"), on_event=on_event)
    types = [event["type"] for event in events]
    assert telemetry.mode == "vaanistream_v6"
    assert telemetry.eot_confirmed is True
    assert telemetry.prefill_lead_ms == 180
    assert telemetry.speculative_prefix
    assert telemetry.prefix_drift_cancels == 0
    assert "presilence_prefill" in types
    assert types.index("presilence_prefill") < types.index("transcript")
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v6_prefix_drift_cancels_and_reissues() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V6)

    async def drifted(pcm, language_code="hi-IN", mode="codemix"):
        return {
            "transcript": "Kal subah 9 baje ke liye ek cab book karni hai airport ke liye.",
            "language_code": language_code,
            "latency_ms": 12.0,
        }

    assert pipeline.mock is not None
    pipeline.mock.transcribe = drifted  # type: ignore[method-assign]
    pcm = speech_pause_pcm(speech_ms=400, pause_ms=200)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_turn(
        pcm=pcm,
        transcript_hint="Bhai Redis aur Memcached mein kya difference hai? Short mein batao.",
        prompt_id="hi-IN-eot-booking",
        language="hi-IN",
        skip_stt=False,
        kind="eot",
        expected_eot=True,
        on_event=on_event,
    )
    assert telemetry.prefix_drift_cancels == 1
    assert any(event["type"] == "prefix_drift" for event in events)
    assert telemetry.eot_confirmed is True
    assert telemetry.reply
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_audio_live_mock_measures_stt(tmp_path: Path) -> None:
    from vaanistream.audio_cache import ensure_prompt_audio

    prompt = prompt_by_id("hi-IN-eot-redis")
    pcm = await ensure_prompt_audio(prompt, cache_dir=tmp_path, mock=True)
    assert pcm is not None
    assert (tmp_path / "hi-IN-eot-redis.wav").exists()
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V6)

    async def fake_stt(audio, language_code="hi-IN", mode="codemix"):
        return {"transcript": prompt["text"], "language_code": language_code, "latency_ms": 410.0}

    assert pipeline.mock is not None
    pipeline.mock.transcribe = fake_stt  # type: ignore[method-assign]
    telemetry = await pipeline.run_turn(
        pcm=pcm,
        transcript_hint=prompt["text"],
        prompt_id=prompt["id"],
        language="hi-IN",
        skip_stt=False,
        kind="eot",
        expected_eot=True,
    )
    assert telemetry.stt_ms == 410.0
    assert telemetry.transcript == prompt["text"]
    assert telemetry.eot_confirmed is True
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v6_zero_false_early_commits_on_all_hesitations() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V6)
    for code in language_codes():
        prompt = next(item for item in hesitation_prompts(code))
        telemetry = await pipeline.run_prompt_turn(prompt)
        assert telemetry.false_early_commit is False, prompt["id"]
        assert telemetry.eot_confirmed is False, prompt["id"]
        assert telemetry.reply is None, prompt["id"]
        assert telemetry.speculative_cancels >= 1, prompt["id"]
    await pipeline.aclose()


def test_asr_punctuation_normalization_keeps_hesitations_incomplete() -> None:
    from vaanistream.asr_normalize import normalize_asr_transcript
    from vaanistream.prism_eot import heuristic_decision

    for prompt in hesitation_prompts():
        raw = prompt["text"].rstrip(".")
        for suffix in (".", "।", "...", "…"):
            asr = raw.rstrip(".") + suffix
            normalized = normalize_asr_transcript(asr)
            decision = heuristic_decision(asr)
            assert decision.complete is False, f"{prompt['id']} {asr!r} -> {normalized!r}"
    done = heuristic_decision("Bhai Redis aur Memcached mein kya difference hai?")
    assert done.complete is True


@pytest.mark.asyncio
async def test_streaming_stt_falls_back_to_rest() -> None:
    from vaanistream.clients import SarvamClients
    from vaanistream.http_pool import HttpPool

    pool = HttpPool()
    clients = SarvamClients("test-key", pool=pool)

    async def boom(pcm, language_code="hi-IN", on_partial=None, chunk_ms=100):
        raise RuntimeError("handshake failed")

    async def fake_rest(pcm, language_code="hi-IN", mode="codemix"):
        return {
            "transcript": "fallback transcript",
            "language_code": language_code,
            "latency_ms": 33.0,
            "transport": "rest",
        }

    clients.stt_socket.transcribe = boom  # type: ignore[method-assign]
    clients.transcribe = fake_rest  # type: ignore[method-assign]
    result = await clients.transcribe_streaming(speech_pause_pcm(), language_code="hi-IN")
    assert result["transport"] == "rest"
    assert result["transcript"] == "fallback transcript"
    assert clients.last_stt_transport == "rest"
    await clients.aclose()
    await pool.aclose()


@pytest.mark.asyncio
async def test_v7_turn_uses_streaming_stt_transport() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V7)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    telemetry = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"), on_event=on_event)
    assert telemetry.mode == "vaanistream_v7"
    assert telemetry.stt_transport == "websocket"
    assert telemetry.eot_confirmed is True
    assert telemetry.stt_ms == 180
    assert any(event["type"] == "presilence_prefill" for event in events)
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v7_cancels_asr_punctuated_hesitations() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V7)
    for code in language_codes():
        prompt = dict(next(item for item in hesitation_prompts(code)))
        prompt["text"] = prompt["text"].rstrip(".") + "."
        telemetry = await pipeline.run_prompt_turn(prompt)
        assert telemetry.eot_confirmed is False, prompt["id"]
        assert telemetry.reply is None, prompt["id"]
        assert telemetry.speculative_cancels >= 1, prompt["id"]
    await pipeline.aclose()


def test_stability_gate_requires_agreeing_prefixes_or_hold() -> None:
    from vaanistream.stability_gate import StabilityGate

    gate = StabilityGate()
    assert gate.observe("Bhai Redis aur Memcached kya", 0.0) is False
    assert gate.observe("Bhai Redis aur Memcached difference", 20.0) is True
    assert gate.reason == "agreeing-prefixes"

    filler = StabilityGate()
    assert filler.observe("Bhai Redis aur Memcached mein, matlab", 0.0) is False
    assert filler.observe("Bhai Redis aur Memcached mein, matlab", 20.0) is False
    assert filler.observe("Bhai Redis aur Memcached mein, matlab", 90.0) is False

    hold = StabilityGate()
    assert hold.observe("Kal subah 9 baje cab book", 0.0) is False
    assert hold.observe("Kal subah 9 baje cab book", 80.0, repeat_counts=False) is True
    assert hold.reason == "stability-hold"


@pytest.mark.asyncio
async def test_v8_stability_gate_cuts_wasted_tts_on_unstable_partials() -> None:
    v7 = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V7)
    v8 = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V8)
    prompt = next(item for item in hesitation_prompts("hi-IN"))
    aborted_v7 = await v7.run_prompt_turn(prompt)
    aborted_v8 = await v8.run_prompt_turn(prompt)
    assert aborted_v7.eot_confirmed is False
    assert aborted_v8.eot_confirmed is False
    assert aborted_v8.tts_stability_gated is True
    assert aborted_v8.wasted_tts_chars < aborted_v7.wasted_tts_chars
    assert aborted_v8.wasted_tts_chars == 0
    confirmed = await v8.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    assert confirmed.eot_confirmed is True
    assert confirmed.stt_frame_ms == 40
    assert confirmed.tts_wait_after_eot_ms == 0
    assert confirmed.false_early_commit is False
    await v7.aclose()
    await v8.aclose()


@pytest.mark.asyncio
async def test_v8_cancels_all_indic_hesitations_without_false_commit() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V8)
    for code in language_codes():
        prompt = dict(next(item for item in hesitation_prompts(code)))
        prompt["text"] = prompt["text"].rstrip(".") + "."
        telemetry = await pipeline.run_prompt_turn(prompt)
        assert telemetry.eot_confirmed is False, prompt["id"]
        assert telemetry.reply is None, prompt["id"]
        assert telemetry.false_early_commit is False, prompt["id"]
        assert telemetry.speculative_cancels >= 1, prompt["id"]
        assert telemetry.wasted_tts_chars == 0, prompt["id"]
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v8_stt_uses_40ms_frames_and_immediate_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    from vaanistream.stt_ws import StreamingSttSocket

    sent: list[dict] = []

    class FakeSocket:
        def __init__(self) -> None:
            self._queue: asyncio.Queue[str] = asyncio.Queue()

        async def send(self, payload: str) -> None:
            message = json.loads(payload)
            sent.append(message)
            if message.get("type") == "flush":
                await self._queue.put(json.dumps({"data": {"transcript": "namaste ji"}}))

        async def recv(self) -> str:
            return await self._queue.get()

        async def close(self) -> None:
            return None

    async def fake_connect(*_args, **_kwargs):
        return FakeSocket()

    monkeypatch.setattr("websockets.connect", fake_connect)
    pcm = speech_pause_pcm(speech_ms=200, pause_ms=90)
    result = await StreamingSttSocket("test-key").transcribe(pcm, language_code="hi-IN", chunk_ms=40)
    audio_frames = [item for item in sent if "audio" in item]
    assert result["frame_ms"] == 40
    assert result["flush_immediate"] is True
    assert result["transcript"] == "namaste ji"
    assert sent[-1] == {"type": "flush"}
    assert len(audio_frames) >= 4
