"""Day-2 tests for VAD, clause chunking, Prism fallback, and dry-run bench."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vaanistream.audio import silence_pcm, speech_pause_pcm, tone_pcm
from vaanistream.chunker import ClauseChunker, split_clauses
from vaanistream.pipeline import PipelineMode, VoicePipeline
from vaanistream.prism_eot import (
    PrismEndOfTurn,
    average_parsed,
    build_questions,
    heuristic_decision,
    parse_prism_payload,
)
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
    tamil = heuristic_decision("En order status enna? Tracking ID SMS la varala.")
    assert tamil.language == "tamil"


def test_prism_debias_averages_reversed_option_order() -> None:
    calls: list[dict] = []

    def transport(body: dict) -> dict:
        calls.append(body)
        language = body["questions"]["language"]["criteria"]
        first_key = next(iter(language))
        # Simulate residual order bias: the first option gets a bump.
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


@pytest.mark.asyncio
async def test_dry_run_pipeline_emits_clauses_and_telemetry() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM)
    events: list[dict] = []

    async def on_event(event: dict) -> None:
        events.append(event)

    from vaanistream.prompts import PROMPTS

    telemetry = await pipeline.run_prompt_turn(PROMPTS[0], on_event=on_event)
    assert telemetry.dry_run is True
    assert telemetry.ttfa_ms is not None
    assert telemetry.ttfa_ms < 600
    assert telemetry.clauses
    assert any(event["type"] == "prism" for event in events)
    assert any(event["type"] == "clause" for event in events)


@pytest.mark.asyncio
async def test_barge_in_sets_cancellation_latency() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM)
    elapsed = await pipeline.barge_in()
    assert elapsed >= 0.0
    assert pipeline.last_barge_in_ms == elapsed


def test_dry_run_benchmark_writes_compare_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results").mkdir()
    from benchmark_compare import main

    rc = main(["--dry-run"])
    assert rc == 0
    payload = json.loads((tmp_path / "results" / "compare.json").read_text())
    assert payload["mode"] == "dry-run"
    assert payload["naive"]["summary"]["ttfa_ms"]["p50"] is not None
    assert payload["vaanistream"]["summary"]["ttfa_ms"]["p50"] is not None
    assert (
        payload["vaanistream"]["summary"]["ttfa_ms"]["p50"]
        < payload["naive"]["summary"]["ttfa_ms"]["p50"]
    )
    assert payload["naive"]["summary"]["ttfa_ms"]["p99"] is not None


def test_health_endpoint() -> None:
    from server import app

    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    index = client.get("/")
    assert index.status_code == 200
    assert "VaaniStream" in index.text
