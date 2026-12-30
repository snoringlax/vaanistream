# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Free Hindi and English support, and commercial-license errors for paid languages."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from vaanistream.languages import language_codes, normalize_language
from vaanistream.licensing import CommercialLicenseError, commercial_license_message
from vaanistream.pipeline import PipelineMode, VoicePipeline
from vaanistream.prompts import prompt_by_id
from vaanistream.turn_detector_v2 import IndicTurnDetectorV2


def test_free_build_lists_hindi_and_english_only() -> None:
    assert language_codes() == ["hi-IN", "en-IN"]
    assert normalize_language("hi-IN") == "hi-IN"
    assert normalize_language("en-IN") == "en-IN"
    assert normalize_language("english") == "en-IN"


def test_free_detector_handles_hindi_and_english() -> None:
    detector = IndicTurnDetectorV2()
    assert detector.decide("Bhai Redis aur Memcached mein kya difference hai? Short mein batao.", 220).end_of_turn
    assert detector.decide("what is my account balance", 220).end_of_turn
    assert detector.decide("Bhai Redis aur Memcached mein, matlab...", 850).end_of_turn is False
    assert detector.decide("I wanted to ask about my refund, umm...", 850).end_of_turn is False


@pytest.mark.asyncio
async def test_free_pipeline_runs_hindi_and_english() -> None:
    pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V13)
    hindi = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    english = await pipeline.run_prompt_turn(prompt_by_id("en-IN-eot-balance"))
    held = await pipeline.run_prompt_turn(prompt_by_id("en-IN-hesitation"))
    assert hindi.language == "hi-IN"
    assert hindi.eot_confirmed is True
    assert english.language == "en-IN"
    assert english.eot_confirmed is True
    assert held.eot_confirmed is False
    await pipeline.aclose()


@pytest.mark.parametrize(
    "language",
    ["ta-IN", "te-IN", "kn-IN", "bn-IN", "mr-IN", "gu-IN", "ml-IN", "pa-IN", "od-IN", "tamil"],
)
def test_paid_languages_raise_commercial_license_error(language: str) -> None:
    with pytest.raises(CommercialLicenseError) as caught:
        normalize_language(language)
    message = str(caught.value)
    assert "commercial" in message.lower()
    assert "Hindi and English" in message
    assert "COMMERCIAL.md" in message


def test_paid_language_http_routes_return_license_message() -> None:
    from server import app

    client = TestClient(app)
    prompts = client.get("/api/prompts", params={"language": "ta-IN"})
    assert prompts.status_code == 402
    body = prompts.json()
    assert body["license"] == "commercial"
    assert "commercial" in body["error"].lower()
    demo = client.get("/api/demo", params={"language": "kn-IN", "mode": "vaanistream_v7"})
    assert demo.status_code == 402
    assert "COMMERCIAL.md" in demo.json()["error"]
    languages = client.get("/api/languages").json()
    locked = {item["code"] for item in languages["locked_languages"]}
    assert locked == {"bn-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN", "mr-IN", "gu-IN", "pa-IN", "od-IN"}


def test_license_message_names_the_language() -> None:
    message = commercial_license_message("ta-IN")
    assert "Tamil" in message
    assert "paid commercial license" in message
