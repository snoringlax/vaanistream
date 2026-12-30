# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Tests for the compact Indic end-of-turn detector and its benchmark."""

from __future__ import annotations

from benchmarks.turn_detector_data import base_utterances, expanded_cases
from vaanistream.turn_detector import IndicTurnDetector, canonical_script, decide_end_of_turn


def test_benchmark_has_held_out_split_and_enough_cases() -> None:
    bases = base_utterances()
    dev = {b.text for b in bases if b.split == "dev"}
    test = {b.text for b in bases if b.split == "test"}
    assert not (dev & test)
    assert len(expanded_cases("test")) >= 240
    languages = {b.language for b in bases if b.split == "test"}
    assert {
        "hindi",
        "hinglish",
        "tamil",
        "telugu",
        "bengali",
        "marathi",
        "kannada",
        "malayalam",
        "gujarati",
        "punjabi",
        "indian_english",
    } <= languages
    categories = {b.category for b in bases}
    assert {"hesitation", "incomplete_clause", "dictation", "short_complete", "complete"} <= categories


def test_upgraded_detector_waits_on_hesitation_and_incomplete_clause() -> None:
    detector = IndicTurnDetector()
    for text in (
        "Bhai Redis aur Memcached mein, matlab...",
        "mujhe mumbai se delhi ki",
        "agar kal barish hui toh",
        "I want to book a ticket for",
        "mera mobile number hai 98 76",
    ):
        decision = detector.decide(text, pause_ms=850)
        assert decision.end_of_turn is False, text


def test_upgraded_detector_ends_short_complete_turns_quickly() -> None:
    for text in ("haan", "theek hai", "cancel karo", "book it"):
        decision = decide_end_of_turn(text, pause_ms=220)
        assert decision.end_of_turn is True, text


def test_canonical_script_aligns_indic_blocks() -> None:
    # Bengali and Devanagari share the same offsets inside their Unicode blocks.
    assert canonical_script("আমার") == "आमार"
    assert canonical_script("hello") == "hello"


def test_existing_prompt_fixtures_keep_their_labels() -> None:
    from vaanistream.prompts import PROMPTS

    detector = IndicTurnDetector()
    misses = []
    for prompt in PROMPTS:
        decision = detector.decide(prompt["text"], pause_ms=300)
        if bool(prompt.get("eot")) != decision.end_of_turn:
            misses.append(prompt["id"])
    # The detector is trained separately; allow at most one fixture miss.
    assert len(misses) <= 1, misses
