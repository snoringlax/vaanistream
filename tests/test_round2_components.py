# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Tests for the Round 2 turn detector and streaming chunker."""

from __future__ import annotations

from benchmarks.turn_detector_blind_data import blind_cases, blind_utterances
from benchmarks.turn_detector_blind2_data import blind2_cases, blind2_utterances
from benchmarks.turn_detector_data import base_utterances
from vaanistream.prosody_chunker import ProsodyChunker
from vaanistream.turn_detector_v2 import IndicTurnDetectorV2


def test_blind_splits_are_new_and_large_enough() -> None:
    old = {b.text for b in base_utterances()}
    blind = blind_utterances()
    blind2 = blind2_utterances()
    assert len(blind) >= 120
    assert len(blind_cases()) >= 480
    assert len(blind2) >= 120
    assert len(blind2_cases()) >= 480
    assert not ({b.text for b in blind} & old)
    assert not ({b.text for b in blind2} & old)
    assert not ({b.text for b in blind} & {b.text for b in blind2})
    languages = {b.language for b in blind}
    assert len(languages) == 11


def test_v2_waits_on_hesitation_and_commits_regional_why_and_commands() -> None:
    detector = IndicTurnDetectorV2()
    for text in (
        "Bhai Redis aur Memcached mein, matlab...",
        "mujhe mumbai se delhi ki",
        "agar kal barish hui toh",
        "mera mobile number hai 98 76",
        "ek second, main laptop khol leta hoon",
    ):
        assert detector.decide(text, 850).end_of_turn is False, text
    for text in (
        "kal ka mausam kaisa rahega",
        "please mera address badal dijiye",
        "what is my account balance",
        "haan",
    ):
        assert detector.decide(text, 220).end_of_turn is True, text


def test_prosody_chunker_keeps_amounts_times_and_titles_together() -> None:
    text = "Aapke account mein ₹1,250.50 balance hai, aur next EMI 5:30 PM pe deduct hogi. Dr. Sharma kal milenge."
    chunker = ProsodyChunker()
    chunks: list[str] = []
    for piece in text.split(" "):
        chunks.extend(chunker.push(piece + " "))
    chunks.extend(chunker.flush())
    joined = " | ".join(chunks)
    assert "₹1,250.50" in joined
    assert "5:30" in joined
    assert not any(chunk.rstrip().endswith(("₹1,", "5:", "Dr.")) for chunk in chunks)
    assert "Dr. Sharma" in joined
