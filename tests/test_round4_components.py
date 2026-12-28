"""Tests for Round 4: pipeline v10 and the streaming audio front-end."""

from __future__ import annotations

import numpy as np
import pytest

from vaanistream.audio_frontend import (
    StreamingAudioFrontend,
    StreamingHighPass,
    peak_normalize,
)
from vaanistream.config import canonical_mode
from vaanistream.pipeline import (
    PipelineMode,
    VoicePipeline,
    cross_script_prefix,
    dropped_filler_hesitation,
    shares_code_mixed_terms,
)
from vaanistream.prompts import PROMPTS


def prompt_by_id(prompt_id: str) -> dict:
    return next(p for p in PROMPTS if p["id"] == prompt_id)


def test_v10_mode_aliases_and_earlier_modes_still_parse() -> None:
    assert canonical_mode("v10") == "vaanistream_v10"
    assert canonical_mode("pipeline_v10") == "vaanistream_v10"
    assert PipelineMode.parse("v10") == PipelineMode.VAANISTREAM_V10
    for n in range(1, 10):
        assert PipelineMode.parse(f"v{n}").value == f"vaanistream_v{n}"


def test_v10_detects_saaras_dropped_filler_hesitations() -> None:
    # Exact Saaras transcripts from the four live hesitations v9 answered.
    assert dropped_filler_hesitation("order status.") == "saaras-dropped-filler-fragment"
    assert dropped_filler_hesitation("NA order status ఏంటి అంతే.") == "saaras-ante-final"
    assert dropped_filler_hesitation("माझा electricity bill.") == "saaras-dropped-filler-fragment"
    assert dropped_filler_hesitation("നാളെ morning bus.") == "saaras-dropped-filler-fragment"
    # Complete turns and short acknowledgements must not be held by this rule.
    assert dropped_filler_hesitation("हाँ।") is None
    assert dropped_filler_hesitation("ठीक है।") is None
    assert dropped_filler_hesitation("कल सुबह 9:00 बजे के लिए एक cab book करनी है, airport के लिए।") is None
    assert dropped_filler_hesitation("என் order status என்ன?") is None


def test_v10_cross_script_prefix_matching() -> None:
    assert cross_script_prefix(
        "Bhai Redis aur Memcached mein kya difference hai? Short mein",
        "भाई radius और memcast में क्या difference है?",
    )
    assert not cross_script_prefix("Bhai Redis", "Bhai Redis aur")
    assert shares_code_mixed_terms("En order status, wait, tracking", "order status.")
    assert shares_code_mixed_terms("Naale morning bus,", "നാളെ morning bus.")


@pytest.mark.asyncio
async def test_v10_confirms_complete_turn_and_holds_hesitation() -> None:
    pipeline = VoicePipeline(dry_run=True, mode="v10")
    done = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-eot-redis"))
    assert done.mode == "vaanistream_v10"
    assert done.eot_confirmed is True
    held = await pipeline.run_prompt_turn(prompt_by_id("hi-IN-hesitation"))
    assert held.eot_confirmed is False
    await pipeline.aclose()


@pytest.mark.asyncio
async def test_v9_still_answers_dropped_filler_fragment_but_v10_holds_it() -> None:
    v10 = VoicePipeline(dry_run=True, mode="v10")
    decision = v10._local_turn_decision("order status.")
    assert decision is not None and decision.complete is False
    v9 = VoicePipeline(dry_run=True, mode="v9")
    old = v9._local_turn_decision("order status.")
    assert old is not None and old.complete is True
    await v10.aclose()
    await v9.aclose()


def _tone(freq: float, seconds: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(16000 * seconds)) / 16000
    return amp * np.sin(2 * np.pi * freq * t)


def test_highpass_removes_rumble_and_is_continuous_across_slices() -> None:
    rumble = _tone(30, 1.0, 0.5)
    voice = _tone(300, 1.0, 0.2)
    x = rumble + voice
    hp = StreamingHighPass()
    chunked = np.concatenate([hp.process(x[i : i + 320]) for i in range(0, x.size, 320)])
    whole = StreamingHighPass().process(x)
    assert np.max(np.abs(chunked - whole)) < 1e-9
    tail = slice(8000, None)
    rumble_gain = np.sqrt(np.mean(StreamingHighPass().process(rumble)[tail] ** 2)) / np.sqrt(np.mean(rumble[tail] ** 2))
    voice_gain = np.sqrt(np.mean(StreamingHighPass().process(voice)[tail] ** 2)) / np.sqrt(np.mean(voice[tail] ** 2))
    assert rumble_gain < 0.2
    assert voice_gain > 0.9


def test_frontend_levels_quiet_speech_without_clipping_and_streams_20ms_slices() -> None:
    rng = np.random.default_rng(0)
    quiet = 0.01 * rng.standard_normal(16000 * 2)
    loud = 0.9 * rng.standard_normal(16000)
    fe = StreamingAudioFrontend()
    out_quiet = fe.process(quiet)
    out_loud = fe.process(loud)
    assert out_quiet.shape == quiet.shape
    assert np.max(np.abs(out_loud)) <= 0.999
    assert np.sqrt(np.mean(out_quiet[8000:] ** 2)) > np.sqrt(np.mean(quiet[8000:] ** 2))
    assert np.all(np.isfinite(out_quiet))
    assert np.max(np.abs(peak_normalize(quiet))) == pytest.approx(0.95, rel=1e-6)
