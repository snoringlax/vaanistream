#!/usr/bin/env python3
# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Barge-in (interruption) benchmark for Indian-language voice agents.

Each case plays a listener sound into the microphone while the assistant is
speaking, as 20 ms frames of 16 kHz audio, plus the streaming speech
recognition transcripts that sound would produce. Four systems decide whether
and when to stop the assistant's playback:

* Industry standard A: naive acoustic barge-in (cancel on any sound > 100 ms)
* Industry standard B: transcript-gated barge-in (cancel only after a
  transcript with non-backchannel words arrives)
* VaaniStream v8 current barge-in (local voice detector BARGE_IN event)
* VaaniStream upgraded backchannel-aware barge-in controller

Categories: real interruptions, Indian listener backchannels, short ambient
noise bursts (cough / click / keyboard), plus a small stress group.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vaanistream.audio import iter_frames  # noqa: E402
from vaanistream.barge_in import (  # noqa: E402
    BackchannelAwareBargeIn,
    classify_transcript,
)
from vaanistream.vad import LocalVad  # noqa: E402

SR = 16_000
FRAME_MS = 20
LEAD_MS = 300
TAIL_MS = 1100
RESULTS = Path(__file__).resolve().parents[1] / "results" / "barge_in_bench.json"

LANGUAGES = (
    "hindi", "hinglish", "tamil", "telugu", "bengali", "marathi",
    "kannada", "malayalam", "gujarati", "punjabi", "indian_english",
)

BACKCHANNELS: dict[str, list[str]] = {
    "hindi": ["hmm", "haan", "haan haan", "ji", "accha", "theek", "sahi", "हाँ", "जी", "अच्छा"],
    "hinglish": ["hmm", "haan", "ok", "okay", "right", "haan haan", "accha", "theek hai"],
    "tamil": ["aama", "seri", "hmm", "ஆமா", "சரி", "aama aama"],
    "telugu": ["avunu", "sare", "hmm", "అవును", "సరే", "avunu avunu"],
    "bengali": ["hyan", "accha", "hmm", "হ্যাঁ", "আচ্ছা", "thik"],
    "marathi": ["ho", "ho ho", "bara", "hmm", "हो", "बरं"],
    "kannada": ["haudu", "sari", "hmm", "ಹೌದು", "ಸರಿ"],
    "malayalam": ["athe", "sheri", "hmm", "അതെ", "ശരി"],
    "gujarati": ["haa", "haa haa", "saras", "hmm", "હા", "બરાબર"],
    "punjabi": ["haanji", "haan", "accha", "hmm", "ਹਾਂਜੀ", "ਠੀਕ"],
    "indian_english": ["hmm", "ok", "okay", "right", "yes", "yeah", "mm hmm"],
}

INTERRUPTIONS: dict[str, list[str]] = {
    "hindi": ["Ruko", "Ek minute suno", "Nahi nahi Mumbai nahi Pune", "Rukiye, mujhe kuch aur poochna hai", "Nahi, ye galat hai"],
    "hinglish": ["Wait, stop", "Hold on", "Cancel that", "Ruko ruko, kal nahi parso", "No, I meant the evening flight"],
    "tamil": ["Nillu", "Oru nimisham, kelunga", "Illai illai Chennai illa Madurai", "Vendaam, cancel pannunga"],
    "telugu": ["Aagu", "Okka nimisham, vinandi", "Kadu kadu Hyderabad kadu Vijayawada", "Vaddu, cancel cheyandi"],
    "bengali": ["Thamo", "Ek minute, shunun", "Na na Kolkata na Siliguri", "Cancel korun"],
    "marathi": ["Thamba", "Ek minute, aika", "Nahi nahi Pune nahi Nashik", "Nako, cancel kara"],
    "kannada": ["Nillisi", "Ondu nimisha, keli", "Illa illa Mysuru illa Hubli", "Beda, cancel maadi"],
    "malayalam": ["Nilkku", "Oru nimisham, kelkku", "Alla alla Kochi alla Thrissur", "Venda, cancel cheyyu"],
    "gujarati": ["Ubha raho", "Ek minute, sambhlo", "Nahi nahi Surat nahi Vadodara", "Cancel karo"],
    "punjabi": ["Ruko", "Ik minute, suno", "Nahi nahi Ludhiana nahi Amritsar", "Cancel karo"],
    "indian_english": ["Wait, stop", "Hold on", "Cancel that", "No no, not Mumbai, Pune", "Actually change it to Friday"],
}

NOISES = ("cough", "click", "keyboard", "door_thud", "throat_clear")


@dataclass
class Case:
    id: str
    language: str
    category: str  # interruption | backchannel | noise | stress_*
    text: str
    audio: np.ndarray
    onset_ms: float
    sound_ms: float
    transcripts: list[tuple[float, str, bool]] = field(default_factory=list)
    expect_cancel: bool = False
    note: str = ""


def _voiced(duration_ms: float, rng: np.random.Generator, f0: float) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    t = np.arange(n) / SR
    f = f0 * (1.0 + 0.04 * np.sin(2 * np.pi * 3.0 * t))
    phase = 2 * np.pi * np.cumsum(f) / SR
    x = 0.20 * np.sin(phase) + 0.09 * np.sin(2 * phase) + 0.04 * np.sin(3 * phase)
    x += rng.normal(0, 0.004, n)
    env = np.minimum(1.0, np.minimum(np.arange(n), n - np.arange(n)) / (0.012 * SR))
    # syllable-like amplitude modulation
    env = env * (0.75 + 0.25 * np.sin(2 * np.pi * 4.5 * t) ** 2)
    return (x * env).astype(np.float32)


def _noise(kind: str, duration_ms: float, rng: np.random.Generator) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    t = np.arange(n) / SR
    if kind == "click":
        x = 0.35 * np.sin(2 * np.pi * rng.uniform(1200, 3200) * t) * np.exp(-t * 90)
    elif kind == "keyboard":
        x = rng.normal(0, 0.25, n) * np.exp(-t * 70)
    elif kind == "door_thud":
        x = 0.3 * np.sin(2 * np.pi * 90 * t) * np.exp(-t * 35) + rng.normal(0, 0.03, n) * np.exp(-t * 50)
    else:  # cough / throat clear: low-passed noise burst
        raw = rng.normal(0, 1, n)
        k = 3 if kind == "cough" else 4
        x = np.convolve(raw, np.ones(k) / k, mode="same")
        x = x / (np.std(x) + 1e-9) * 0.09 * np.hanning(n)
    return x.astype(np.float32)


def _compose(sound: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    lead = rng.normal(0, 0.0015, int(SR * LEAD_MS / 1000)).astype(np.float32)
    tail = rng.normal(0, 0.0015, int(SR * TAIL_MS / 1000)).astype(np.float32)
    return np.concatenate([lead, sound, tail]), float(LEAD_MS)


def _syllables(text: str) -> int:
    words = [w for w in text.replace(",", " ").split() if w]
    return max(1, sum(max(1, len(w) // 3) for w in words))


def build_cases(seed: int = 7) -> list[Case]:
    rng = np.random.default_rng(seed)
    cases: list[Case] = []
    idx = 0

    def add(language: str, category: str, text: str, sound: np.ndarray, expect_cancel: bool,
            transcript_delay: float | None, note: str = "") -> None:
        nonlocal idx
        audio, onset = _compose(sound, rng)
        dur = len(sound) * 1000.0 / SR
        transcripts: list[tuple[float, str, bool]] = []
        if transcript_delay is not None and text:
            partial_at = onset + transcript_delay
            words = text.split()
            if len(words) > 2:
                transcripts.append((partial_at, " ".join(words[:2]), False))
                transcripts.append((partial_at + 160.0, text, True))
            else:
                transcripts.append((partial_at, text, True))
        cases.append(Case(f"barge-{idx:03d}", language, category, text, audio, onset, dur,
                          transcripts, expect_cancel, note))
        idx += 1

    for lang in LANGUAGES:
        for text in INTERRUPTIONS[lang]:
            syl = _syllables(text)
            dur = float(np.clip(150 * syl + rng.uniform(-30, 40), 220, 1900))
            delay = float(rng.uniform(330, 520))
            add(lang, "interruption", text, _voiced(dur, rng, rng.uniform(150, 230)), True, delay)
        for text in BACKCHANNELS[lang]:
            words = len(text.split())
            dur = float(rng.uniform(110, 230) if words == 1 else rng.uniform(190, 275))
            delay = float(rng.uniform(330, 520))
            add(lang, "backchannel", text, _voiced(dur, rng, rng.uniform(170, 260)), False, delay)
        for kind in NOISES:
            dur = float(rng.uniform(30, 115))
            add(lang, "noise", "", _noise(kind, dur, rng), False, None, note=kind)

    # Stress group: reported separately, not part of the headline categories.
    for lang in LANGUAGES:
        text = BACKCHANNELS[lang][1]
        dur = float(rng.uniform(320, 460))
        add(lang, "stress_long_backchannel", text + " " + text, _voiced(dur, rng, 200), False,
            float(rng.uniform(330, 420)), note="backchannel longer than 280 ms")
        dur = float(rng.uniform(150, 260))
        add(lang, "stress_dropped_transcript", INTERRUPTIONS[lang][0], _voiced(dur, rng, 190), True,
            None, note="short real interruption whose transcript never arrives")
        dur = float(rng.uniform(90, 115))
        add(lang, "stress_voiced_short_noise", "", _voiced(dur, rng, 210), False, None,
            note="very short voiced-sounding burst with no words")
    return cases


def _frames(case: Case) -> list[np.ndarray]:
    size = SR * FRAME_MS // 1000
    return list(iter_frames(case.audio, size))


def run_naive_acoustic(case: Case, threshold_ms: int = 100) -> dict[str, Any]:
    vad = LocalVad()
    run = 0
    t0 = time.perf_counter_ns()
    decision = None
    for i, frame in enumerate(_frames(case)):
        end_ms = (i + 1) * FRAME_MS
        feats = vad.features(frame)
        run = run + FRAME_MS if feats.is_speech else 0
        if run > threshold_ms and decision is None:
            decision = end_ms
    cpu_us = (time.perf_counter_ns() - t0) / 1000.0 / max(1, len(_frames(case)))
    return {"cancelled": decision is not None, "decision_ms": decision, "cpu_us_per_frame": cpu_us,
            "duck_ms": None}


def run_v8_current(case: Case) -> dict[str, Any]:
    vad = LocalVad()
    vad.set_assistant_speaking(True)
    decision = None
    frames = _frames(case)
    t0 = time.perf_counter_ns()
    for frame in frames:
        for event in vad.process_frame(frame):
            if event.type.value == "BARGE_IN" and decision is None:
                decision = event.time_ms
    cpu_us = (time.perf_counter_ns() - t0) / 1000.0 / max(1, len(frames))
    return {"cancelled": decision is not None, "decision_ms": decision, "cpu_us_per_frame": cpu_us,
            "duck_ms": None}


def run_transcript_gated(case: Case) -> dict[str, Any]:
    decision = None
    t0 = time.perf_counter_ns()
    for at, text, final in sorted(case.transcripts):
        if classify_transcript(text) == "interruption":
            decision = at
            break
    cpu_us = (time.perf_counter_ns() - t0) / 1000.0
    return {"cancelled": decision is not None, "decision_ms": decision, "cpu_us_per_frame": cpu_us,
            "duck_ms": None}


def run_upgraded(case: Case) -> dict[str, Any]:
    vad = LocalVad()
    controller = BackchannelAwareBargeIn()
    frames = _frames(case)
    pending = sorted(case.transcripts)
    t0 = time.perf_counter_ns()
    for i, frame in enumerate(frames):
        end_ms = float((i + 1) * FRAME_MS)
        while pending and pending[0][0] <= end_ms:
            at, text, final = pending.pop(0)
            controller.on_transcript(at, text, final)
        feats = vad.features(frame)
        voiced = feats.rms >= max(vad.config.min_rms, vad.noise_floor * vad.config.energy_ratio)
        speechlike = voiced and feats.zcr <= 0.30
        controller.on_frame(end_ms, voiced, speechlike)
        if controller.cancelled:
            break
    cpu_us = (time.perf_counter_ns() - t0) / 1000.0 / max(1, len(frames))
    return {
        "cancelled": controller.cancelled,
        "decision_ms": controller.cancel_time_ms,
        "duck_ms": controller.duck_time_ms,
        "reason": controller.cancel_reason,
        "cpu_us_per_frame": cpu_us,
    }


SYSTEMS = {
    "Industry standard A: naive acoustic barge-in (>100 ms)": run_naive_acoustic,
    "Industry standard B: transcript-gated barge-in": run_transcript_gated,
    "VaaniStream v8 current barge-in": run_v8_current,
    "VaaniStream upgraded backchannel-aware barge-in": run_upgraded,
}


def _pct(num: int, den: int) -> float | None:
    return None if den == 0 else round(100.0 * num / den, 2)


def summarize(cases: list[Case], rows: list[dict[str, Any]], software_cancel_ms: float) -> dict[str, Any]:
    def group(cat: str) -> list[tuple[Case, dict[str, Any]]]:
        return [(c, r) for c, r in zip(cases, rows) if c.category == cat]

    interrupts = group("interruption")
    backs = group("backchannel")
    noises = group("noise")
    latencies = [
        (r["decision_ms"] - c.onset_ms) + software_cancel_ms
        for c, r in interrupts
        if r["cancelled"] and r["decision_ms"] is not None
    ]
    ducks = [
        r["duck_ms"] - c.onset_ms
        for c, r in interrupts
        if r.get("duck_ms") is not None
    ]
    out = {
        "cases": len(cases),
        "interruptions": len(interrupts),
        "backchannels": len(backs),
        "noise_bursts": len(noises),
        "true_interruption_recall_pct": _pct(sum(1 for _, r in interrupts if r["cancelled"]), len(interrupts)),
        "false_interruption_backchannel_pct": _pct(sum(1 for _, r in backs if r["cancelled"]), len(backs)),
        "false_interruption_noise_pct": _pct(sum(1 for _, r in noises if r["cancelled"]), len(noises)),
        "median_cancel_latency_ms": None if not latencies else round(statistics.median(latencies), 2),
        "p95_cancel_latency_ms": None if not latencies else round(float(np.percentile(latencies, 95)), 2),
        "median_soft_duck_latency_ms": None if not ducks else round(statistics.median(ducks), 2),
        "software_cancel_ms": round(software_cancel_ms, 3),
        "cpu_us_per_frame": round(float(np.median([r["cpu_us_per_frame"] for r in rows])), 2),
    }
    for cat in ("stress_long_backchannel", "stress_dropped_transcript", "stress_voiced_short_noise"):
        items = group(cat)
        cancelled = sum(1 for _, r in items if r["cancelled"])
        if cat == "stress_dropped_transcript":
            out[cat + "_recall_pct"] = _pct(cancelled, len(items))
        else:
            out[cat + "_false_interruption_pct"] = _pct(cancelled, len(items))
    per_lang: dict[str, Any] = {}
    for lang in LANGUAGES:
        li = [(c, r) for c, r in interrupts if c.language == lang]
        lb = [(c, r) for c, r in backs if c.language == lang]
        ln = [(c, r) for c, r in noises if c.language == lang]
        per_lang[lang] = {
            "recall_pct": _pct(sum(1 for _, r in li if r["cancelled"]), len(li)),
            "backchannel_false_pct": _pct(sum(1 for _, r in lb if r["cancelled"]), len(lb)),
            "noise_false_pct": _pct(sum(1 for _, r in ln if r["cancelled"]), len(ln)),
        }
    out["per_language"] = per_lang
    misses = [
        {"id": c.id, "language": c.language, "category": c.category, "text": c.text,
         "sound_ms": round(c.sound_ms), "reason": r.get("reason")}
        for c, r in zip(cases, rows)
        if r["cancelled"] != c.expect_cancel
    ]
    out["errors"] = misses
    return out


async def measure_software_cancel_ms() -> float:
    from vaanistream.pipeline import PipelineMode, VoicePipeline, run_barge_in_probe

    samples = []
    for _ in range(15):
        pipeline = VoicePipeline(dry_run=True, mode=PipelineMode.VAANISTREAM_V8)
        samples.append(await run_barge_in_probe(pipeline))
        await pipeline.aclose()
    return float(statistics.median(samples))


def main() -> int:
    import asyncio

    cases = build_cases()
    software_cancel_ms = asyncio.run(measure_software_cancel_ms())
    payload: dict[str, Any] = {
        "benchmark": "barge_in",
        "cases": len(cases),
        "languages": list(LANGUAGES),
        "category_counts": {
            cat: sum(1 for c in cases if c.category == cat)
            for cat in sorted({c.category for c in cases})
        },
        "software_cancel_median_ms": round(software_cancel_ms, 3),
        "systems": {},
    }
    for name, runner in SYSTEMS.items():
        runner(cases[0])  # warm-up
        rows = [runner(c) for c in cases]
        payload["systems"][name] = summarize(cases, rows, software_cancel_ms)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    print(f"cases: {len(cases)}  {payload['category_counts']}")
    print(f"software cancel (pipeline task cancel) median: {software_cancel_ms:.3f} ms")
    header = (f"{'system':<50} {'recall%':>8} {'backch FP%':>10} {'noise FP%':>10} "
              f"{'cancel p50':>10} {'cancel p95':>10} {'duck p50':>9} {'cpu us':>7}")
    print(header)
    for name, s in payload["systems"].items():
        def f(v: Any) -> str:
            return "n/a" if v is None else f"{v:.2f}"
        print(f"{name:<50} {f(s['true_interruption_recall_pct']):>8} "
              f"{f(s['false_interruption_backchannel_pct']):>10} {f(s['false_interruption_noise_pct']):>10} "
              f"{f(s['median_cancel_latency_ms']):>10} {f(s['p95_cancel_latency_ms']):>10} "
              f"{f(s['median_soft_duck_latency_ms']):>9} {s['cpu_us_per_frame']:>7.2f}")
        print("    stress:", {k: v for k, v in s.items() if k.startswith("stress_")},
              " errors:", len(s["errors"]))
    print(f"wrote {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
