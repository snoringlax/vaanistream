# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""Blind end-of-turn benchmark on the brand-new untouched blind split.

Systems:
  * Fixed 500 ms silence timer
  * Fixed 800 ms silence timer
  * LiveKit multilingual turn detector v0.4.1 (real model)
  * VaaniStream v8 offline rules
  * VaaniStream upgraded turn detector v1 (Round 1)
  * VaaniStream upgraded turn detector v2 (Round 2)

Usage:
  python -m benchmarks.turn_detector_blind_bench --out results/turn_detector_bench_blind.json

Metric definitions match benchmarks/turn_detector_bench.py:
  * premature cut-off rate = incomplete cases committed / all incomplete cases
  * awkward wait rate      = complete cases not yet committed / all complete cases
  * average post-speech wait = mean silence needed before a complete turn commits
  * complete turns never committed = complete turns whose commit time is at or
    beyond the 2400 ms penalty (the pause sweep ends at 1400 ms)
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmarks.turn_detector_blind_data import blind_cases, blind_utterances
from benchmarks.turn_detector_blind2_data import blind2_cases, blind2_utterances
from benchmarks.turn_detector_blind2_data import blind2_cases, blind2_utterances
from vaanistream.prism_eot import heuristic_decision
from vaanistream.turn_detector import IndicTurnDetector
from vaanistream.turn_detector_v2 import IndicTurnDetectorV2

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LIVEKIT_PROBS = RESULTS / "livekit_blind_probs.json"

LIVEKIT_MIN_DELAY_MS = 500.0
LIVEKIT_MAX_DELAY_MS = 3000.0
NEVER_COMMIT_PENALTY_MS = 2400.0
V8_SHORT_PAUSE_MS = 180.0


def livekit_threshold(language: str) -> float:
    return 0.011 if language == "indian_english" else 0.0398


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def build_systems() -> dict[str, dict[str, Any]]:
    systems: dict[str, dict[str, Any]] = {}
    systems["Fixed 500 ms silence timer"] = {
        "decide": lambda r: r["pause_ms"] >= 500,
        "score": lambda b: 0.5,
        "commit_ms": lambda b: 500.0,
    }
    systems["Fixed 800 ms silence timer"] = {
        "decide": lambda r: r["pause_ms"] >= 800,
        "score": lambda b: 0.5,
        "commit_ms": lambda b: 800.0,
    }
    lk = json.loads(LIVEKIT_PROBS.read_text())

    def lk_decide(r: dict[str, Any]) -> bool:
        prob = lk[r["uid"]]
        if r["pause_ms"] >= LIVEKIT_MAX_DELAY_MS:
            return True
        if r["pause_ms"] < LIVEKIT_MIN_DELAY_MS:
            return False
        return prob >= livekit_threshold(r["language"])

    systems["LiveKit multilingual turn detector v0.4.1 (real model)"] = {
        "decide": lk_decide,
        "score": lambda b: lk[b.uid],
        "commit_ms": lambda b: LIVEKIT_MIN_DELAY_MS if lk[b.uid] >= livekit_threshold(b.language) else LIVEKIT_MAX_DELAY_MS,
    }
    heur: dict[str, Any] = {}

    def v8(b_uid: str, text: str) -> Any:
        if b_uid not in heur:
            heur[b_uid] = heuristic_decision(text)
        return heur[b_uid]

    systems["VaaniStream v8 offline rules"] = {
        "decide": lambda r: bool(v8(r["uid"], r["text"]).complete) and r["pause_ms"] >= V8_SHORT_PAUSE_MS,
        "score": lambda b: float(v8(b.uid, b.text).end_of_turn),
        "commit_ms": lambda b: V8_SHORT_PAUSE_MS if v8(b.uid, b.text).complete else NEVER_COMMIT_PENALTY_MS,
    }
    v1 = IndicTurnDetector()

    def v1_commit(b: Any) -> float:
        p = v1.probability(b.text)
        if p <= v1.low:
            return v1.safety_timeout_ms
        if p >= v1.high:
            return v1.short_commit_ms
        return v1.uncertain_commit_ms

    systems["VaaniStream upgraded turn detector v1"] = {
        "decide": lambda r: v1.decide(r["text"], r["pause_ms"]).end_of_turn,
        "score": lambda b: v1.probability(b.text),
        "commit_ms": v1_commit,
    }
    v2 = IndicTurnDetectorV2(v1)
    systems["VaaniStream upgraded turn detector v2"] = {
        "decide": lambda r: v2.decide(r["text"], r["pause_ms"]).end_of_turn,
        "score": lambda b: v2.probability(b.text),
        "commit_ms": lambda b: v2.commit_time_ms(b.text),
    }
    return systems


def evaluate(split: str = "blind") -> dict[str, Any]:
    rows = blind2_cases() if split == "blind2" else blind_cases()
    bases = blind2_utterances() if split == "blind2" else blind_utterances()
    systems = build_systems()
    report: dict[str, Any] = {
        "split": split,
        "cases": len(rows),
        "base_utterances": len(bases),
        "systems": {},
    }
    for name, system in systems.items():
        tp = fp = tn = fn = 0
        labels: list[int] = []
        scores: list[float] = []
        by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_pause: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        errors: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            end = bool(system["decide"](r))
            ok = end == bool(r["complete"])
            if r["complete"] and end:
                tp += 1
            elif r["complete"]:
                fn += 1
            elif end:
                fp += 1
            else:
                tn += 1
            if not ok and r["uid"] not in errors[r["category"]]:
                errors[r["category"]].append(r["uid"])
            for table, key in ((by_cat, r["category"]), (by_lang, r["language"]), (by_pause, r["pause_ms"])):
                table[key][1] += 1
                table[key][0] += int(ok)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        latencies = []
        never = 0
        never_ids = []
        for b in bases:
            labels.append(int(b.complete))
            scores.append(float(system["score"](b)))
            if not b.complete:
                continue
            ms = float(system["commit_ms"](b))
            if ms >= NEVER_COMMIT_PENALTY_MS:
                never += 1
                never_ids.append(b.uid)
            latencies.append(ms)
        by_uid = {b.uid: b for b in bases}
        report["systems"][name] = {
            "accuracy": round((tp + tn) / len(rows), 4),
            "f1_end_of_turn": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "roc_auc_text_probability": round(roc_auc(labels, scores), 4),
            "premature_cutoff_rate": round(fp / (fp + tn), 4),
            "awkward_wait_rate": round(fn / (fn + tp), 4),
            "avg_post_speech_wait_ms": round(statistics.mean(latencies), 1),
            "complete_turns_never_committed": never,
            "by_category_accuracy": {k: round(v[0] / v[1], 4) for k, v in sorted(by_cat.items())},
            "by_language_accuracy": {k: round(v[0] / v[1], 4) for k, v in sorted(by_lang.items())},
            "by_pause_accuracy": {str(k): round(v[0] / v[1], 4) for k, v in sorted(by_pause.items())},
            "never_committed_examples": [f"{u} [{by_uid[u].language}] {by_uid[u].text}" for u in never_ids],
            "error_examples_by_category": {
                cat: [f"{u} [{by_uid[u].language}] {by_uid[u].text}" for u in ids] for cat, ids in sorted(errors.items())
            },
        }
    return report


def measure_speed(split: str = "blind") -> dict[str, Any]:
    bases = blind2_utterances() if split == "blind2" else blind_utterances()
    out: dict[str, Any] = {}
    v1 = IndicTurnDetector()
    v2 = IndicTurnDetectorV2(v1)
    for label, fn in (
        ("upgraded_v1", lambda b: v1.decide(b.text, 300)),
        ("upgraded_v2", lambda b: v2.decide(b.text, 300)),
        ("v8_offline_rules", lambda b: heuristic_decision(b.text)),
    ):
        for b in bases[:20]:
            fn(b)
        times = []
        for _ in range(3):
            for b in bases:
                t0 = time.perf_counter()
                fn(b)
                times.append((time.perf_counter() - t0) * 1000)
        times.sort()
        out[label] = {"median_ms": round(statistics.median(times), 4), "p90_ms": round(times[int(0.9 * len(times))], 4)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--split", default="blind", choices=["blind", "blind2"])
    args = parser.parse_args()
    global LIVEKIT_PROBS
    if args.split == "blind2":
        LIVEKIT_PROBS = RESULTS / "livekit_blind2_probs.json"
    report = evaluate(args.split)
    report["speed"] = measure_speed(args.split)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
