# Copyright 2026 snoringlax
# SPDX-License-Identifier: Apache-2.0
"""End-of-turn benchmark: fixed silence timers, LiveKit turn detector,
VaaniStream v8 (offline heuristic and live Sarvam Prism gate), and the
upgraded VaaniStream Indic turn detector.

Usage:
  python -m benchmarks.turn_detector_bench --split test

LiveKit probabilities are read from results/livekit_probs.json (produced with
benchmarks/turn_baselines.py in an environment that has the tokenizer), and
live Sarvam Prism scores from results/prism_live_scores.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from benchmarks.turn_detector_data import PAUSE_SWEEP_MS, base_utterances, expanded_cases
from vaanistream.prism_eot import heuristic_decision
from vaanistream.turn_detector import IndicTurnDetector

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LIVEKIT_PROBS = RESULTS / "livekit_probs.json"
PRISM_SCORES = RESULTS / "prism_live_scores.json"

LIVEKIT_MIN_DELAY_MS = 500.0
LIVEKIT_MAX_DELAY_MS = 3000.0
NEVER_COMMIT_PENALTY_MS = 2400.0  # latency charged when a complete turn is never committed in the sweep
V8_SHORT_PAUSE_MS = 180.0  # VaaniStream v8 endpoints on its SHORT_PAUSE

Predictor = Callable[[dict[str, Any]], tuple[bool, float]]


def livekit_threshold(language: str) -> float:
    return 0.011 if language == "indian_english" else 0.0398


def build_systems() -> dict[str, dict[str, Any]]:
    systems: dict[str, dict[str, Any]] = {}
    systems["Fixed 500 ms silence timer"] = {
        "predict": lambda r: (r["pause_ms"] >= 500, r["pause_ms"] / 500.0),
        "commit_ms": lambda b, p: 500.0,
    }
    systems["Fixed 800 ms silence timer"] = {
        "predict": lambda r: (r["pause_ms"] >= 800, r["pause_ms"] / 800.0),
        "commit_ms": lambda b, p: 800.0,
    }
    if LIVEKIT_PROBS.exists():
        lk = json.loads(LIVEKIT_PROBS.read_text())

        def lk_predict(r: dict[str, Any]) -> tuple[bool, float]:
            prob = lk[r["uid"]]
            if r["pause_ms"] >= LIVEKIT_MAX_DELAY_MS:
                return True, prob
            if r["pause_ms"] < LIVEKIT_MIN_DELAY_MS:
                return False, prob
            return prob >= livekit_threshold(r["language"]), prob

        def lk_commit(b: Any, p: float) -> float:
            return LIVEKIT_MIN_DELAY_MS if p >= livekit_threshold(b.language) else LIVEKIT_MAX_DELAY_MS

        systems["LiveKit multilingual turn detector v0.4.1 (real model)"] = {
            "predict": lk_predict,
            "commit_ms": lk_commit,
            "prob": lambda b: lk[b.uid],
        }
    heur_cache: dict[str, Any] = {}

    def v8_predict(r: dict[str, Any]) -> tuple[bool, float]:
        if r["uid"] not in heur_cache:
            heur_cache[r["uid"]] = heuristic_decision(r["text"])
        d = heur_cache[r["uid"]]
        return (d.complete and r["pause_ms"] >= V8_SHORT_PAUSE_MS), float(d.end_of_turn)

    systems["VaaniStream v8 offline heuristic"] = {
        "predict": v8_predict,
        "commit_ms": lambda b, p: V8_SHORT_PAUSE_MS if p >= 0.5 else NEVER_COMMIT_PENALTY_MS,
    }
    if PRISM_SCORES.exists():
        prism = json.loads(PRISM_SCORES.read_text())

        def prism_predict(r: dict[str, Any]) -> tuple[bool, float]:
            d = prism[r["uid"]]
            return (bool(d["complete"]) and r["pause_ms"] >= V8_SHORT_PAUSE_MS), float(d["score"])

        systems["VaaniStream v8 live Sarvam Prism gate"] = {
            "predict": prism_predict,
            "commit_ms": lambda b, p: V8_SHORT_PAUSE_MS if p >= 0.5 else NEVER_COMMIT_PENALTY_MS,
            "prob": lambda b: float(prism[b.uid]["score"]),
        }
    det = IndicTurnDetector()
    systems["VaaniStream upgraded Indic turn detector"] = {
        "predict": lambda r: det.predict(r["text"], r["pause_ms"], r["language"]),
        "commit_ms": lambda b, p: (
            det.safety_timeout_ms
            if p <= det.low
            else (det.short_commit_ms if p >= det.high else det.uncertain_commit_ms)
        ),
        "prob": lambda b: det.probability(b.text),
    }
    return systems


def roc_auc(labels: list[int], scores: list[float]) -> float | None:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def evaluate(split: str) -> dict[str, Any]:
    rows = expanded_cases(split)
    bases = [b for b in base_utterances() if b.split == split]
    systems = build_systems()
    report: dict[str, Any] = {"split": split, "cases": len(rows), "base_utterances": len(bases), "systems": {}}
    for name, system in systems.items():
        predict = system["predict"]
        tp = fp = tn = fn = 0
        labels: list[int] = []
        scores: list[float] = []
        by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_lang: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        by_pause: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        for r in rows:
            end, score = predict(r)
            labels.append(int(r["complete"]))
            scores.append(float(score))
            ok = bool(end) == bool(r["complete"])
            if r["complete"] and end:
                tp += 1
            elif r["complete"] and not end:
                fn += 1
            elif not r["complete"] and end:
                fp += 1
            else:
                tn += 1
            for table, key in ((by_cat, r["category"]), (by_lang, r["language"]), (by_pause, r["pause_ms"])):
                table[key][1] += 1
                table[key][0] += int(ok)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        latencies = []
        never = 0
        commit = system["commit_ms"]
        for b in bases:
            if not b.complete:
                continue
            if "prob" in system:
                p = system["prob"](b)
            else:
                p = 1.0 if predict({**b.__dict__, "pause_ms": 10000})[0] else 0.0
            ms = float(commit(b, p))
            if ms >= NEVER_COMMIT_PENALTY_MS:
                never += 1
            latencies.append(ms)
        text_labels = [int(b.complete) for b in bases]
        if "prob" in system:
            text_scores = [float(system["prob"](b)) for b in bases]
        else:
            text_scores = [float(predict({**b.__dict__, "pause_ms": 600})[1]) for b in bases]
        report["systems"][name] = {
            "accuracy": round((tp + tn) / len(rows), 4),
            "f1_end_of_turn": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "roc_auc_decision_score": round(roc_auc(labels, scores) or 0.0, 4),
            "roc_auc_text_probability": round(roc_auc(text_labels, text_scores) or 0.0, 4),
            "premature_cutoff_rate": round(fp / (fp + tn), 4) if fp + tn else None,
            "awkward_wait_rate": round(fn / (fn + tp), 4) if fn + tp else None,
            "avg_post_speech_wait_ms": round(statistics.mean(latencies), 1),
            "complete_turns_never_committed": never,
            "by_category_accuracy": {k: round(v[0] / v[1], 4) for k, v in sorted(by_cat.items())},
            "by_language_accuracy": {k: round(v[0] / v[1], 4) for k, v in sorted(by_lang.items())},
            "by_pause_accuracy": {str(k): round(v[0] / v[1], 4) for k, v in sorted(by_pause.items())},
        }
    return report


def measure_speed(split: str) -> dict[str, Any]:
    bases = [b for b in base_utterances() if b.split == split]
    out: dict[str, Any] = {}
    det = IndicTurnDetector()
    for b in bases[:20]:
        det.decide(b.text, 300)
    times = []
    for b in bases:
        t0 = time.perf_counter()
        det.decide(b.text, 300)
        times.append((time.perf_counter() - t0) * 1000)
    out["upgraded"] = {"median_ms": round(statistics.median(times), 4), "p90_ms": round(sorted(times)[int(0.9 * len(times))], 4)}
    times = []
    for b in bases:
        t0 = time.perf_counter()
        heuristic_decision(b.text)
        times.append((time.perf_counter() - t0) * 1000)
    out["v8_heuristic"] = {"median_ms": round(statistics.median(times), 4)}
    if PRISM_SCORES.exists():
        prism = json.loads(PRISM_SCORES.read_text())
        out["v8_live_prism"] = {"median_ms": round(statistics.median(v["latency_ms"] for v in prism.values()), 1)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = evaluate(args.split)
    report["speed"] = measure_speed(args.split)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
