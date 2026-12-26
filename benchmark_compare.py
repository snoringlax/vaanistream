#!/usr/bin/env python3
"""Compare naive sequential vs VaaniStream optimized turns.

Runs the curated Hinglish / Hindi / Tamil-English set in both modes, prints
per-stage p50/p95/p99, and writes results/compare.json. --dry-run exercises
VAD, the clause chunker, Prism fallback, and telemetry without an API key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from vaanistream.pipeline import PipelineMode, VoicePipeline, run_barge_in_probe
from vaanistream.prompts import PROMPTS
from vaanistream.telemetry import STAGE_KEYS

RESULTS_PATH = Path("results/compare.json")
log = logging.getLogger("vaanistream.compare")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.array(values, dtype=float), q))


def summarize(turns: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in STAGE_KEYS:
        values = [float(turn[key]) for turn in turns if turn.get(key) is not None]
        summary[key] = {
            "n": len(values),
            "p50": None if not values else round(percentile(values, 50) or 0.0, 2),
            "p95": None if not values else round(percentile(values, 95) or 0.0, 2),
            "p99": None if not values else round(percentile(values, 99) or 0.0, 2),
            "mean": None if not values else round(float(np.mean(values)), 2),
        }
    summary["n_turns"] = len(turns)
    summary["ok_turns"] = sum(1 for turn in turns if not turn.get("errors"))
    summary["cancelled_turns"] = sum(1 for turn in turns if turn.get("cancelled"))
    return summary


def print_mode_summary(mode: str, summary: dict[str, Any]) -> None:
    print(f"\n{mode} (ms)")
    print(f"{'stage':<12} {'n':>3} {'p50':>8} {'p95':>8} {'p99':>8} {'mean':>8}")
    for key in STAGE_KEYS:
        row = summary[key]
        def fmt(value: Any) -> str:
            return "n/a" if value is None else f"{value:.1f}"
        print(
            f"{key:<12} {row['n']:>3} {fmt(row['p50']):>8} "
            f"{fmt(row['p95']):>8} {fmt(row['p99']):>8} {fmt(row['mean']):>8}"
        )


def print_comparison(naive: dict[str, Any], optimized: dict[str, Any]) -> None:
    print("\nNaive vs VaaniStream p50 / p95")
    print(f"{'stage':<12} {'naive p50':>10} {'vs p50':>10} {'naive p95':>10} {'vs p95':>10}")
    for key in ("vad_ms", "prism_ms", "stt_ms", "llm_ttft_ms", "tts_ttfb_ms", "ttfa_ms", "total_ms"):
        def fmt(block: dict[str, Any], field: str) -> str:
            value = block[key][field]
            return "n/a" if value is None else f"{value:.1f}"
        print(
            f"{key:<12} {fmt(naive, 'p50'):>10} {fmt(optimized, 'p50'):>10} "
            f"{fmt(naive, 'p95'):>10} {fmt(optimized, 'p95'):>10}"
        )


async def run_mode(
    mode: PipelineMode,
    api_key: str,
    dry_run: bool,
    debias: bool,
) -> list[dict[str, Any]]:
    pipeline = VoicePipeline(api_key=api_key, dry_run=dry_run, debias=debias, mode=mode)
    turns: list[dict[str, Any]] = []
    for index, prompt in enumerate(PROMPTS):
        print(f"  [{mode.value} {index + 1}/{len(PROMPTS)}] {prompt['id']}")
        telemetry = await pipeline.run_prompt_turn(prompt, index=index)
        row = telemetry.to_dict()
        turns.append(row)
        ttfa = row.get("ttfa_ms")
        print(
            f"    ttfa_ms={ttfa if ttfa is not None else 'n/a'}  "
            f"reply={row.get('reply')}"
        )
        for error in row.get("errors") or []:
            print(f"    error: {error}")
    return turns


async def run_compare(dry_run: bool, debias: bool, api_key: str) -> dict[str, Any]:
    print("VaaniStream naive vs optimized comparison")
    print(f"mode: {'dry-run' if dry_run else 'live'}")
    naive_turns = await run_mode(PipelineMode.NAIVE, api_key, dry_run, debias=False)
    opt_turns = await run_mode(PipelineMode.VAANISTREAM, api_key, dry_run, debias=debias)

    barge_pipeline = VoicePipeline(
        api_key=api_key, dry_run=True, mode=PipelineMode.VAANISTREAM
    )
    barge_in_ms = await run_barge_in_probe(barge_pipeline)

    naive_summary = summarize(naive_turns)
    opt_summary = summarize(opt_turns)
    print_mode_summary("naive", naive_summary)
    print_mode_summary("vaanistream", opt_summary)
    print_comparison(naive_summary, opt_summary)
    print(f"\nbarge-in cancel probe: {barge_in_ms:.2f} ms")

    return {
        "project": "VaaniStream",
        "mode": "dry-run" if dry_run else "live",
        "debias": debias,
        "prompts": [prompt["id"] for prompt in PROMPTS],
        "naive": {"turns": naive_turns, "summary": naive_summary},
        "vaanistream": {"turns": opt_turns, "summary": opt_summary},
        "barge_in_ms": round(barge_in_ms, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare naive sequential and VaaniStream optimized latency."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip API calls. Uses synthetic PCM, heuristic Prism, and stand-in timings.",
    )
    parser.add_argument(
        "--debias",
        action="store_true",
        help="Average Prism scores from forward and reversed option order.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not args.dry_run and not api_key:
        log.error("SARVAM_API_KEY is not set. Export it, put it in .env, or pass --dry-run.")
        return 2

    payload = asyncio.run(run_compare(args.dry_run, args.debias, api_key))
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"\nWrote {RESULTS_PATH}")

    if args.dry_run:
        return 0
    naive_ok = payload["naive"]["summary"]["ok_turns"]
    opt_ok = payload["vaanistream"]["summary"]["ok_turns"]
    if naive_ok == 0 and opt_ok == 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
